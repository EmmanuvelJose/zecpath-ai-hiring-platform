"""
resume_classifier.py
=====================
Day 8 Deliverable: Resume Section Classifier Module

A hybrid RULE-BASED + NLP-BASED classifier that segments raw resume text
into standard sections: Skills, Work Experience, Education,
Certifications, Projects, and a fallback "Other" bucket (name, contact,
summary, hobbies, declaration ...).

Pipeline
--------
1. Text Normalization      -> clean line breaks, bullets, whitespace;
                               table cells and column gutters (a tab or
                               3+ spaces) are kept apart and side-by-side
                               columns are read one column at a time
2. Heading Candidate Scan  -> short line (<= 5 words) in ALL CAPS, Title
                               Case or ending with ':', or a line that is
                               exactly a section name ("Work experience")
3. Rule-Based Classification -> keyword/synonym dictionary lookup on the
                               heading candidates: whole words, leftmost
                               (then longest) keyword wins, and section
                               words must make up most of the heading;
                               inline labels ("Skills: Python, SQL") too
4. NLP Fallback Classification -> TF-IDF + cosine similarity against
                               section-description vectors: every line
                               with no heading above it gets its own vote,
                               except a career-objective sentence ("Looking
                               for a job ...", "Seeking ...", "To obtain
                               ...") and a contact line (e-mail, phone,
                               profile link), which go to "Other"
5. Block Tagging           -> every line under a heading takes that
                               heading's section; consecutive lines with
                               the same section form one block
6. Confidence Scoring      -> rule lines carry the heading confidence
                               (0.98 heading-shaped, 0.75 sentence case,
                               objective sentences and contact lines),
                               NLP lines their cosine similarity, lines
                               left in "Other" without evidence 0.0

Usage
-----
  python resume_classifier.py                  # classify the built-in sample resume (blocks as JSON)
  python resume_classifier.py RESUME.txt       # classify a resume text file (UTF-8)
  python resume_classifier.py --lines [FILE]   # section and method of every line
  python resume_classifier.py --evaluate       # accuracy on eval_dataset.py -> accuracy_report.json
  python resume_classifier.py --selftest       # check the classifier and accuracy_report.json
"""

import argparse
import collections
import importlib.util
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------
# 1. Section vocabulary (rule-based layer)
# ---------------------------------------------------------------------
SECTION_KEYWORDS: Dict[str, List[str]] = {
    "Skills": [
        "skills", "technical skills", "core competencies", "key skills",
        "tech stack", "tools & technologies", "proficiencies",
        "programming languages", "technologies", "tools", "skill set",
        "expertise"
    ],
    "Work Experience": [
        "work experience", "professional experience", "experience",
        "employment history", "career history", "work history",
        "employment", "internships"
    ],
    "Education": [
        "education", "academic background", "academic qualifications",
        "educational qualifications", "educational background",
        "academic details", "academic profile", "academics"
    ],
    "Certifications": [
        "certifications", "certificates", "licenses", "credentials",
        "professional certifications"
    ],
    "Projects": [
        "projects", "personal projects", "academic projects",
        "key projects", "project experience", "project details"
    ],
    # Headings of sections outside the five above: their lines go to the "Other" bucket
    "Other": [
        "summary", "objective", "personal details", "personal information",
        "contact", "hobbies", "interests", "languages", "strengths",
        "achievements", "awards", "publications", "references",
        "declaration", "extracurricular activities",
        "extra-curricular activities", "co-curricular activities"
    ],
}

# Short natural-language description of each section, used to build
# TF-IDF reference vectors for the NLP fallback layer.
SECTION_DESCRIPTIONS: Dict[str, str] = {
    "Skills": "programming languages frameworks tools soft skills proficiency level",
    "Work Experience": "worked as job title company responsible for managed team achieved delivered years",
    "Education": "bachelor degree university college gpa graduated major coursework school",
    "Certifications": "certified certificate issued by license valid completed exam",
    "Projects": "built developed project github repository implemented designed application feature",
}

SECTIONS: List[str] = list(SECTION_DESCRIPTIONS) + ["Other"]   # report order
HEADING = "HEADING"                                             # label of heading lines in eval_dataset.py

SAMPLE_RESUME = """SKILLS
Python, Java, SQL, Machine Learning, NLP, Docker
WORK EXPERIENCE
Software Engineer at TechCorp, 2022-2024
Managed a team of 4 developers, improved API latency by 30%
EDUCATION
Bachelor of Technology in Computer Science, ABC University, 2022
CERTIFICATIONS
AWS Certified Solutions Architect, Amazon, 2023
PROJECTS
Built a resume parsing tool using Python and spaCy
"""

_SPACES = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]")      # no-break and typographic spaces
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200d\u2060\ufeff]")         # soft hyphen, zero-width characters, BOM
_CELL = re.compile(r"[^\t ]+(?: {1,2}[^\t ]+)*")                       # a tab or 3+ spaces separate two cells
_BULLET = re.compile(r"^(?:[\u2022\u2023\u2043\u2219\u00b7\u25a0\u25a1\u25aa\u25ab\u25b6\u25b8\u25ba\u25c6"
                     r"\u25c7\u25cb\u25cf\u25e6\u2192\u2713\u2714\u2794\u27a2\u27a4\uf0a7\uf0b7\uf0d8\uf0fc"
                     r"\u2013\u2014*-]+|o(?=\s))\s*")                  # bullet glyphs, dashes, Word's 'o'
_LABEL_VALUE = re.compile(r"[:|]\s*\S")                                 # "Skills: Python" is a label, not a heading
_INLINE_LABEL = re.compile(r"^([A-Za-z][A-Za-z &/-]{0,40}?)\s*[:|]\s*(\S.*)$")
_OBJECTIVE = re.compile(r"^(?:i am |i'm )?(?:looking for|seeking|searching for|aspiring|eager to|willing to|want to|"
                        r"wish to|intend to|to (?:obtain|secure|work|join|pursue|get|build|grow|start))\b",
                        re.I)                                          # career objective sentences
_CONTACT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?://|www\.)\S+|\b(?:github|gitlab|linkedin)\.com/\S*|"
                      r"\+\d[\d ()-]{8,}\d|\b\d{5}[ -]?\d{5}\b")       # e-mail, web or profile link, phone number
_CONTACT_LABELS = {"email", "e-mail", "mail", "phone", "mobile", "mob", "ph", "tel", "contact", "linkedin", "github",
                   "gitlab", "portfolio", "website"}
_WORD = re.compile(r"[a-z][a-z+#]*(?:[.'-][a-z+#]+)*")
_HEADING_FILLERS = {"and", "of", "my", "key", "core", "relevant", "professional", "technical", "academic",
                    "personal", "additional", "other", "selected", "recent", "major", "main", "areas"}


@dataclass
class TaggedBlock:
    section: str
    text: str
    confidence: float
    method: str  # "rule" or "nlp"


class ResumeSectionClassifier:
    """Hybrid rule-based + NLP resume section segmentation engine."""

    HEADING_MAX_WORDS = 5
    NLP_CONFIDENCE_THRESHOLD = 0.15

    def __init__(self):
        self._vectorizer = TfidfVectorizer(stop_words="english")
        desc_texts = list(SECTION_DESCRIPTIONS.values())
        self._section_labels = list(SECTION_DESCRIPTIONS.keys())
        self._ref_matrix = self._vectorizer.fit_transform(desc_texts)
        # one whole-word pattern per keyword (a plural 's' may follow), and the exact section names
        self._keyword_patterns = [(section, re.compile(r"(?<![a-z0-9])" + re.escape(kw) + r"s?(?![a-z0-9])"))
                                  for section, keywords in SECTION_KEYWORDS.items() for kw in keywords]
        self._exact_headings: Dict[str, str] = {}
        for section, keywords in SECTION_KEYWORDS.items():
            for kw in keywords:
                self._exact_headings.setdefault(kw, section)
                if " " not in kw and kw.endswith("s") and not kw.endswith("ss"):    # "Certification", "Project"
                    self._exact_headings.setdefault(kw[:-3] + "y" if kw.endswith("ies") else kw[:-1], section)

    # -----------------------------------------------------------------
    # Step 1: normalization
    # -----------------------------------------------------------------
    @staticmethod
    def _clean(cell: str) -> str:
        return " ".join(_BULLET.sub("", cell.strip()).split())

    def _normalize(self, raw_text: str) -> List[str]:
        """Clean lines in reading order. The cells of a table row stay on one line joined by ' | '; after a
        row of side-by-side headings ("WORK EXPERIENCE      SKILLS") every cell goes to the column it sits
        under and the columns are read one after the other, up to the end of the page."""
        lines: List[str] = []
        for page in raw_text.split("\f"):
            columns: List[list] = []                     # [start position, lines] of each column
            for raw in page.splitlines():
                raw = _INVISIBLE.sub("", _SPACES.sub(" ", raw))
                cells = []
                for m in _CELL.finditer(raw):
                    text = self._clean(m.group())
                    if text:
                        cells.append((len(raw[:m.start()].expandtabs(8)), text))
                if not cells:
                    continue
                if not columns and len(cells) > 1 and all(self._match_heading(t)[0] for _, t in cells[1:]):
                    columns = [[pos, [text]] for pos, text in cells]
                elif columns:
                    for pos, text in cells:
                        k = max([i for i, (start, _) in enumerate(columns) if start <= pos + 2] or [0])
                        columns[k][1].append(text)
                else:
                    lines.append(" | ".join(text for _, text in cells))
            for _, column_lines in columns:
                lines.extend(column_lines)
        return lines

    # -----------------------------------------------------------------
    # Step 2 + 3: heading detection & rule-based classification
    # -----------------------------------------------------------------
    def _match_heading(self, line: str) -> Tuple[str, float]:
        text = " ".join(line.split())
        if not text or _LABEL_VALUE.search(text):
            return "", 0.0
        candidate = text.rstrip(":").strip().lower()
        is_heading_shape = (
            len(candidate.split()) <= self.HEADING_MAX_WORDS
            and (text.isupper() or text.istitle() or text.endswith(":"))
        )
        section = self._exact_headings.get(candidate, "")
        if not section and is_heading_shape:
            section = self._keyword_section(candidate)
        if not section:
            return "", 0.0
        return section, 0.98 if is_heading_shape else 0.75

    def _keyword_section(self, candidate: str) -> str:
        """Section named by a heading candidate: the leftmost (then longest) keyword, a target section before
        "Other", provided keywords and filler words make up at least half of the candidate's words."""
        found = [(m.start(), m.start() - m.end(), section, m.span())
                 for section, pattern in self._keyword_patterns for m in pattern.finditer(candidate)]
        if not found:
            return ""
        words = list(_WORD.finditer(candidate))
        covered = sum(1 for w in words if w.group() in _HEADING_FILLERS
                      or any(a <= w.start() and w.end() <= b for *_, (a, b) in found))
        if 2 * covered < len(words):
            return ""
        return min([f for f in found if f[2] != "Other"] or found)[2]

    def _match_inline(self, line: str) -> Optional[Tuple[str, float, str]]:
        """'Skills: Python, SQL' or 'Skills | Python, SQL' -> (section, confidence, 'Python, SQL'), else None."""
        m = _INLINE_LABEL.match(line)
        if not m:
            return None
        section, conf = self._match_heading(m.group(1).strip() + ":")
        return (section, conf, m.group(2).strip()) if section else None

    @staticmethod
    def _is_contact(line: str) -> bool:
        """An e-mail address, web or profile link or phone number with at most three other words around it
        (labels such as 'Email:' aside): 'Email: aisha@example.com | github.com/aisha', '+91 98765 43210, Kochi'."""
        rest = _CONTACT.sub(" ", line)
        return rest != line and sum(w not in _CONTACT_LABELS for w in _WORD.findall(rest.lower())) <= 3

    # -----------------------------------------------------------------
    # Step 4: NLP fallback via TF-IDF cosine similarity
    # -----------------------------------------------------------------
    def _similarities(self, text: str) -> List[float]:
        vec = self._vectorizer.transform([text])
        return [float(s) for s in cosine_similarity(vec, self._ref_matrix)[0]]

    def _nlp_classify(self, text: str) -> Tuple[str, float]:
        sims = self._similarities(text)
        best_idx = max(range(len(sims)), key=sims.__getitem__)
        return self._section_labels[best_idx], sims[best_idx]

    # -----------------------------------------------------------------
    # Step 5 + 6: full segmentation pipeline
    # -----------------------------------------------------------------
    def _tag(self, raw_text: str) -> List[Tuple[str, str, str, float, str]]:
        """(line, section, method, confidence, block text) for every normalized line.

        Under a heading every line takes the heading's section (rule-context); an inline label tags only
        its own line there. With no heading above, a career-objective sentence (rule-objective: one shared
        word such as 'job' must not open a Work Experience section) and a contact line (rule-contact: a
        'github.com/...' link is not a project) go to "Other", and any other line takes the NLP vote when
        the similarity reaches NLP_CONFIDENCE_THRESHOLD (or the section of an inline label), else the
        section of the line above it (nlp-context), else "Other" (fallback)."""
        rows = []
        section, state, rule_conf = "Other", "start", 0.0          # state: start | nlp | heading
        for line in self._normalize(raw_text):
            heading, conf = self._match_heading(line)
            if heading:
                section, state, rule_conf = heading, "heading", conf
                rows.append((line, heading, "rule-heading", conf, ""))
                continue
            inline = self._match_inline(line)
            if inline:
                label, conf, value = inline
                rows.append((line, label, "rule-inline", conf, value))
                if state != "heading" and label != "Other":
                    section, state = label, "nlp"
                continue
            if state == "heading":
                rows.append((line, section, "rule-context", rule_conf, line))
                continue
            rule = "rule-objective" if _OBJECTIVE.match(line) else "rule-contact" if self._is_contact(line) else ""
            if rule:
                section, state = "Other", "start"
                rows.append((line, "Other", rule, 0.75, line))
                continue
            sims = self._similarities(line)
            best_idx = max(range(len(sims)), key=sims.__getitem__)
            if sims[best_idx] >= self.NLP_CONFIDENCE_THRESHOLD:
                section, state = self._section_labels[best_idx], "nlp"
                rows.append((line, section, "nlp", sims[best_idx], line))
            elif state == "nlp":
                rows.append((line, section, "nlp-context", sims[self._section_labels.index(section)], line))
            else:
                rows.append((line, "Other", "fallback", 0.0, line))
        return rows

    def classify(self, raw_text: str) -> List[TaggedBlock]:
        """Consecutive content lines with the same section, between headings, as one block each."""
        blocks: List[TaggedBlock] = []
        buffer: List[str] = []
        buffer_conf: List[float] = []
        current: Optional[Tuple[str, str]] = None                  # (section, method) of the open block

        def flush():
            if buffer:
                blocks.append(TaggedBlock(
                    section=current[0],
                    text=" ".join(buffer),
                    confidence=round(sum(buffer_conf) / len(buffer_conf), 2),
                    method=current[1],
                ))
            buffer.clear()
            buffer_conf.clear()

        for _, section, method, conf, text in self._tag(raw_text):
            if method == "rule-heading":
                flush()
                current = None
                continue
            if current is None or section != current[0]:
                flush()
                current = (section, "rule" if method.startswith("rule") else "nlp")
            buffer.append(text)
            buffer_conf.append(conf)
        flush()
        return blocks

    def to_json(self, blocks: List[TaggedBlock]) -> str:
        return json.dumps([asdict(b) for b in blocks], indent=2)

    # -----------------------------------------------------------------
    # Fine-grained per-line labels (used for evaluation / accuracy report)
    # -----------------------------------------------------------------
    def classify_lines(self, raw_text: str) -> List[Tuple[str, str, str]]:
        """Returns (line, predicted_section, method) for every line, including heading lines (tagged with
        the section they declare). Methods: rule-heading, rule-inline, rule-context, rule-objective,
        rule-contact, nlp, nlp-context, fallback."""
        return [(line, section, method) for line, section, method, _, _ in self._tag(raw_text)]


# ---------------------------------------------------------------------
# Section detection accuracy report
# ---------------------------------------------------------------------
def evaluate(classifier: ResumeSectionClassifier, resumes: Dict[str, List[Tuple[str, str]]]) -> dict:
    """Line-level accuracy on labelled resumes {name: [(line, section or "HEADING"), ...]} (eval_dataset.RESUMES).
    Content lines are scored against their section; heading lines only count for heading detection."""
    total = correct = headings = detected = false_headings = 0
    per_section: Dict[str, List[int]] = {}
    confusion: Dict[str, collections.Counter] = {}
    per_resume, misclassified = [], []
    for name, lines in resumes.items():
        units = [classifier._normalize(text) for text, _ in lines]
        if any(len(u) != 1 for u in units):
            raise ValueError(f"{name}: every labelled line must be one non-empty line of text")
        predicted = classifier.classify_lines("\n".join(text for text, _ in lines))
        if [line for line, _, _ in predicted] != [u[0] for u in units]:
            raise ValueError(f"{name}: the classified lines do not line up with the labelled lines")
        ok = n = 0
        for (text, truth), (_, section, method) in zip(lines, predicted):
            if truth == HEADING:
                headings += 1
                detected += method == "rule-heading"
                continue
            false_headings += method == "rule-heading"
            hit = section == truth
            n, ok = n + 1, ok + hit
            counts = per_section.setdefault(truth, [0, 0])
            counts[0] += hit
            counts[1] += 1
            confusion.setdefault(truth, collections.Counter())[section] += 1
            if not hit:
                misclassified.append({"resume": name, "line": text, "expected": truth, "predicted": section,
                                      "method": method})
        per_resume.append([name, ok, n, round(100 * ok / n, 1) if n else 0.0])
        total, correct = total + n, correct + ok

    def rank(s):
        return (SECTIONS.index(s), s) if s in SECTIONS else (len(SECTIONS), s)

    return {
        "overall_accuracy": round(100 * correct / total, 2) if total else 0.0,
        "total_lines_evaluated": total,
        "per_section_accuracy": {s: round(100 * per_section[s][0] / per_section[s][1], 2)
                                 for s in sorted(per_section, key=rank)},
        "per_resume_accuracy": per_resume,
        "confusion_matrix": {t: {p: confusion[t][p] for p in sorted(confusion[t], key=rank)}
                             for t in sorted(confusion, key=rank)},
        "heading_detection": {"headings": headings, "detected": detected, "false_headings": false_headings},
        "misclassified": misclassified,
    }


def default_report_path() -> str:
    """accuracy_report.json in data/parser_data/day_08 inside the repository, in 'JSON src' beside 'Python src' in the flat
    code copy, else next to this file (Day 8 folder)."""
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    for folder in (os.path.join(parent, "data", "parser_data", "day_08"), os.path.join(parent, "JSON src")):
        if os.path.isdir(folder):
            return os.path.join(folder, "accuracy_report.json")
    return os.path.join(here, "accuracy_report.json")


def _load_eval_dataset():
    """eval_dataset.py from this file's folder, loaded by path."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_dataset.py")
    spec = importlib.util.spec_from_file_location("eval_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selftest() -> int:
    """The accuracy report must be the classifier's evaluation, and the fixed pitfalls must stay fixed."""
    results: List[bool] = []

    def check(name, got, expected):
        results.append(got == expected)
        print(f"[{'PASS' if got == expected else 'FAIL'}] {name}" +
              ("" if got == expected else f": got {ascii(got)}, expected {ascii(expected)}"))

    clf = ResumeSectionClassifier()

    def labels(text):
        return [(line, section) for line, section, _ in clf.classify_lines(text)]

    def runs(text):                     # the block sections classify() must give, read off classify_lines()
        out, prev = [], None
        for _, section, method in clf.classify_lines(text):
            if method == "rule-heading":
                prev = None
            elif section != prev:
                out.append(section)
                prev = section
        return out

    try:
        resumes = _load_eval_dataset().RESUMES
        report = evaluate(clf, resumes)
    except (OSError, SyntaxError, AttributeError, ValueError) as e:
        resumes, report = {}, None
        check("eval_dataset.py loads and evaluates", repr(e), "no error")
    if report is not None:
        path = default_report_path()
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    saved = json.load(f)
            except (OSError, ValueError) as e:
                saved = repr(e)
            check("accuracy_report.json is the evaluation of eval_dataset.py", saved, report)
        else:
            print(f"[SKIP] no accuracy report at {path} (python resume_classifier.py --evaluate writes it)")
        check("classify() blocks follow classify_lines() on every labelled resume",
              [[b.section for b in clf.classify("\n".join(t for t, _ in lines))] for lines in resumes.values()],
              [runs("\n".join(t for t, _ in lines)) for lines in resumes.values()])

    check("sample resume: the five sections in order", [b.section for b in clf.classify(SAMPLE_RESUME)],
          ["Skills", "Work Experience", "Education", "Certifications", "Projects"])
    check("sentences and job lines with a section word are not headings",
          [clf._match_heading(s)[0] for s in ("I have 5 years of experience in Java", "Experienced Engineer",
                                              "Strong communication skills and teamwork", "User Experience Designer",
                                              "Product Manager, Education Technology Startup", "Skills: Python")],
          ["", "", "", "", "", ""])
    check("heading shapes and confidence",
          [clf._match_heading(s) for s in ("WORK EXPERIENCE", "Technical Skills:", "Work experience",
                                           "Certification", "Key projects")],
          [("Work Experience", 0.98), ("Skills", 0.98), ("Work Experience", 0.75), ("Certifications", 0.98),
           ("Projects", 0.75)])
    check("leftmost, then longest keyword; a target section before Other",
          [clf._match_heading(s)[0] for s in ("PROJECT EXPERIENCE", "Programming Languages",
                                              "Education & Certifications", "Awards & Certifications",
                                              "LANGUAGES", "Career Objective")],
          ["Projects", "Skills", "Education", "Certifications", "Other", "Other"])
    check("bullets, spaces and blank lines are cleaned",
          clf._normalize("  \u2022 Python,  Java\n\n\t- Docker\n\u25e6 Git\no Linux\n\uf0b7 SQL\r\n"),
          ["Python, Java", "Docker", "Git", "Linux", "SQL"])
    check("inline labels keep their content", labels("Skills: Python, Java\nEducation: B.Tech, ABC University, 2020"),
          [("Skills: Python, Java", "Skills"), ("Education: B.Tech, ABC University, 2020", "Education")])
    check("inline label text goes into its block", [(b.section, b.text) for b in clf.classify("Skills: Python, Java")],
          [("Skills", "Python, Java")])
    check("under a heading an inline label tags only its own line",
          [s for _, s in labels("PROJECTS\nResume parser\nTech stack: Python, spaCy\nBuilt a parsing pipeline")],
          ["Projects", "Projects", "Skills", "Projects"])
    check("table rows: tab and pipe cells", labels("Skills\tPython, SQL\nEducation | B.Sc, Kerala University, 2021"),
          [("Skills | Python, SQL", "Skills"), ("Education | B.Sc, Kerala University, 2021", "Education")])
    two_columns = "\n".join(["WORK EXPERIENCE".ljust(32) + "SKILLS",
                             "Data Analyst, InfoTech".ljust(32) + "Python, SQL, Tableau",
                             "Jan 2021 - Present",
                             "\u2022 Built weekly sales dashboards",
                             "Intern, DataWorks".ljust(32) + "EDUCATION",
                             "Jun 2020 - Dec 2020".ljust(32) + "B.Sc Statistics, Kerala University, 2020"])
    check("side-by-side columns are read one column at a time", labels(two_columns), [
        ("WORK EXPERIENCE", "Work Experience"), ("Data Analyst, InfoTech", "Work Experience"),
        ("Jan 2021 - Present", "Work Experience"), ("Built weekly sales dashboards", "Work Experience"),
        ("Intern, DataWorks", "Work Experience"), ("Jun 2020 - Dec 2020", "Work Experience"),
        ("SKILLS", "Skills"), ("Python, SQL, Tableau", "Skills"),
        ("EDUCATION", "Education"), ("B.Sc Statistics, Kerala University, 2020", "Education")])
    check("a job line with ' | ' stays one line",
          labels("WORK EXPERIENCE\nSoftware Engineer, TechCorp | Jan 2020 - Present"),
          [("WORK EXPERIENCE", "Work Experience"), ("Software Engineer, TechCorp | Jan 2020 - Present", "Work Experience")])
    check("missing headings: every line gets its own NLP vote",
          [(s, m) for _, s, m in clf.classify_lines("Worked as a data analyst, managed a team of four\n"
                                                    "Bachelor degree in statistics, graduated 2020\n"
                                                    "Certified Tableau specialist, issued 2021\n"
                                                    "Built a churn prediction application on GitHub\n"
                                                    "Python, Pandas and Tableau")],
          [("Work Experience", "nlp"), ("Education", "nlp"), ("Certifications", "nlp"), ("Projects", "nlp"),
           ("Projects", "nlp-context")])
    check("headings of other sections start the Other bucket",
          [s for _, s in labels("SUMMARY\nData analyst with 3 years in retail\nSKILLS\nPython\nDECLARATION\n"
                                "I hereby declare that the above details are true.")],
          ["Other", "Other", "Skills", "Skills", "Other", "Other"])
    check("lines with no heading and no NLP evidence stay in Other",
          clf.classify_lines("John Smith\nKochi, Kerala\nSKILLS\nPython"),
          [("John Smith", "Other", "fallback"), ("Kochi, Kerala", "Other", "fallback"),
           ("SKILLS", "Skills", "rule-heading"), ("Python", "Skills", "rule-context")])
    check("a career objective with no heading above it goes to Other, not to a section",
          clf.classify_lines("bcom 2025 kerala university\nlooking for job in data field\nKochi, Kerala"),
          [("bcom 2025 kerala university", "Education", "nlp"),
           ("looking for job in data field", "Other", "rule-objective"), ("Kochi, Kerala", "Other", "fallback")])
    check("contact lines with no heading above them go to Other; a project line with a link is still a project",
          [(s, m) for _, s, m in clf.classify_lines("Email: aisha@example.com | github.com/aisha-demo\n"
                                                    "+91 98765 43210, Kochi, Kerala\n"
                                                    "Built a resume parser in Python, code at github.com/aisha/parser")],
          [("Other", "rule-contact"), ("Other", "rule-contact"), ("Projects", "nlp")])
    blocks = clf.classify("John Smith\nWorked as analyst, managed team\nSKILLS\nPython, SQL")
    check("block section, method and confidence",
          [(b.section, b.method, b.confidence) for b in blocks],
          [("Other", "nlp", 0.0), ("Work Experience", "nlp", round(clf._nlp_classify("Worked as analyst, managed team")[1], 2)),
           ("Skills", "rule", 0.98)])
    check("to_json gives the blocks", json.loads(clf.to_json(blocks)), [asdict(b) for b in blocks])
    check("empty input", (clf.classify(""), clf.classify_lines(" \n\n"), clf.to_json([])), ([], [], "[]"))
    print(f"self-test: {sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Day 8 - Resume Section Classifier (rule-based + NLP)")
    ap.add_argument("resume", nargs="?", help="resume text file (UTF-8); default: the built-in sample resume")
    ap.add_argument("--lines", action="store_true", help="show the section and method of every line")
    ap.add_argument("--evaluate", action="store_true", help="measure accuracy on eval_dataset.py and save the report")
    ap.add_argument("--report", help="where --evaluate saves the report (default: "
                    + default_report_path().replace("%", "%%") + ")")
    ap.add_argument("--selftest", action="store_true", help="check the classifier and accuracy_report.json")
    args = ap.parse_args(argv)
    if args.report and not args.evaluate:
        ap.error("--report goes with --evaluate")
    if args.selftest:
        return selftest()
    clf = ResumeSectionClassifier()
    if args.evaluate:
        try:
            report = evaluate(clf, _load_eval_dataset().RESUMES)
        except (OSError, SyntaxError, AttributeError, ValueError) as e:
            print(f"evaluation failed: {e}", file=sys.stderr)
            return 1
        path = args.report or default_report_path()
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
        print(f"overall accuracy {report['overall_accuracy']}% on {report['total_lines_evaluated']} labelled lines"
              f" -> {path}")
        for name, ok, n, pct in report["per_resume_accuracy"]:
            print(f"  {name:<28} {ok}/{n}  {pct}%")
        return 0
    text = SAMPLE_RESUME
    if args.resume:
        try:
            with open(args.resume, encoding="utf-8-sig") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            ap.error(f"cannot read {args.resume}: {e}")
    if args.lines:
        print(json.dumps([{"line": line, "section": section, "method": method}
                          for line, section, method in clf.classify_lines(text)], indent=2))
    else:
        print(clf.to_json(clf.classify(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
