"""
job_description_parser.py
=========================
Day 6 - Job Description Parsing System (Zecpath AI)

Converts employer job descriptions into structured, AI-readable Job Requirement Objects with the five-stage
pipeline of the Day 6 report:

    1. TextNormalizer              strip HTML, normalise whitespace / dashes / quotes, expand abbreviations,
                                   drop EEO boilerplate and repeated sentences
    2. SectionSegmenter            sentences grouped into summary / company / requirements / preferred /
                                   responsibilities / benefits, from heading lines and sentence cues
    3. Field extractors            RoleExtractor, SkillExtractor, ExperienceExtractor, EducationExtractor
    4. SynonymNormalizer           canonical skill names, skill synonyms, role variants and domain (taxonomy)
    5. JobRequirementObjectBuilder assemble the object, score each field, validate it, serialise it to JSON

Casing is normalised at match time (case-insensitive patterns) instead of lower-casing the text, so names keep
their capitals. Skill names that are also ordinary words ("Excel", "React") count only with their capitals, and
skill names of 7+ characters also match with one typo ("Kubernets" -> Kubernetes).

DEFAULT_TAXONOMY is a small skill / role taxonomy; pass your own dict with the same keys to cover more of them.

Usage
-----
  python job_description_parser.py                  # parse the two sample JDs of the Day 6 report
  python job_description_parser.py JD.txt [JD2.txt] # parse your own job descriptions (UTF-8 text files)
  python job_description_parser.py --selftest       # check the parser against the samples in data/parser_data/day_06
"""

import argparse
import hashlib
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

AI_PROFILE_VERSION = "1.0"

DEFAULT_TAXONOMY = {
    # canonical skill -> aliases the matcher also accepts (reported as skill_synonyms)
    "skills": {
        "Java": [],
        "Spring Boot": ["SpringBoot", "Spring-Boot"],
        "Python": [],
        "JavaScript": ["JS", "Javascript", "ECMAScript"],
        "TypeScript": ["TS"],
        "React": ["ReactJS", "React.js"],
        "Node.js": ["NodeJS", "Node"],
        "SQL": ["Structured Query Language"],
        "Excel": [],
        "Power BI": ["PowerBI"],
        "Tableau": [],
        "AWS": [],
        "Azure": [],
        "Docker": [],
        "Kubernetes": ["K8s"],
        "Machine Learning": ["ML"],
        "Microservices": [],
        "REST APIs": ["REST API", "RESTful APIs"],
        "Git": [],
    },
    # names that are also ordinary words or units count only with these exact capitals ("excel at", "react to")
    "case_sensitive": ["Excel", "React", "Node", "JS", "TS", "ML"],
    # canonical role -> variants (role-title thesaurus) and the domain experience the role implies
    "roles": {
        "Backend Engineer": {"variants": ["Backend Developer", "Software Engineer - Backend"],
                             "domain": "backend development"},
        "Frontend Engineer": {"variants": ["Frontend Developer", "UI Engineer"], "domain": "frontend development"},
        "Full Stack Developer": {"variants": ["Full Stack Engineer"], "domain": "full stack development"},
        "Data Analyst": {"variants": [], "domain": "data analysis"},
        "Data Scientist": {"variants": ["ML Scientist"], "domain": "data science"},
        "Software Engineer": {"variants": ["SWE", "Software Developer", "Software Dev"],
                              "domain": "software development"},
    },
    "fields_of_study": ["Computer Science", "Information Technology", "Software Engineering", "Data Science",
                        "Statistics", "Mathematics", "Electronics", "Business Administration", "Engineering"],
}

# Stage 1 - text normalisation
CHAR_MAP = {0x00A0: " ", 0x200B: "", 0xFEFF: "", 0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-",
            0x2212: "-", 0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'}
BLOCK_TAG = re.compile(r"</?(?:p|br|li|ul|ol|div|h[1-6]|tr|table|section)\b[^<>]*>", re.I)
ANY_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
ABBREVIATIONS = {r"\byrs?\b": "years", r"\bexp\b": "experience", r"\bw/\s*": "with ", r"\bsr\.?(?=\s)": "Senior",
                 r"\bjr\.?(?=\s)": "Junior"}
BULLET = re.compile(r"^(?:[-*\u2022\u00b7\u25aa\u25cf\u25e6]+\s*|\(?\d{1,2}[.)]\s+)")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
BOILERPLATE = re.compile(r"equal opportunity|affirmative action|regardless of (?:race|gender|religion|age)|"
                         r"we do not discriminate", re.I)

# Stage 2 - section headings (a line that is only a heading) and sentence cues
HEADINGS = {
    "company": r"about us|about the company|who we are|company overview|our company",
    "requirements": r"(?:minimum |basic |required |key )?(?:requirements|qualifications)|what you need|"
                    r"what we(?:'re| are) looking for|must[- ]haves?|"
                    r"(?:required |key )?skills(?: (?:and|&) experience)?|"
                    r"experience|about you|who you are|your profile|eligibility",
    "preferred": r"(?:preferred|desired|bonus|additional) (?:qualifications|skills|experience)|nice[- ]to[- ]haves?|"
                 r"good[- ]to[- ]haves?|preferred|bonus points",
    "responsibilities": r"(?:key |main |your )?responsibilities|what you(?:'ll| will) do|role overview|about the role|"
                        r"the role|duties",
    "benefits": r"benefits|perks|what we offer|compensation|why join us",
}
HEADING_RES = {name: re.compile(rf"\W*(?:{pat})(?:\s*(?:&|and|/|,)\s*(?:{pat}))*\W*", re.I)
               for name, pat in HEADINGS.items()}
PREFERRED_CUES = re.compile(r"\b(?:a plus|nice[- ]to[- ]have|preferred|preferably|bonus|desirable|desired|"
                            r"good[- ]to[- ]have|advantageous|an advantage)\b", re.I)
REQUIRED_CUES = re.compile(r"\b(?:required|requires?|must|mandatory|essential|proficien(?:t|cy)|experience (?:in|with)|"
                           r"hands-on|hiring|looking for|seeking|knowledge of|expertise in|degree)\b|"
                           r"\d+\s*\+?\s*years?\b", re.I)

# Stage 3 - field patterns
SENIORITY = [("Intern", r"\bintern(?:ship)?s?\b"),
             ("Entry-level", r"\bentry[- ]level\b|\bfreshers?\b|\bnew grad(?:uate)?s?\b"),
             ("Junior", r"\bjunior\b"),
             ("Mid-level", r"\bmid[- ]?(?:level|senior)\b|\bintermediate\b"),
             ("Senior", r"\bsenior\b"),
             ("Lead", r"\b(?:tech(?:nical)?|team) lead\b|\b(?:lead|principal|staff)(?=\s+(?:[\w.+#-]+\s+){0,2}?"
                      r"(?:engineer|developer|analyst|scientist|architect|designer)s?\b)")]
SENIORITY_YEARS = {"Intern": (0, 1), "Entry-level": (0, 2), "Junior": (0, 2), "Mid-level": (2, 5),
                   "Senior": (5, None), "Lead": (8, None)}
TITLE_FALLBACK = re.compile(r"\b((?:[A-Z][\w+#./&-]*\s+){0,3}(?:Engineer|Developer|Analyst|Scientist|Architect|"
                            r"Designer|Manager|Consultant|Administrator|Specialist|Programmer|Tester|Intern))\b")
TITLE_FILLER = re.compile(r"^(?:(?:senior|junior|lead|principal|staff|mid-level|entry-level|experienced|hiring|"
                          r"urgent(?:ly)?|wanted|job|role|position|title|opening|remote|our|the|a|an|we)\s+)+", re.I)
WORD = re.compile(r"[A-Za-z][\w+#]*(?:[.-][\w+#]+)*")
DEGREES = [  # lowest level first; short forms need dots or capitals, so "be", "systems" or "jobs" are no degree
    ("Diploma", r"\bdiploma\b"),
    ("Associate's", r"\bassociate'?s?\s+degree\b"),
    ("Bachelor's", r"\bbachelor'?s?\b|\bundergraduate degree\b|\bb\.\s?(?:tech|sc|s|e|a)\b|\bb\.?tech\b|\bbsc\b|"
                   r"(?-i:\bB[SEA]\b)(?=\s*(?:/|in\b|degree\b))"),
    ("Master's", r"\bmaster'?s?\b(?=\s+(?:degree|of|in)\b)|\b(?:post-?)?graduate degree\b|\bm\.\s?(?:tech|sc|s|a)\b|"
                 r"\bm\.?tech\b|\bmsc\b|\bmba\b|(?-i:\bM[SA]\b)(?=\s*(?:/|in\b|degree\b))"),
    ("PhD", r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctoral\b"),
]
DEGREE_MENTION = re.compile("|".join(f"(?:{pattern})" for _, pattern in DEGREES) + r"|\bdegree\b", re.I)
EQUIVALENT_EXPERIENCE = re.compile(r"\bor equivalent\b(?:\s+[\w-]+){0,2}?\s+experience\b", re.I)
CERT_RE = re.compile(r"(?P<vendor>(?:[A-Z][\w+&.-]*\s+){0,3})[Cc]ertifi(?:cations?|cates?|ed)\b"
                     r"(?:\s+in\s+(?P<subject>[A-Z][\w+&.-]*(?:\s+[A-Z][\w+&.-]*){0,2}))?"
                     r"(?P<tail>(?:\s+\(?[A-Z][\w+&().-]*){0,4})")
CERT_STOPWORDS = {"a", "an", "the", "any", "relevant", "related", "professional", "industry", "valid", "additional",
                  "technical", "other", "appropriate", "strong", "recognized", "recognised", "current", "active",
                  "having", "holding", "possessing", "with", "plus", "required", "preferred", "mandatory", "desired",
                  "optional", "is", "are", "must", "should"}

# Stage 5 - output schema (group -> key -> allowed types)
OPT_STR, OPT_INT, NUMBER = (str, type(None)), (int, type(None)), (int, float)
SCHEMA = {
    "role": {"role_name": OPT_STR, "seniority_level": OPT_STR, "role_variants": list},
    "skills": {"required_skills": list, "preferred_skills": list, "skill_synonyms": dict},
    "experience": {"min_years": OPT_INT, "max_years": OPT_INT, "domain_experience": list},
    "education": {"degree_level": OPT_STR, "field_of_study": OPT_STR, "certifications": list},
    "metadata": {"source_id": str, "parsed_timestamp": str, "confidence_score": NUMBER, "field_confidence": dict,
                 "ai_profile_version": str},
}
CONFIDENCE_FIELDS = ("role", "skills", "experience", "education")
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class TextNormalizer:
    """Stage 1: clean text the extractors can trust - no markup, one space between words, plain dashes and quotes,
    common abbreviations expanded, EEO boilerplate and repeated sentences removed. Line breaks stay, because the
    segmenter reads headings from them."""

    def normalize(self, raw_jd_text: str) -> str:
        text = ANY_TAG.sub(" ", BLOCK_TAG.sub("\n", raw_jd_text or ""))
        text = html.unescape(text).translate(CHAR_MAP)
        for pattern, repl in ABBREVIATIONS.items():
            text = re.sub(pattern, repl, text, flags=re.I)
        lines, seen = [], set()
        for line in text.splitlines():
            kept = []
            for sentence in SENTENCE_END.split(BULLET.sub("", re.sub(r"\s+", " ", line).strip())):
                key = sentence.lower()
                if not sentence or BOILERPLATE.search(sentence) or (key in seen and len(key.split()) >= 4):
                    continue
                seen.add(key)
                kept.append(sentence)
            if kept:
                lines.append(" ".join(kept))
        return "\n".join(lines)


class SectionSegmenter:
    """Stage 2: sentences grouped by section. A heading line ('Requirements:', 'Nice to have') sets the section of
    the lines below it; a preference cue ('is a plus', 'preferred') marks a sentence as preferred; without a
    heading, requirement cues (years, degree, 'required', 'proficient', ...) separate requirements from the summary.
    'document' keeps every (section, sentence) pair in reading order."""

    SECTIONS = ("summary", "company", "requirements", "preferred", "responsibilities", "benefits")

    def segment(self, clean_text: str) -> dict:
        sections = {name: [] for name in self.SECTIONS}
        sections["document"] = []
        current = None
        for line in clean_text.splitlines():
            heading = next((name for name, rx in HEADING_RES.items() if rx.fullmatch(line)), None)
            if heading:
                current = heading
                continue
            for sentence in SENTENCE_END.split(line):
                if not sentence:
                    continue
                if current in ("company", "benefits"):
                    name = current
                elif PREFERRED_CUES.search(sentence):
                    name = "preferred"
                elif current:
                    name = current
                else:
                    name = "requirements" if REQUIRED_CUES.search(sentence) else "summary"
                sections[name].append(sentence)
                sections["document"].append((name, sentence))
        return sections


def _document_text(sections, skip=("company", "benefits")):
    """The JD sentences in reading order, without the sections in skip."""
    return " ".join(sentence for name, sentence in sections["document"] if name not in skip)


def _sentences(sections, *names):
    """The sentences of the named sections in reading order."""
    return [sentence for name, sentence in sections["document"] if name in names]


class RoleExtractor:
    """Stage 3a: job title and seniority. The title is the earliest taxonomy role or variant in the text (the longest
    name wins a tie, so "Software Engineer - Backend" beats "Software Engineer"); when no taxonomy role matches, a
    capitalised title such as "Senior DevOps Engineer" is kept as written. Seniority is the cue nearest to the
    title, so "mentor junior engineers" does not turn a Senior role into a Junior one."""

    def __init__(self, taxonomy_db=None):
        self.roles = (taxonomy_db or DEFAULT_TAXONOMY)["roles"]

    def extract(self, sections: dict) -> dict:
        text = _document_text(sections)
        best = None                                         # (start, -length of the name, end, canonical role)
        for role, info in self.roles.items():
            for name in [role] + list(info.get("variants", [])):
                m = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I)
                if m and (best is None or (m.start(), -len(name)) < best[:2]):
                    best = (m.start(), -len(name), m.end(), role)
        raw = None if best else TITLE_FALLBACK.search(text)
        if best:
            role_name, span = best[3], (best[0], best[2])
        elif raw:
            role_name, span = TITLE_FILLER.sub("", raw.group(1)), raw.span(1)
        else:
            role_name, span = None, None
        cues = [(m.start(), m.end(), level) for level, pattern in SENIORITY for m in re.finditer(pattern, text, re.I)]
        if cues and span:
            seniority = min(cues, key=lambda c: (max(span[0] - c[1], c[0] - span[1], 0), c[0]))[2]
        else:
            seniority = min(cues)[2] if cues else None
        return {"role_name": role_name, "seniority_level": seniority, "in_taxonomy": best is not None}


def _one_edit(a, b):
    """True when a and b differ by at most one inserted, deleted or replaced character, or one swap of neighbours."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next(k for k in range(len(b)) if k >= len(a) or a[k] != b[k])
    if len(a) < len(b):
        return a[i:] == b[i + 1:]
    return a[i + 1:] == b[i + 1:] or (i + 1 < len(a) and a[i] == b[i + 1] and a[i + 1] == b[i]
                                      and a[i + 2:] == b[i + 2:])


class SkillExtractor:
    """Stage 3b: taxonomy skills found by name or alias - or with one typo for names of 7+ characters - in reading
    order. A skill is preferred when its sentence is preferred, otherwise required."""

    def __init__(self, taxonomy_db=None):
        tax = taxonomy_db or DEFAULT_TAXONOMY
        exact = set(tax.get("case_sensitive", []))
        self.patterns, self.typo_names = [], []
        for skill, aliases in tax["skills"].items():
            names = [skill] + list(aliases)
            self.patterns.append((skill, [re.compile(rf"(?<![\w.+#]){re.escape(n)}(?![\w+#])",
                                                     0 if n in exact else re.I) for n in names]))
            if skill not in exact:
                self.typo_names += [(n.lower(), skill) for n in names if len(n) >= 7 and n not in exact]

    def _find(self, sentences):
        found = []
        for sentence in sentences:
            hits, spans = [], []
            for skill, patterns in self.patterns:
                m = min(filter(None, (p.search(sentence) for p in patterns)), key=lambda m: m.start(), default=None)
                if m:
                    hits.append((m.start(), m.group(0), skill))
                    spans.append(m.span())
            matched = {skill for _, _, skill in hits}
            words = list(WORD.finditer(sentence))
            for i in range(len(words)):                      # one-typo matches over windows of 1-3 words
                for j in range(i, min(i + 3, len(words))):
                    start, end = words[i].start(), words[j].end()
                    phrase = sentence[start:end].lower()
                    if len(phrase) < 7 or any(start < e and s < end for s, e in spans):
                        continue
                    skill = next((sk for name, sk in self.typo_names if sk not in matched and name[0] == phrase[0]
                                  and name.count(" ") == phrase.count(" ") and _one_edit(phrase, name)), None)
                    if skill:
                        hits.append((start, skill, skill))
                        spans.append((start, end))
                        matched.add(skill)
            found += [name for _, name, _ in sorted(hits)]
        return found

    def extract(self, sections: dict) -> dict:
        return {"raw_required": self._find(_sentences(sections, "summary", "requirements", "responsibilities")),
                "raw_preferred": self._find(sections["preferred"])}


class ExperienceExtractor:
    """Stage 3c: years of experience from the first statement in the JD - '2-4 years' / '2 to 4 years' (range),
    '3+ years', 'minimum 5 years', 'at least 5 years', '5 years of experience' (minimum). Facts such as 'in business
    for 20 years' are not experience requirements."""

    PATTERNS = [(re.compile(r"\b(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\s*\+?\s*years?\b", re.I), "range"),
                (re.compile(r"\b(\d{1,2})\s*\+\s*years?\b", re.I), "min"),
                (re.compile(r"\b(?:minimum|at least|min\.?)\s*(?:of\s*)?(\d{1,2})\s*\+?\s*years?\b", re.I), "min"),
                (re.compile(r"\b(\d{1,2})\s*years?(?:'s?)?(?=(?:\s+of)?(?:\s+[\w-]+){0,3}?\s+experience\b)", re.I),
                 "min")]

    def extract(self, sections: dict) -> dict:
        text = _document_text(sections)
        hits = [(m.start(), n, m, kind)
                for n, (pattern, kind) in enumerate(self.PATTERNS) for m in pattern.finditer(text)]
        if not hits:
            return {"min_years": None, "max_years": None, "stated": False}
        _, _, m, kind = min(hits, key=lambda h: h[:2])
        if kind == "range":
            lo, hi = sorted((int(m.group(1)), int(m.group(2))))
            return {"min_years": lo, "max_years": hi, "stated": True}
        return {"min_years": int(m.group(1)), "max_years": None, "stated": True}


def _lowest_degree(sentences):
    text = " ".join(sentences)
    return next((level for level, pattern in DEGREES if re.search(pattern, text, re.I)), None)


def _certifications(required, preferred):
    certs, seen = [], set()
    for sentences, suffix in ((required, ""), (preferred, " (preferred)")):
        for sentence in sentences:
            for m in CERT_RE.finditer(sentence):
                words = m.group("vendor").split()
                while words and words[0].lower() in CERT_STOPWORDS:
                    words.pop(0)
                if not words and m.group("subject"):
                    words = m.group("subject").split()
                tail = m.group("tail").split()
                while tail and tail[-1].lower() in CERT_STOPWORDS:
                    tail.pop()
                name = " ".join(words + ["Certified"] + tail)
                if (words or tail) and name not in seen:
                    seen.add(name)
                    certs.append(name + suffix)
    return certs


class EducationExtractor:
    """Stage 3d: the lowest degree level the JD accepts ('(preferred)' when only a preferred sentence names one,
    '/ Equivalent experience' when experience can replace it), the field of study named next to a degree, and
    certifications ('(preferred)' when their sentence is)."""

    def __init__(self, taxonomy_db=None):
        self.fields = list((taxonomy_db or DEFAULT_TAXONOMY).get("fields_of_study", []))

    def _field(self, sentences):
        for sentence in sentences:
            if DEGREE_MENTION.search(sentence):
                hits = [(m.start(), f) for f in self.fields
                        for m in [re.search(rf"(?<!\w){re.escape(f)}(?!\w)", sentence, re.I)] if m]
                if hits:
                    return min(hits)[1]
        return None

    def extract(self, sections: dict) -> dict:
        required = _sentences(sections, "summary", "requirements", "responsibilities")
        preferred = sections["preferred"]
        level, suffix = _lowest_degree(required), ""
        if level is None:
            level, suffix = _lowest_degree(preferred), " (preferred)"
        if level:
            if EQUIVALENT_EXPERIENCE.search(" ".join(required + preferred)):
                level += " / Equivalent experience"
            level += suffix
        return {"degree_level": level, "field_of_study": self._field(required + preferred),
                "certifications": _certifications(required, preferred)}


class SynonymNormalizer:
    """Stage 4: canonical skill names (alias -> taxonomy name), skill synonyms for every extracted skill, role
    variants and the domain experience the role implies."""

    def __init__(self, taxonomy_db=None):
        tax = taxonomy_db or DEFAULT_TAXONOMY
        self.skills, self.roles = tax["skills"], tax["roles"]
        self.alias = {a.lower(): s for s, aliases in self.skills.items() for a in [s] + list(aliases)}

    def _canon(self, names):
        out = []
        for n in names:
            c = self.alias.get(n.lower(), n)
            if c not in out:
                out.append(c)
        return out

    def apply(self, fields: dict) -> dict:
        out = dict(fields)
        required = self._canon(fields["skills"]["raw_required"])
        preferred = [s for s in self._canon(fields["skills"]["raw_preferred"]) if s not in required]
        synonyms = {s: list(self.skills[s]) for s in required + preferred if self.skills.get(s)}
        out["skills"] = {"required_skills": required, "preferred_skills": preferred, "skill_synonyms": synonyms}
        role = self.roles.get(fields["role"]["role_name"] or "", {})
        out["role"] = dict(fields["role"], role_variants=list(role.get("variants", [])))
        out["experience"] = dict(fields["experience"], domain_experience=[role["domain"]] if role.get("domain") else [])
        return out


class JobRequirementObjectBuilder:
    """Stage 5: the Job Requirement Object - fields assembled, a confidence score per field (and their mean as
    confidence_score), checked against SCHEMA, serialised to JSON as the AI-friendly JD profile."""

    def __init__(self, ai_profile_version=AI_PROFILE_VERSION):
        self.ai_profile_version = ai_profile_version

    def build(self, fields: dict, source_id=None, source_text="") -> dict:
        role, skills, exp, edu = fields["role"], fields["skills"], fields["experience"], fields["education"]
        lo, hi = exp["min_years"], exp["max_years"]
        if not exp["stated"]:                    # no years in the text: the seniority level implies the usual range
            lo, hi = SENIORITY_YEARS.get(role["seniority_level"], (None, None))
        conf = {"role": (0.95 if role["in_taxonomy"] and role["seniority_level"] else 0.8 if role["in_taxonomy"] else
                         0.6 if role["role_name"] else 0.4),
                "skills": 0.95 if skills["required_skills"] else 0.5,
                "experience": 0.95 if exp["stated"] else 0.85 if lo is not None else 0.5,
                "education": (0.9 if edu["degree_level"] and edu["field_of_study"] else
                              0.75 if edu["degree_level"] and "Equivalent" in edu["degree_level"] else
                              0.8 if edu["degree_level"] else 0.6)}
        mean = sum(Decimal(str(v)) for v in conf.values()) / len(conf)
        obj = {
            "role": {"role_name": role["role_name"], "seniority_level": role["seniority_level"],
                     "role_variants": role["role_variants"]},
            "skills": {k: skills[k] for k in ("required_skills", "preferred_skills", "skill_synonyms")},
            "experience": {"min_years": lo, "max_years": hi, "domain_experience": exp["domain_experience"]},
            "education": {k: edu[k] for k in ("degree_level", "field_of_study", "certifications")},
            "metadata": {
                "source_id": source_id or "jd_" + hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:8],
                "parsed_timestamp": datetime.now(timezone.utc).strftime(TIMESTAMP_FORMAT),
                "confidence_score": float(mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                "field_confidence": conf,
                "ai_profile_version": self.ai_profile_version,
            },
        }
        self.validate(obj)
        return obj

    @staticmethod
    def validate(obj: dict) -> None:
        """Raise ValueError unless obj has exactly the SCHEMA groups and keys, the right types and sane values."""
        if not isinstance(obj, dict) or set(obj) != set(SCHEMA):
            raise ValueError(f"Job Requirement Object must have exactly the groups {list(SCHEMA)}")
        for group, keys in SCHEMA.items():
            if not isinstance(obj[group], dict) or set(obj[group]) != set(keys):
                raise ValueError(f"{group} must have exactly the keys {list(keys)}")
            for key, types in keys.items():
                value = obj[group][key]
                if isinstance(value, bool) or not isinstance(value, types):
                    raise ValueError(f"{group}.{key} has the wrong type: {value!r}")
                if isinstance(value, list) and not all(isinstance(v, str) for v in value):
                    raise ValueError(f"{group}.{key} must be a list of strings")
        synonyms = obj["skills"]["skill_synonyms"]
        if not all(isinstance(v, list) and all(isinstance(a, str) for a in v) for v in synonyms.values()):
            raise ValueError("skills.skill_synonyms must map each skill to a list of strings")
        lo, hi = obj["experience"]["min_years"], obj["experience"]["max_years"]
        if (lo is not None and lo < 0) or (hi is not None and (hi < 0 or (lo is not None and hi < lo))):
            raise ValueError(f"experience range {lo}-{hi} is not valid")
        meta = obj["metadata"]
        if set(meta["field_confidence"]) != set(CONFIDENCE_FIELDS):
            raise ValueError(f"metadata.field_confidence must score {list(CONFIDENCE_FIELDS)}")
        scores = [meta["confidence_score"]] + list(meta["field_confidence"].values())
        if not all(isinstance(s, NUMBER) and not isinstance(s, bool) and 0 <= s <= 1 for s in scores):
            raise ValueError("confidence scores must be numbers between 0 and 1")
        if not meta["source_id"]:
            raise ValueError("metadata.source_id must not be empty")
        try:
            datetime.strptime(meta["parsed_timestamp"], TIMESTAMP_FORMAT)
        except ValueError:
            raise ValueError(f"metadata.parsed_timestamp must look like 2026-08-17T10:42:00Z, "
                             f"not {meta['parsed_timestamp']!r}") from None

    @staticmethod
    def to_json(obj) -> str:
        """The AI-friendly JD profile as JSON text (two-space indent, UTF-8 characters kept)."""
        return json.dumps(obj, indent=2, ensure_ascii=False)


class JobDescriptionParser:
    """Day 6 module interface: raw JD text in, validated Job Requirement Object (dict) out.

    taxonomy_db  skill / role taxonomy shared by every stage (default: DEFAULT_TAXONOMY)
    config       optional settings - {"ai_profile_version": "1.0"}
    """

    CONFIG_KEYS = ("ai_profile_version",)

    def __init__(self, taxonomy_db=None, config=None):
        taxonomy_db = taxonomy_db or DEFAULT_TAXONOMY
        unknown = set(config or {}) - set(self.CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}; supported: {list(self.CONFIG_KEYS)}")
        self.config = {"ai_profile_version": AI_PROFILE_VERSION, **(config or {})}
        self.normalizer = TextNormalizer()
        self.segmenter = SectionSegmenter()
        self.extractors = {
            "role": RoleExtractor(taxonomy_db),
            "skills": SkillExtractor(taxonomy_db),
            "experience": ExperienceExtractor(),
            "education": EducationExtractor(taxonomy_db),
        }
        self.synonym_normalizer = SynonymNormalizer(taxonomy_db)
        self.builder = JobRequirementObjectBuilder(self.config["ai_profile_version"])

    def parse(self, raw_jd_text: str, source_id=None) -> dict:
        """Parse one JD. source_id becomes metadata.source_id (default: 'jd_' + a hash of the text)."""
        if not isinstance(raw_jd_text, str):
            raise TypeError("raw_jd_text must be a string")
        clean_text = self.normalizer.normalize(raw_jd_text)
        sections = self.segmenter.segment(clean_text)
        fields = {k: e.extract(sections) for k, e in self.extractors.items()}
        fields = self.synonym_normalizer.apply(fields)
        return self.builder.build(fields, source_id=source_id, source_text=raw_jd_text)

    def parse_to_json(self, raw_jd_text: str, source_id=None) -> str:
        """parse() serialised as the AI-friendly JSON profile."""
        return self.builder.to_json(self.parse(raw_jd_text, source_id))


SAMPLE_JDS = {  # the two inputs of the Day 6 report (Sample Output - Example 1 / Example 2)
    "jd_00231": "We are hiring a Senior Backend Engineer with 5+ years of experience in Java and Spring Boot. "
                "Bachelor's degree in Computer Science required. AWS certification is a plus.",
    "jd_00232": "Looking for a Data Analyst, entry-level, proficient in SQL and Excel. Associate's degree or "
                "equivalent experience accepted.",
}


def selftest() -> int:
    """The sample files must be the parser's output, and known pitfalls must stay fixed. Returns the exit code."""
    samples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "parser_data", "day_06")
    results = []

    def check(name, got, expected):
        results.append(got == expected)
        print(f"[{'PASS' if got == expected else 'FAIL'}] {name}" +
              ("" if got == expected else f": got {got!r}, expected {expected!r}"))

    def parse(text, taxonomy=None):
        return JobDescriptionParser(taxonomy).parse(text)

    for n, (sid, text) in enumerate(SAMPLE_JDS.items(), 1):
        name = f"sample_output_example_{n}.json"
        try:
            with open(os.path.join(samples, name), encoding="utf-8") as f:
                expected = json.load(f)
            got = JobDescriptionParser().parse(text, source_id=sid)
            got["metadata"]["parsed_timestamp"] = expected["metadata"]["parsed_timestamp"]  # differs on every run
        except (OSError, ValueError, KeyError, TypeError) as e:
            got, expected = repr(e), f"a readable {name}"
        check(f"{name} is the parser output for {sid}", got, expected)

    o = parse("Senior Backend Engineer. You will mentor junior engineers and lead design reviews.")
    check("seniority is the cue nearest to the title", (o["role"]["role_name"], o["role"]["seniority_level"]),
          ("Backend Engineer", "Senior"))
    o = parse("Software Engineer - Backend role with Java.")
    check("the longest role name wins a tie", o["role"]["role_name"], "Backend Engineer")
    o = parse("We are hiring a Senior DevOps Engineer with Docker and Kubernetes.")
    check("a title outside the taxonomy is kept",
          (o["role"]["role_name"], o["role"]["seniority_level"], o["skills"]["required_skills"]),
          ("DevOps Engineer", "Senior", ["Docker", "Kubernetes"]))
    o = parse("Data Analyst to build reporting systems; you must be able to explain jobs and programs to teams.")
    check("'be', 'systems', 'jobs' are no degree", o["education"]["degree_level"], None)
    o = parse("BS/MS in Computer Science or Statistics required.")
    check("lowest accepted degree and its field", (o["education"]["degree_level"], o["education"]["field_of_study"]),
          ("Bachelor's", "Computer Science"))
    o = parse("Data Scientist with Python. Master's degree preferred.")
    check("a degree named only as preferred", o["education"]["degree_level"], "Master's (preferred)")
    o = parse("In business for 20 years. Hiring a Data Analyst with 2 to 4 years of experience in SQL.")
    check("experience range; company age ignored", (o["experience"]["min_years"], o["experience"]["max_years"]),
          (2, 4))
    o = parse("You will excel at reporting and react quickly to change. Excel and Power BI required.")
    check("word-like skills count only with capitals", o["skills"]["required_skills"], ["Excel", "Power BI"])
    o = parse("Frontend Developer with JS, ReactJS and Kubernets. Typescript is a plus.")
    check("aliases and a typo map to canonical skills",
          (o["role"]["role_name"], o["skills"]["required_skills"], o["skills"]["preferred_skills"],
           sorted(o["skills"]["skill_synonyms"])),
          ("Frontend Engineer", ["JavaScript", "React", "Kubernetes"], ["TypeScript"],
           ["JavaScript", "Kubernetes", "React", "TypeScript"]))
    o = parse("AWS Certified Solutions Architect required. Relevant certifications are a plus.")
    check("certification names", o["education"]["certifications"], ["AWS Certified Solutions Architect"])
    custom = {"skills": {"Terraform": ["TF"]}, "fields_of_study": ["Cloud Computing"],
              "roles": {"DevOps Engineer": {"variants": ["SRE"], "domain": "infrastructure"}}}
    o = parse("Hiring an SRE with Terraform. Bachelor's degree in Cloud Computing.", custom)
    check("a custom taxonomy reaches every stage",
          (o["role"]["role_name"], o["skills"]["required_skills"], o["experience"]["domain_experience"],
           o["education"]["field_of_study"]), ("DevOps Engineer", ["Terraform"], ["infrastructure"], "Cloud Computing"))
    o = parse("<p>Sr. Data Analyst w/ SQL &amp; Excel, 3+ yrs exp.</p><p>We are an equal opportunity employer.</p>")
    check("HTML, abbreviations and boilerplate",
          (o["role"]["seniority_level"], o["skills"]["required_skills"], o["experience"]["min_years"]),
          ("Senior", ["SQL", "Excel"], 3))
    def outcome(fn, *args):
        try:
            fn(*args)
            return "accepted"
        except ValueError:
            return "ValueError"

    good = parse("Data Analyst with SQL.")
    for label, damage in (("a missing key", lambda x: x["skills"].pop("preferred_skills")),
                          ("a score above 1", lambda x: x["metadata"].update(confidence_score=1.5))):
        bad = json.loads(json.dumps(good))
        damage(bad)
        check(f"the validator rejects {label}", outcome(JobRequirementObjectBuilder.validate, bad), "ValueError")
    check("unknown config keys are rejected", outcome(JobDescriptionParser, None, {"version": "2"}), "ValueError")
    parser = JobDescriptionParser(config={"ai_profile_version": "1.1"})
    a, b = parser.parse("Data Analyst with SQL."), parser.parse("Data Analyst with SQL.")
    check("stable source_id, JSON round trip, config",
          (a["metadata"]["source_id"] == b["metadata"]["source_id"], json.loads(parser.builder.to_json(a)) == a,
           a["metadata"]["ai_profile_version"]), (True, True, "1.1"))
    print(f"self-test: {sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Day 6 - Job Description Parsing System")
    ap.add_argument("files", nargs="*", help="job description text files (default: the two sample JDs of the report)")
    ap.add_argument("--selftest", action="store_true", help="check the parser against the sample outputs")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    if args.selftest:
        return selftest()
    if args.files:
        jds = []
        for path in args.files:
            try:
                with open(path, encoding="utf-8-sig") as f:
                    jds.append((os.path.splitext(os.path.basename(path))[0], f.read()))
            except (OSError, UnicodeDecodeError) as e:
                ap.error(f"cannot read {path}: {e}")
    else:
        jds = list(SAMPLE_JDS.items())
    parser = JobDescriptionParser()
    profiles = [parser.parse(text, source_id=sid) for sid, text in jds]
    print(JobRequirementObjectBuilder.to_json(profiles[0] if len(profiles) == 1 else profiles))
    return 0


if __name__ == "__main__":
    sys.exit(main())
