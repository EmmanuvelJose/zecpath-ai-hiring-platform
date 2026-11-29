"""
skill_extraction_engine.py
============================
Day 9 Deliverable: Skill Extraction Engine

Pipeline
--------
1. Tokenize resume text into candidate n-gram phrases (1-3 words), after
   splitting it into list items on commas / bullets / newlines / "/" / "|" / ";"
   (a "/" inside an alias such as "UI/UX" is kept).
2. Exact / synonym lookup against the master skill dictionary (punctuation
   around a phrase is ignored: "AWS." and "(ML)" match like "AWS" and "ML").
3. Skill-stack expansion (MERN -> MongoDB, Express.js, React, Node.js); a
   stack acronym counts when written in capitals or followed by "stack"
   ("mean" and "lamp" are also ordinary words).
4. Fuzzy matching (rapidfuzz) to catch spelling variations not in the
   synonym list (aliases of 5+ characters only).
5. Confidence scoring per extracted skill (method + match-quality based).
6. Deduplication & normalization to canonical skill names, merging
   evidence spans and keeping the highest confidence per skill.

Usage
-----
python skill_extraction_engine.py [RESUME.txt] [--out FILE.json]   (no RESUME: the sample resume below)
python skill_extraction_engine.py --selftest
"""

import argparse
import os
import re
import json
import sys
from dataclasses import dataclass, field, asdict
from typing import List, Dict
from rapidfuzz import fuzz, process

from skill_dictionary import CANONICAL_SKILLS, SKILL_STACKS, SLASH_ALIASES, build_lookup_index, validate_dictionary

FUZZY_THRESHOLD = 85  # min rapidfuzz score (0-100) to accept a fuzzy match
FUZZY_MIN_ALIAS_LEN = 5  # shorter aliases match exactly only: one typo away from "git" / "aws" / "node"
                         # are ordinary words ("grit", "laws", "nodes")

ITEM_SPLIT = re.compile(r"[,\n\u2022/|;]")  # list separators in resume text
SLASH_KEEP = "\ue000"  # stands in for the "/" of an alias while the text is split
SLASH_ALIAS_RE = (re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, SLASH_ALIASES)) + r")(?!\w)", re.IGNORECASE)
                  if SLASH_ALIASES else None)
EDGE_PUNCT = re.compile(r"^[^\w.#+]+|[^\w#+]+$")  # punctuation around a word ("(ML)", "'Python'", "JS)")

# Sample resume behind structured_skill_output.json: clean skill lists, spelling mistakes, abbreviations,
# a "MERN stack" mention and a skill at the end of a sentence.
SAMPLE_RESUME = """\
Pyhton, Javscript, js, React js, Node js, Expressjs, MongoDB, SQL
Built a MERN stack app with REST APIs
Machine Learning, Deep Learning, NLP, TensorFlow
Docker, Kubernnetes, Git, AWS Cloud
Deployed the platform on AWS.
project managment, Agail project managment, stakeholder mgmt, negotiaton, strategic plannig
Figma, UX design, Photshop, branding, content wrting
"""


def _alnum(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


@dataclass
class ExtractedSkill:
    skill: str
    category: str
    confidence: float
    method: str          # exact | synonym | stack | fuzzy
    evidence: List[str] = field(default_factory=list)


class SkillExtractionEngine:
    def __init__(self):
        self.lookup = build_lookup_index()          # alias -> canonical
        self.all_aliases = list(self.lookup.keys())  # for fuzzy matching
        self.stack_names = {s.lower(): s for s in SKILL_STACKS}

    # -----------------------------------------------------------------
    # Step 1: candidate phrase generation (1-3 word n-grams + comma splits)
    # -----------------------------------------------------------------
    @staticmethod
    def _items(text: str) -> List[str]:
        # Split on commas / bullets / newlines first (resumes list skills this way); "UI/UX" stays one item
        if SLASH_ALIAS_RE is not None:
            text = SLASH_ALIAS_RE.sub(lambda m: m.group(0).replace("/", SLASH_KEEP), text)
        items = []
        for chunk in ITEM_SPLIT.split(text):
            chunk = chunk.strip().replace(SLASH_KEEP, "/")
            if chunk:
                items.append(chunk)
        return items

    def _phrases(self, text: str) -> Dict[str, tuple]:
        """lower-case phrase -> (phrase as first written, owners), in order of first appearance. A phrase is
        each list item and each 1-3 word n-gram of it. owners holds None for a free occurrence, or the skill
        whose one-word name the word starts when written apart ("Java" in "Java Script" -> JavaScript)."""
        names = {}
        for canon in dict.fromkeys(self.lookup.values()):
            if " " not in canon:
                names.setdefault(_alnum(canon), canon)
        phrases: Dict[str, tuple] = {}

        def add(phrase, owner=None):
            phrases.setdefault(phrase.lower(), (phrase, set()))[1].add(owner)

        for chunk in self._items(text):
            add(chunk)
            words = chunk.split()
            for n in (1, 2, 3):
                for i in range(len(words) - n + 1):
                    owner = names.get(_alnum(words[i] + words[i + 1])) if n == 1 and i + 1 < len(words) else None
                    add(" ".join(words[i:i + n]), owner)
        return phrases

    def _candidate_phrases(self, text: str) -> List[str]:
        # de-dup (case-insensitive) while preserving order
        return [phrase for phrase, _ in self._phrases(text).values()]

    # -----------------------------------------------------------------
    # Step 2-4: match a single phrase -> (canonical_skill, confidence, method) or None
    # -----------------------------------------------------------------
    def _fuzzy_aliases(self) -> List[str]:
        cache = getattr(self, "_fuzzy_cache", None)      # rebuilt when all_aliases is replaced or grows
        if cache is None or cache[0] is not self.all_aliases or cache[1] != len(self.all_aliases):
            cache = (self.all_aliases, len(self.all_aliases),
                     [a for a in self.all_aliases if len(a) >= FUZZY_MIN_ALIAS_LEN])
            self._fuzzy_cache = cache
        return cache[2]

    def _stack_name(self, written: str):
        """The stack a phrase names, or None. A stack acronym (MERN, MEAN, LAMP) counts when written in capitals
        or followed by "stack": "mean" and "lamp" are also ordinary words."""
        name = self.stack_names.get(written.lower())
        if name:
            return name if written.isupper() or not name.isupper() else None
        head, _, last = written.rpartition(" ")
        name = self.stack_names.get(head.lower()) if last.lower() == "stack" else None
        if name and name.isupper() and not head.isupper():   # "MERN stack" is matched by its first word
            return name
        return None

    def _match_phrase(self, phrase: str):
        written = phrase.strip()
        key = written.lower()
        if not key:
            return None

        # punctuation after a phrase ("AWS.", "Machine Learning:") or around a word ("(ML)") is not part of it
        forms = [written, written.rstrip(".,;:!?")]
        if len(written.split()) == 1:
            forms.append(EDGE_PUNCT.sub("", written))
        for form in dict.fromkeys(forms):
            k = form.lower()
            if not k:
                continue

            # (a) Stack expansion check
            stack_name = self._stack_name(form)
            if stack_name:
                return ("__STACK__", stack_name, 0.92, "stack")

            # (b) Exact canonical / synonym match (single lookup, both resolved via alias index)
            if k in self.lookup:
                canon = self.lookup[k]
                if k == canon.lower():
                    return (CANONICAL_SKILLS[canon]["category"], canon, 1.0, "exact")
                return (CANONICAL_SKILLS[canon]["category"], canon, 0.95, "synonym")

        # (c) Fuzzy match (spelling variations) - only for phrases of reasonable length, and not for the plural
        #     of a short alias ("nodes" is not a misspelt "nodejs")
        plural_of_short = len(key) <= FUZZY_MIN_ALIAS_LEN and key.endswith("s") and key[:-1] in self.lookup
        if 2 <= len(key) <= 40 and not plural_of_short:
            best = process.extractOne(key, self._fuzzy_aliases(), scorer=fuzz.ratio)
            if best and best[1] >= FUZZY_THRESHOLD:
                alias, score, _ = best
                canon = self.lookup[alias]
                confidence = round((score / 100) * 0.9, 2)  # cap fuzzy below exact/synonym
                return (CANONICAL_SKILLS[canon]["category"], canon, confidence, "fuzzy")

        return None

    # -----------------------------------------------------------------
    # Step 5-6: full pipeline with confidence scoring, dedup, normalization
    # -----------------------------------------------------------------
    def extract(self, resume_text: str) -> List[ExtractedSkill]:
        found: Dict[str, ExtractedSkill] = {}

        for phrase, owners in self._phrases(resume_text).values():
            result = self._match_phrase(phrase)
            if not result:
                continue
            category, matched, confidence, method = result

            # a word met only as the first piece of another skill's name is not a skill ("Java Script" is not Java)
            if None not in owners and matched not in owners:
                continue

            if method == "stack":
                stack_name = matched
                for canon_skill in SKILL_STACKS[stack_name]:
                    self._merge(found, canon_skill, CANONICAL_SKILLS[canon_skill]["category"],
                                confidence, "stack", f"{phrase} (stack \u2192 {stack_name})")
                continue

            self._merge(found, matched, category, confidence, method, phrase)

        # sort by confidence desc, then alphabetically
        return sorted(found.values(), key=lambda s: (-s.confidence, s.skill))

    @staticmethod
    def _merge(found: Dict[str, ExtractedSkill], skill: str, category: str,
               confidence: float, method: str, evidence: str):
        if skill not in found:
            found[skill] = ExtractedSkill(skill=skill, category=category,
                                           confidence=confidence, method=method,
                                           evidence=[evidence])
        else:
            existing = found[skill]
            # Keep the highest-confidence method, merge evidence
            if confidence > existing.confidence:
                existing.confidence = confidence
                existing.method = method
            if evidence not in existing.evidence:
                existing.evidence.append(evidence)

    @staticmethod
    def to_json(skills: List[ExtractedSkill]) -> str:
        return json.dumps([asdict(s) for s in skills], indent=2)


# ---------------------------------------------------------------------
# Self-test: python skill_extraction_engine.py --selftest
# ---------------------------------------------------------------------
OUTPUT_FILE = "structured_skill_output.json"


def _stored_output():
    """(path, data) of structured_skill_output.json next to this file (Day 9 folder), in ../data/parser_data/day_09
    (repository) or in ../JSON src (code copy); (None, None) when it is not found."""
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.join(here, "..", "data", "parser_data", "day_09"), os.path.join(here, "..", "JSON src")):
        path = os.path.normpath(os.path.join(folder, OUTPUT_FILE))
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return path, json.load(f)
    return None, None


def selftest() -> int:
    engine = SkillExtractionEngine()

    def got(text):
        return {s.skill: (s.method, s.confidence) for s in engine.extract(text)}

    sample = json.loads(engine.to_json(engine.extract(SAMPLE_RESUME)))
    methods = {m: sum(s["method"] == m for s in sample) for m in ("exact", "synonym", "stack", "fuzzy")}
    path, stored = _stored_output()
    checks = [
        ("dictionary is consistent", validate_dictionary() == []),
        ("sample resume: 26 skills, 10 exact / 15 synonym / 1 fuzzy",
         len(sample) == 26 and methods == {"exact": 10, "synonym": 15, "stack": 0, "fuzzy": 1}),
        (f"sample resume output equals {path or OUTPUT_FILE + ' (not found)'}", stored == sample),
        ("synonyms and misspellings give the canonical name",
         got("Pyhton, ReactJS, k8s, Amazon Web Services") == {
             "Python": ("synonym", 0.95), "React": ("synonym", 0.95), "Kubernetes": ("synonym", 0.95),
             "AWS": ("synonym", 0.95)}),
        ("MERN expands to its four skills", got("MERN") == {
            s: ("stack", 0.92) for s in ("MongoDB", "Express.js", "React", "Node.js")}),
        ("a stack acronym counts in capitals or before 'stack', not as an ordinary word",
         set(got("(MEAN)")) == set(got("mean stack developer")) == {"MongoDB", "Express.js", "Angular", "Node.js"}
         and got("the mean of the data, a desk lamp. What do you mean?") == {}),
        ("LAMP expands to SQL only", got("LAMP") == {"SQL": ("stack", 0.92)}),
        ("fuzzy match catches a typo", got("Kubernnetes") == {"Kubernetes": ("fuzzy", 0.86)}),
        ("punctuation around a skill is ignored", got("Deployed on AWS. Built (ML) models; Python: 5 years") == {
            "AWS": ("exact", 1.0), "Machine Learning": ("synonym", 0.95), "Python": ("exact", 1.0)}),
        ("a '/' inside an alias is kept, other '/' split the list", got("UI/UX, Agile/Scrum, Python/Java") == {
            "UI/UX Design": ("synonym", 0.95), "Agile Methodology": ("synonym", 0.95),
            "Python": ("exact", 1.0), "Java": ("exact", 1.0)}),
        ("'Java Script' is JavaScript, not Java", got("Java Script") == {"JavaScript": ("synonym", 0.95)}
         and set(got("Java, Java Script")) == {"Java", "JavaScript"}),
        ("ordinary words are not fuzzy-matched to short skills",
         got("grit, gift cards, labor laws, Kubernetes nodes") == {"Kubernetes": ("exact", 1.0)}),
        ("a degree or a time is not a business skill", got("BA in English, available after 5 PM") == {}),
        ("duplicates merge: highest confidence kept, evidence combined",
         [(s.skill, s.method, s.confidence, s.evidence) for s in engine.extract("React js, React, MERN")
          if s.skill == "React"] == [("React", "exact", 1.0, ["React js", "React", "MERN (stack \u2192 MERN)"])]),
        ("empty text gives no skills", engine.extract("") == [] and engine.extract(" \n, ;") == []),
    ]
    for name, ok in checks:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    passed = sum(ok for _, ok in checks)
    print(f"self-test: {passed}/{len(checks)} passed")
    return 0 if passed == len(checks) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Day 9 skill extraction engine: resume text -> structured skill JSON")
    ap.add_argument("resume", nargs="?", help="UTF-8 resume text file (default: the built-in sample resume)")
    ap.add_argument("--out", help="write the JSON to this file instead of printing it")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.resume:
        with open(a.resume, encoding="utf-8-sig") as f:
            text = f.read()
    else:
        text = SAMPLE_RESUME
    engine = SkillExtractionEngine()
    out = engine.to_json(engine.extract(text))
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out + "\n")
        print(f"{len(json.loads(out))} skills written to {a.out}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
