"""
Day 11 - Education & Certification Parsing
=============================================================
Detects academic qualifications and professional certifications
from resume text, normalizes them, tags certifications with a
relevance category, and produces a Structured Academic Profile.

Deliverables implemented in this single file:
    1. Education & Certification Extraction Module
    2. Structured Academic Profile (dataclasses -> JSON)
    3. Education Relevance Logic (cascading match + scoring)

No external NLP dependencies are required — institution / degree /
year / certification extraction is done with regex + keyword and
fuzzy (difflib) matching, so this file runs anywhere with a plain
Python 3.8+ interpreter.

Run directly to see a full demo:
    python education_certification_parser.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import List, Optional, Dict, Any


# =============================================================
# 1. EDUCATION & CERTIFICATION EXTRACTION MODULE
# =============================================================

# --- Canonical lookup tables (would live in a DB / config file in production) ---

# NOTE: order matters — more specific / longer patterns are listed first so
# e.g. "MBA" is matched before the generic "B.A" pattern could false-positive
# on the "ba" substring inside it. A list of tuples (not a dict) preserves
# this evaluation order explicitly.
DEGREE_PATTERNS: List[tuple] = [
    (r"\bmba\b", "Master of Business Administration"),
    (r"\bph\.?\s?d\b", "Doctor of Philosophy"),
    (r"\bbachelor of technology\b", "Bachelor of Technology"),
    (r"\bmaster of technology\b", "Master of Technology"),
    (r"\bbachelor of science\b", "Bachelor of Science"),
    (r"\bmaster of science\b", "Master of Science"),
    (r"\bb\.?\s?tech\b", "Bachelor of Technology"),
    (r"\bm\.?\s?tech\b", "Master of Technology"),
    (r"\bb\.?\s?sc\b", "Bachelor of Science"),
    (r"\bm\.?\s?sc\b", "Master of Science"),
    (r"\bb\.?\s?e\b", "Bachelor of Engineering"),
    (r"\bm\.?\s?e\b", "Master of Engineering"),
    (r"\bb\.?\s?a\b", "Bachelor of Arts"),
    (r"\bm\.?\s?a\b", "Master of Arts"),
]

INSTITUTION_TRIGGERS = [
    "university", "institute", "college", "school of", "polytechnic",
    "academy", "iit", "nit", "iim",
]

CERT_KEYWORDS: List[str] = [
    "AWS Certified Solutions Architect",
    "AWS Certified Developer",
    "Microsoft Certified: Azure Fundamentals",
    "Google Cloud Professional Cloud Architect",
    "Google Data Analytics",
    "PMP",
    "CFA",
    "Certified Scrum Master",
    "Certified Ethical Hacker",
    "CISSP",
    "Tableau Desktop Specialist",
    "HubSpot Content Marketing",
]

YEAR_RE = re.compile(r"(19|20)\d{2}")
FIELD_OF_STUDY_RE = re.compile(
    r"\bin\s+([A-Z][A-Za-z&,\-\s]{2,60}?)(?:\s+from|\s*,|\s*\(|$)", re.IGNORECASE
)


@dataclass
class EducationEntry:
    degree_type: Optional[str] = None
    field_of_study: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[int] = None
    normalized: bool = True
    confidence: float = 0.0


@dataclass
class CertificationEntry:
    cert_name: str = ""
    issuing_body: Optional[str] = None
    issue_year: Optional[int] = None
    normalized_name: Optional[str] = None
    relevance_tag: Optional[str] = None
    relevance_score: Optional[float] = None


def _similarity(a: str, b: str) -> float:
    """Simple ratio-based fuzzy similarity, used both for cert matching
    and for institution/name normalization."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def extract_degree(line: str) -> Optional[str]:
    """Match a degree token against the canonical DEGREE_PATTERNS table."""
    low = line.lower()
    for pattern, canonical in DEGREE_PATTERNS:
        if re.search(pattern, low):
            return canonical
    return None


def extract_field_of_study(line: str) -> Optional[str]:
    """Pull the noun phrase following 'in' — e.g. 'B.Tech in Computer Science'."""
    match = FIELD_OF_STUDY_RE.search(line)
    if match:
        return match.group(1).strip().title()
    return None


def extract_institution(line: str) -> Optional[str]:
    """Regex/trigger-word based institution detector (NER-free)."""
    low = line.lower()
    for trigger in INSTITUTION_TRIGGERS:
        idx = low.find(trigger)
        if idx != -1:
            # Grab a reasonable window around the trigger word as the institution name
            start = max(0, line.rfind(",", 0, idx) + 1)
            snippet = line[start:].strip()
            # Trim trailing year / degree fragments
            snippet = re.split(r"\s*[-–]\s*\d{4}", snippet)[0]
            snippet = re.split(r",\s*\d{4}", snippet)[0]
            return snippet.strip(" ,.")
    return None


def extract_year(line: str) -> Optional[int]:
    match = YEAR_RE.search(line)
    return int(match.group()) if match else None


def extract_certifications(text: str, fuzzy_threshold: float = 0.82) -> List[CertificationEntry]:
    """Keyword + fuzzy match against the known certification catalog."""
    found: List[CertificationEntry] = []
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    for line in lines:
        low = line.lower()
        matched = False
        # 1. Direct substring match
        for keyword in CERT_KEYWORDS:
            if keyword.lower() in low:
                year = extract_year(line)
                found.append(CertificationEntry(
                    cert_name=keyword,
                    normalized_name=keyword,
                    issue_year=year,
                ))
                matched = True
        if matched:
            continue
        # 2. Fuzzy match (catches typos / slightly different phrasing)
        for keyword in CERT_KEYWORDS:
            if _similarity(line, keyword) >= fuzzy_threshold:
                year = extract_year(line)
                found.append(CertificationEntry(
                    cert_name=line,
                    normalized_name=keyword,
                    issue_year=year,
                ))
                break
    return found


def parse_education_section(section_text: str) -> List[EducationEntry]:
    """Run all field extractors line-by-line over an 'Education' resume section."""
    entries: List[EducationEntry] = []
    for line in section_text.split("\n"):
        if not line.strip():
            continue
        degree = extract_degree(line)
        institution = extract_institution(line)
        if not (degree or institution):
            continue
        entry = EducationEntry(
            degree_type=degree,
            field_of_study=extract_field_of_study(line),
            institution=institution,
            graduation_year=extract_year(line),
        )
        entry.confidence = 0.9 if (degree and institution) else 0.6
        entries.append(entry)
    return entries


# =============================================================
# 3. EDUCATION RELEVANCE LOGIC  (defined before profile builder
#    since the profile builder calls into it)
# =============================================================

# Role -> { exact certifications, related domain keywords }
ROLE_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "cloud engineer": {
        "exact": [
            "aws certified solutions architect",
            "aws certified developer",
            "microsoft certified: azure fundamentals",
            "google cloud professional cloud architect",
        ],
        "related_domains": ["devops", "networking", "linux", "kubernetes", "docker"],
    },
    "data analyst": {
        "exact": [
            "google data analytics",
            "tableau desktop specialist",
        ],
        "related_domains": ["statistics", "excel", "sql", "business intelligence", "power bi"],
    },
    "project manager": {
        "exact": ["pmp"],
        "related_domains": ["agile", "scrum", "leadership"],
    },
}

# Common shorthand -> canonical certification name
ALIAS_TABLE: Dict[str, str] = {
    "aws csa": "aws certified solutions architect",
    "az-900": "microsoft certified: azure fundamentals",
    "gcp pca": "google cloud professional cloud architect",
    "csm": "certified scrum master",
}

RELEVANCE_SCORE_BANDS = {
    "HIGHLY_RELEVANT": (0.90, 1.00),
    "RELEVANT": (0.60, 0.89),
    "MODERATELY_RELEVANT": (0.30, 0.59),
    "NOT_RELEVANT": (0.00, 0.29),
}


def tag_certification(cert_name: str, target_role: str, threshold: float = 0.80) -> Dict[str, Any]:
    """
    Cascading match strategy:
        1. Exact match against the role's taxonomy
        2. Alias / fuzzy match
        3. Related-domain keyword match
        4. Fallback: not relevant
    Returns a dict with 'tag' and 'score'.
    """
    cert = cert_name.strip().lower()
    role = ROLE_TAXONOMY.get(target_role.lower(), {})
    exact_list = role.get("exact", [])
    domains = role.get("related_domains", [])

    # 1. Exact match
    if cert in exact_list:
        return {"tag": "HIGHLY_RELEVANT", "score": 0.95}

    # 2. Alias / fuzzy match
    resolved = ALIAS_TABLE.get(cert, cert)
    best_ratio = max((_similarity(resolved, e) for e in exact_list), default=0.0)
    if resolved in exact_list or best_ratio >= threshold:
        lo, hi = RELEVANCE_SCORE_BANDS["RELEVANT"]
        return {"tag": "RELEVANT", "score": round(lo + best_ratio * (hi - lo), 2)}

    # 3. Domain / category match
    if any(domain in cert for domain in domains):
        lo, hi = RELEVANCE_SCORE_BANDS["MODERATELY_RELEVANT"]
        return {"tag": "MODERATELY_RELEVANT", "score": round((lo + hi) / 2, 2)}

    # 4. No match
    lo, hi = RELEVANCE_SCORE_BANDS["NOT_RELEVANT"]
    return {"tag": "NOT_RELEVANT", "score": round((lo + hi) / 2, 2)}


def apply_relevance_tags(
    certifications: List[CertificationEntry], target_role: str
) -> List[CertificationEntry]:
    """Mutates and returns the certification list with relevance tag + score set."""
    for cert in certifications:
        result = tag_certification(cert.normalized_name or cert.cert_name, target_role)
        cert.relevance_tag = result["tag"]
        cert.relevance_score = result["score"]
    return certifications


# =============================================================
# 2. STRUCTURED ACADEMIC PROFILE
# =============================================================

@dataclass
class ExtractionMeta:
    source_file: str
    parsed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parser_version: str = "edu-cert-parser@1.4.0"
    extraction_confidence: float = 0.0
    flags: List[str] = field(default_factory=list)


@dataclass
class AcademicProfile:
    candidate_id: str
    education: List[EducationEntry] = field(default_factory=list)
    certifications: List[CertificationEntry] = field(default_factory=list)
    extraction_meta: Optional[ExtractionMeta] = None
    profile_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def build_academic_profile(
    candidate_id: str,
    resume_text: str,
    source_file: str,
    target_role: Optional[str] = None,
) -> AcademicProfile:
    """
    End-to-end pipeline:
        raw resume text -> education entries + certification entries
        -> normalization (already applied during extraction)
        -> relevance tagging (if target_role given)
        -> Structured Academic Profile
    """
    education = parse_education_section(resume_text)
    certifications = extract_certifications(resume_text)

    if target_role:
        certifications = apply_relevance_tags(certifications, target_role)

    avg_conf = (
        sum(e.confidence for e in education) / len(education) if education else 0.0
    )

    meta = ExtractionMeta(
        source_file=source_file,
        extraction_confidence=round(avg_conf, 2),
        flags=[] if education or certifications else ["NO_ENTITIES_FOUND"],
    )

    return AcademicProfile(
        candidate_id=candidate_id,
        education=education,
        certifications=certifications,
        extraction_meta=meta,
    )


# =============================================================
# DEMO
# =============================================================

SAMPLE_RESUME_TEXT = """
Education
B.Tech in Computer Science, National Institute of Technology, Calicut - 2021
MBA in Business Administration, Indian Institute of Management, Bangalore, 2023

Certifications
AWS Certified Solutions Architect - Associate, issued 2023
Certified Scrum Master (CSM), 2022
HubSpot Content Marketing, 2021
"""


def main() -> None:
    profile = build_academic_profile(
        candidate_id="CAND-20931",
        resume_text=SAMPLE_RESUME_TEXT,
        source_file="resume_20931.pdf",
        target_role="cloud engineer",
    )
    print(profile.to_json())


if __name__ == "__main__":
    main()
