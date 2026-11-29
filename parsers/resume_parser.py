"""
resume_parser.py

Parses raw resume text/files into a structured candidate dictionary.
This is a lightweight rule-based sample parser meant as a starting point.
Swap in a real NLP/PDF-extraction pipeline (e.g. spaCy, pdfplumber) later.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict

from utils.logger import get_logger

logger = get_logger(__name__)

SKILL_KEYWORDS = [
    "Python", "SQL", "Java", "C++", "Machine Learning", "Deep Learning",
    "REST APIs", "Docker", "Kubernetes", "AWS", "Git", "React", "Node.js",
]


def parse_resume_text(text: str) -> dict:
    """Extract basic fields from raw resume text using simple heuristics."""
    logger.info("Parsing resume text (%d chars)", len(text))

    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    phone_match = re.search(r"\+?\d[\d\-\s]{7,}\d", text)

    found_skills = [s for s in SKILL_KEYWORDS if s.lower() in text.lower()]

    name = text.strip().splitlines()[0].strip() if text.strip() else "Unknown"

    parsed = {
        "name": name,
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0) if phone_match else None,
        "skills": found_skills,
    }
    logger.debug("Parsed resume result: %s", parsed)
    return parsed


def parse_resume_file(file_path: str) -> dict:
    """Load a .txt resume file from disk and parse it."""
    path = Path(file_path)
    if not path.exists():
        logger.error("Resume file not found: %s", file_path)
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    text = path.read_text(encoding="utf-8")
    return parse_resume_text(text)


def parse_resume(raw_resume: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the fields needed by downstream AI modules."""
    return {
        "name": str(raw_resume.get("name", "")).strip(),
        "email": str(raw_resume.get("email", "")).strip(),
        "skills": [str(skill).strip() for skill in raw_resume.get("skills", [])],
        "experience_years": float(raw_resume.get("experience_years", 0)),
        "education": str(raw_resume.get("education", "")).strip(),
        "summary": str(raw_resume.get("summary", "")).strip(),
    }


def load_structured_resume(json_path: str) -> dict:
    """Load an already-structured resume JSON (e.g. from data/)."""
    path = Path(json_path)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    logger.info("Loaded structured resume for candidate_id=%s", data.get("candidate_id"))
    return data


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent.parent / "data" / "parser_data" / "day_03" / "sample_resume.txt"
    result = parse_resume_file(str(sample_path))
    print(json.dumps(result, indent=2))
