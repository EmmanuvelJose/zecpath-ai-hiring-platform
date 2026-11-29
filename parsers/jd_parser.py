"""
jd_parser.py

Parses job description JSON/text into a normalized structure used
downstream by the ATS engine and scoring modules.
"""

import json
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


def load_job_description(json_path: str) -> dict:
    """Load a job description from a JSON file."""
    path = Path(json_path)
    if not path.exists():
        logger.error("Job description file not found: %s", json_path)
        raise FileNotFoundError(f"Job description file not found: {json_path}")

    with path.open(encoding="utf-8") as f:
        jd = json.load(f)

    logger.info("Loaded job description job_id=%s title=%s", jd.get("job_id"), jd.get("title"))
    return jd


def normalize_requirements(jd: dict) -> dict:
    """Flatten required + preferred skills into a normalized lookup structure."""
    required = {s.lower() for s in jd.get("required_skills", [])}
    preferred = {s.lower() for s in jd.get("preferred_skills", [])}

    normalized = {
        "job_id": jd.get("job_id"),
        "title": jd.get("title"),
        "required_skills": required,
        "preferred_skills": preferred,
        "min_experience_years": jd.get("min_experience_years", 0),
    }
    logger.debug("Normalized JD requirements: %s", normalized)
    return normalized


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent.parent / "data" / "parser_data" / "day_03" / "sample_job_description.json"
    jd = load_job_description(str(sample_path))
    print(json.dumps(normalize_requirements(jd), indent=2, default=list))
