from typing import Dict, Any
import json
from pathlib import Path

from parsers.resume_parser import parse_resume
from ats_engine.ats_analyzer import analyze_ats
from screening_ai.candidate_screening import screen_candidate
from interview_ai.interview_generator import generate_questions
from utils.logger import get_logger

logger = get_logger(__name__)

def calculate_final_score(ats_score: float, experience_years: float, max_experience: float = 5.0) -> float:
    """Combine ATS and normalized experience into a simple 0–100 score."""
    experience_score = min(experience_years / max_experience, 1.0) * 100
    return round((ats_score * 0.7) + (experience_score * 0.3), 2)

def run_pipeline() -> Dict[str, Any]:
    data_path = Path(__file__).resolve().parent.parent / "data" / "parser_data" / "day_03" / "sample_candidate_profile.json"
    raw_resume = json.loads(data_path.read_text(encoding="utf-8"))
    candidate = parse_resume(raw_resume)

    required_keywords = ["Python", "SQL", "Machine Learning"]
    ats = analyze_ats(candidate, required_keywords)

    screening = screen_candidate(
        candidate,
        minimum_experience=1.0,
        minimum_ats_score=60.0,
        ats_score=ats["score"],
    )

    final_score = calculate_final_score(
        ats_score=ats["score"],
        experience_years=candidate["experience_years"],
    )

    questions = generate_questions(
        role="Data Science Engineer",
        skills=candidate["skills"],
        count=5,
    )

    result = {
        "candidate": candidate["name"],
        "ats": ats,
        "screening": screening,
        "final_score": final_score,
        "interview_questions": questions,
    }

    logger.info("Candidate pipeline completed: %s", candidate["name"])
    return result

if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
