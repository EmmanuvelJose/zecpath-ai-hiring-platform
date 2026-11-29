from typing import Dict, Any

def screen_candidate(
    candidate: Dict[str, Any],
    minimum_experience: float = 1.0,
    minimum_ats_score: float = 60.0,
    ats_score: float = 0.0,
) -> Dict[str, Any]:
    """Apply simple deterministic screening criteria."""
    experience_ok = candidate.get("experience_years", 0) >= minimum_experience
    ats_ok = ats_score >= minimum_ats_score
    selected = experience_ok and ats_ok

    return {
        "selected": selected,
        "experience_ok": experience_ok,
        "ats_ok": ats_ok,
        "reason": "Meets basic screening criteria" if selected else "Does not meet basic screening criteria",
    }
