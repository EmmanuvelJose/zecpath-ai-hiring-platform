from typing import Dict, List, Any

def analyze_ats(candidate: Dict[str, Any], required_keywords: List[str]) -> Dict[str, Any]:
    """Perform a basic ATS keyword match analysis."""
    candidate_text = " ".join([
        candidate.get("summary", ""),
        candidate.get("education", ""),
        " ".join(candidate.get("skills", [])),
    ]).lower()

    matched = [kw for kw in required_keywords if kw.lower() in candidate_text]
    missing = [kw for kw in required_keywords if kw.lower() not in candidate_text]
    score = round((len(matched) / len(required_keywords)) * 100, 2) if required_keywords else 0.0

    return {
        "score": score,
        "matched_keywords": matched,
        "missing_keywords": missing,
    }
