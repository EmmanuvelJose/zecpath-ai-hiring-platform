"""
=====================================================================
 Day 13 – ATS (Applicant Tracking System) Scoring Formula Design
=====================================================================
Deliverables implemented in this single file:
    1. ATS Scoring Engine        -> class ATSScoringEngine
    2. Configurable Weight System -> class WeightConfig
    3. Candidate Score Generator  -> class CandidateScoreGenerator

Design goals (from the brief):
    - Transparent / explainable scoring (every sub-score + weight shown)
    - Parameters: Skill Match, Experience Relevance,
                  Education Alignment, Semantic Similarity
    - Dynamic (per-role) weight system
    - Graceful handling of missing data
=====================================================================
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math


# ---------------------------------------------------------------------
# 1. CONFIGURABLE WEIGHT SYSTEM
# ---------------------------------------------------------------------
@dataclass
class WeightConfig:
    """
    Holds the weight (importance) assigned to each scoring parameter
    for a specific job role. Weights need not be pre-normalised to 1.0
    -- normalise() takes care of that, so recruiters can enter numbers
    like 40/30/20/10 (percent) instead of fractions.
    """
    role: str
    skill_match: float
    experience_relevance: float
    education_alignment: float
    semantic_similarity: float

    def normalise(self) -> Dict[str, float]:
        total = (self.skill_match + self.experience_relevance +
                 self.education_alignment + self.semantic_similarity)
        if total <= 0:
            raise ValueError(f"Weights for role '{self.role}' sum to zero.")
        return {
            "skill_match": self.skill_match / total,
            "experience_relevance": self.experience_relevance / total,
            "education_alignment": self.education_alignment / total,
            "semantic_similarity": self.semantic_similarity / total,
        }


class WeightRegistry:
    """
    Central, editable registry of weight profiles, one per role.
    This is what makes the system 'dynamic' / configurable --
    HR can add or edit a role's weight profile without touching
    the scoring engine code at all.
    """

    def __init__(self):
        self._profiles: Dict[str, WeightConfig] = {}
        self._load_defaults()

    def _load_defaults(self):
        # Example default profiles - fully editable at runtime
        self.register(WeightConfig("software_engineer",
                                    skill_match=45, experience_relevance=25,
                                    education_alignment=10, semantic_similarity=20))
        self.register(WeightConfig("data_scientist",
                                    skill_match=40, experience_relevance=20,
                                    education_alignment=20, semantic_similarity=20))
        self.register(WeightConfig("sales_executive",
                                    skill_match=25, experience_relevance=40,
                                    education_alignment=5, semantic_similarity=30))
        self.register(WeightConfig("default",
                                    skill_match=30, experience_relevance=30,
                                    education_alignment=20, semantic_similarity=20))

    def register(self, config: WeightConfig):
        self._profiles[config.role.lower()] = config

    def get(self, role: str) -> WeightConfig:
        return self._profiles.get(role.lower(), self._profiles["default"])

    def list_roles(self) -> List[str]:
        return list(self._profiles.keys())


# ---------------------------------------------------------------------
# 1. ATS SCORING ENGINE
# ---------------------------------------------------------------------
@dataclass
class CandidateProfile:
    """Raw input data extracted from a resume / application."""
    name: str
    candidate_skills: List[str] = field(default_factory=list)
    required_skills: List[str] = field(default_factory=list)
    years_experience: Optional[float] = None
    years_experience_required: Optional[float] = None
    education_level: Optional[str] = None          # e.g. "bachelor", "master", "phd"
    education_level_required: Optional[str] = None
    resume_text: Optional[str] = None
    job_description_text: Optional[str] = None


# Education levels ranked so alignment can be scored even when the
# candidate's degree is higher/lower than required (partial credit).
_EDU_RANK = {"none": 0, "diploma": 1, "bachelor": 2, "master": 3, "phd": 4}


class ATSScoringEngine:
    """
    Core engine that converts a CandidateProfile into an explainable
    score, using the weight profile for the target role.

    Every sub-score is 0-100. The final score is the weighted sum.
    Missing data is handled by:
        - Excluding that parameter from the weighted sum, and
        - Re-normalising remaining weights so the score stays 0-100
          (rather than silently penalising a candidate for a field
          the parser could not extract).
    """

    def __init__(self, weight_registry: WeightRegistry):
        self.weight_registry = weight_registry

    # ---- individual sub-scorers ------------------------------------
    @staticmethod
    def score_skill_match(candidate: CandidateProfile) -> Optional[float]:
        if not candidate.required_skills:
            return None  # missing data -> cannot compute
        required = {s.strip().lower() for s in candidate.required_skills}
        have = {s.strip().lower() for s in candidate.candidate_skills}
        if not required:
            return None
        matched = required & have
        return round(100 * len(matched) / len(required), 2)

    @staticmethod
    def score_experience_relevance(candidate: CandidateProfile) -> Optional[float]:
        yrs = candidate.years_experience
        req = candidate.years_experience_required
        if yrs is None or req is None or req <= 0:
            return None
        ratio = yrs / req
        # Reward meeting/exceeding requirement; taper off (avoid over-crediting)
        score = 100 * min(1.0, ratio) if ratio <= 1 else 100 * min(1.2, 1 + (ratio - 1) * 0.2)
        return round(min(score, 100), 2)

    @staticmethod
    def score_education_alignment(candidate: CandidateProfile) -> Optional[float]:
        cand_lvl = (candidate.education_level or "").strip().lower()
        req_lvl = (candidate.education_level_required or "").strip().lower()
        if cand_lvl not in _EDU_RANK or req_lvl not in _EDU_RANK:
            return None
        diff = _EDU_RANK[cand_lvl] - _EDU_RANK[req_lvl]
        if diff >= 0:
            return 100.0                     # meets or exceeds requirement
        # one level below -> 60, two levels below -> 30, else 0
        return {(-1): 60.0, (-2): 30.0}.get(diff, 0.0)

    @staticmethod
    def score_semantic_similarity(candidate: CandidateProfile) -> Optional[float]:
        """
        Lightweight cosine-similarity on bag-of-words as a stand-in for
        an embedding model (swap in a real embedding call in production,
        e.g. sentence-transformers or an API embedding endpoint).
        """
        a, b = candidate.resume_text, candidate.job_description_text
        if not a or not b:
            return None
        va, vb = ATSScoringEngine._vectorise(a), ATSScoringEngine._vectorise(b)
        sim = ATSScoringEngine._cosine(va, vb)
        return round(sim * 100, 2)

    @staticmethod
    def _vectorise(text: str) -> Dict[str, int]:
        vec: Dict[str, int] = {}
        for word in text.lower().split():
            word = "".join(c for c in word if c.isalnum())
            if word:
                vec[word] = vec.get(word, 0) + 1
        return vec

    @staticmethod
    def _cosine(a: Dict[str, int], b: Dict[str, int]) -> float:
        common = set(a) & set(b)
        dot = sum(a[w] * b[w] for w in common)
        mag_a = math.sqrt(sum(v * v for v in a.values()))
        mag_b = math.sqrt(sum(v * v for v in b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    # ---- main scoring entry point -----------------------------------
    def score(self, candidate: CandidateProfile, role: str) -> "ScoreResult":
        weights = self.weight_registry.get(role).normalise()

        raw_scores = {
            "skill_match": self.score_skill_match(candidate),
            "experience_relevance": self.score_experience_relevance(candidate),
            "education_alignment": self.score_education_alignment(candidate),
            "semantic_similarity": self.score_semantic_similarity(candidate),
        }

        # --- handle missing data: drop missing params, re-normalise weights ---
        available = {k: v for k, v in raw_scores.items() if v is not None}
        missing = [k for k, v in raw_scores.items() if v is None]

        if not available:
            return ScoreResult(candidate.name, role, 0.0, raw_scores, weights, missing,
                                note="All scoring parameters missing - score defaults to 0.")

        active_weight_sum = sum(weights[k] for k in available)
        adjusted_weights = {k: weights[k] / active_weight_sum for k in available}

        final_score = sum(available[k] * adjusted_weights[k] for k in available)

        return ScoreResult(
            candidate_name=candidate.name,
            role=role,
            final_score=round(final_score, 2),
            raw_scores=raw_scores,
            configured_weights=weights,
            missing_params=missing,
            adjusted_weights=adjusted_weights,
        )


@dataclass
class ScoreResult:
    """Explainable output: everything needed to justify the final score."""
    candidate_name: str
    role: str
    final_score: float
    raw_scores: Dict[str, Optional[float]]
    configured_weights: Dict[str, float]
    missing_params: List[str]
    adjusted_weights: Optional[Dict[str, float]] = None
    note: Optional[str] = None

    def explain(self) -> str:
        lines = [
            f"Candidate: {self.candidate_name}  |  Role: {self.role}",
            f"FINAL SCORE: {self.final_score} / 100",
            "-" * 50,
        ]
        for param, raw in self.raw_scores.items():
            cfg_w = round(self.configured_weights[param] * 100, 1)
            if raw is None:
                lines.append(f"  {param:22s}: MISSING DATA (configured weight {cfg_w}% "
                              f"-> redistributed to other parameters)")
            else:
                adj_w = round((self.adjusted_weights or {}).get(param, 0) * 100, 1)
                contribution = round(raw * (self.adjusted_weights or {}).get(param, 0), 2)
                lines.append(f"  {param:22s}: score={raw:6.2f}  "
                              f"configured_weight={cfg_w:5.1f}%  "
                              f"applied_weight={adj_w:5.1f}%  "
                              f"contribution={contribution:6.2f}")
        if self.missing_params:
            lines.append(f"Missing parameters: {', '.join(self.missing_params)}")
        if self.note:
            lines.append(f"Note: {self.note}")
        return "\n".join(lines)


# ---------------------------------------------------------------------
# 3. CANDIDATE SCORE GENERATOR
# ---------------------------------------------------------------------
class CandidateScoreGenerator:
    """
    Batch-processes a list of CandidateProfile objects against a role,
    returning ranked, explainable results. This is the component a
    recruiter-facing UI or API endpoint would call directly.
    """

    def __init__(self, engine: ATSScoringEngine):
        self.engine = engine

    def generate(self, candidates: List[CandidateProfile], role: str) -> List[ScoreResult]:
        results = [self.engine.score(c, role) for c in candidates]
        results.sort(key=lambda r: r.final_score, reverse=True)
        return results

    def generate_report(self, candidates: List[CandidateProfile], role: str) -> str:
        results = self.generate(candidates, role)
        lines = [f"ATS Candidate Ranking Report — Role: {role}", "=" * 60]
        for rank, r in enumerate(results, start=1):
            lines.append(f"\nRank #{rank}")
            lines.append(r.explain())
        return "\n".join(lines)


# ---------------------------------------------------------------------
# DEMO / USAGE EXAMPLE
# ---------------------------------------------------------------------
if __name__ == "__main__":
    registry = WeightRegistry()
    engine = ATSScoringEngine(registry)
    generator = CandidateScoreGenerator(engine)

    candidates = [
        CandidateProfile(
            name="Asha Menon",
            candidate_skills=["python", "sql", "django", "aws"],
            required_skills=["python", "sql", "docker", "aws"],
            years_experience=4,
            years_experience_required=3,
            education_level="bachelor",
            education_level_required="bachelor",
            resume_text="Experienced backend developer skilled in Python, SQL and AWS cloud deployment.",
            job_description_text="Looking for a backend developer with Python, SQL, Docker and AWS experience.",
        ),
        CandidateProfile(
            name="Rahul Verma",
            candidate_skills=["java", "spring", "sql"],
            required_skills=["python", "sql", "docker", "aws"],
            years_experience=2,
            years_experience_required=3,
            education_level="master",
            education_level_required="bachelor",
            resume_text=None,  # missing resume text -> semantic similarity unavailable
            job_description_text="Looking for a backend developer with Python, SQL, Docker and AWS experience.",
        ),
    ]

    print(generator.generate_report(candidates, role="software_engineer"))
