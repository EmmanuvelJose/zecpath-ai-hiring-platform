"""
Day 14 - Candidate Ranking & Shortlisting
==========================================
A self-contained pipeline that:
    1. Ranks candidates automatically using a weighted scoring model
       (Auto-Ranking Engine)
    2. Buckets ranked candidates into Auto-Reject / Review / Shortlist
       zones using configurable thresholds (Shortlisting Automation Module)
    3. Produces a clean, recruiter-friendly ranked output (table + CSV)
       (Ranked Candidate Output)

Run directly to see a full demo with sample candidates:
    python3 candidate_ranking_system.py
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """Raw candidate record coming out of screening/assessment stages."""
    candidate_id: str
    name: str
    role_applied: str
    # Raw sub-scores, each expected on a 0-100 scale
    skills_match: float
    experience_score: float
    test_score: float
    interview_score: float

    # Populated later in the pipeline
    final_score: float = field(default=0.0, init=False)
    rank: int = field(default=0, init=False)
    zone: str = field(default="", init=False)


class Zone(str, Enum):
    SHORTLIST = "Shortlist"
    REVIEW = "Review"
    AUTO_REJECT = "Auto-Reject"


# ---------------------------------------------------------------------------
# 1) AUTO-RANKING ENGINE
# ---------------------------------------------------------------------------

class AutoRankingEngine:
    """
    Computes a single weighted 'final_score' per candidate from several
    raw sub-scores, then sorts (ranks) candidates from best to worst.

    Weights must sum to 1.0; they encode how much each signal matters
    for a given role (e.g. a technical role may weight test_score higher).
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "skills_match": 0.35,
        "experience_score": 0.20,
        "test_score": 0.25,
        "interview_score": 0.20,
    }

    def __init__(self, weights: Dict[str, float] | None = None):
        self.weights = weights or self.DEFAULT_WEIGHTS
        total = round(sum(self.weights.values()), 3)
        if total != 1.0:
            raise ValueError(f"Weights must sum to 1.0, got {total}")

    def score(self, candidate: Candidate) -> float:
        """Weighted sum of a candidate's sub-scores -> single 0-100 score."""
        raw = (
            candidate.skills_match * self.weights["skills_match"]
            + candidate.experience_score * self.weights["experience_score"]
            + candidate.test_score * self.weights["test_score"]
            + candidate.interview_score * self.weights["interview_score"]
        )
        return round(raw, 2)

    def rank(self, candidates: List[Candidate]) -> List[Candidate]:
        """Score every candidate, sort descending by score, assign rank #."""
        for c in candidates:
            c.final_score = self.score(c)

        ranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
        for i, c in enumerate(ranked, start=1):
            c.rank = i
        return ranked


# ---------------------------------------------------------------------------
# 2) SHORTLISTING AUTOMATION MODULE
# ---------------------------------------------------------------------------

class ShortlistingModule:
    """
    Applies threshold-based zoning to already-ranked candidates:

        score >= shortlist_threshold        -> Shortlist   (auto-advance)
        reject_threshold <= score < shortlist_threshold -> Review (human call)
        score <  reject_threshold           -> Auto-Reject (auto-decline)
    """

    def __init__(self, shortlist_threshold: float = 75.0,
                 reject_threshold: float = 50.0):
        if reject_threshold >= shortlist_threshold:
            raise ValueError("reject_threshold must be < shortlist_threshold")
        self.shortlist_threshold = shortlist_threshold
        self.reject_threshold = reject_threshold

    def classify(self, candidate: Candidate) -> str:
        if candidate.final_score >= self.shortlist_threshold:
            return Zone.SHORTLIST.value
        if candidate.final_score >= self.reject_threshold:
            return Zone.REVIEW.value
        return Zone.AUTO_REJECT.value

    def apply(self, ranked_candidates: List[Candidate]) -> List[Candidate]:
        for c in ranked_candidates:
            c.zone = self.classify(c)
        return ranked_candidates

    def summary(self, candidates: List[Candidate]) -> Dict[str, int]:
        counts = {z.value: 0 for z in Zone}
        for c in candidates:
            counts[c.zone] += 1
        return counts


# ---------------------------------------------------------------------------
# 3) RANKED CANDIDATE OUTPUT
# ---------------------------------------------------------------------------

class RankedOutputGenerator:
    """Formats the final ranked + zoned list for recruiters."""

    @staticmethod
    def to_table(candidates: List[Candidate]) -> str:
        header = f"{'Rank':<5}{'Name':<18}{'Role':<16}{'Score':<8}{'Zone':<12}"
        lines = [header, "-" * len(header)]
        for c in candidates:
            lines.append(
                f"{c.rank:<5}{c.name:<18}{c.role_applied:<16}"
                f"{c.final_score:<8}{c.zone:<12}"
            )
        return "\n".join(lines)

    @staticmethod
    def top_n(candidates: List[Candidate], n: int = 3) -> List[Candidate]:
        return candidates[:n]

    @staticmethod
    def to_csv(candidates: List[Candidate], path: str) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Rank", "ID", "Name", "Role", "Skills", "Experience",
                 "Test", "Interview", "Final Score", "Zone"]
            )
            for c in candidates:
                writer.writerow([
                    c.rank, c.candidate_id, c.name, c.role_applied,
                    c.skills_match, c.experience_score, c.test_score,
                    c.interview_score, c.final_score, c.zone,
                ])


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

class CandidateShortlistingPipeline:
    """Wires the three modules together into a single call."""

    def __init__(self, weights=None, shortlist_threshold=75.0,
                 reject_threshold=50.0):
        self.ranking_engine = AutoRankingEngine(weights)
        self.shortlisting_module = ShortlistingModule(
            shortlist_threshold, reject_threshold
        )
        self.output_generator = RankedOutputGenerator()

    def run(self, candidates: List[Candidate]) -> List[Candidate]:
        ranked = self.ranking_engine.rank(candidates)
        zoned = self.shortlisting_module.apply(ranked)
        return zoned


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _sample_candidates() -> List[Candidate]:
    raw = [
        ("C001", "Ananya Rao",   "Backend Engineer", 88, 75, 90, 80),
        ("C002", "Rahul Verma",  "Backend Engineer", 60, 55, 58, 62),
        ("C003", "Meera Nair",   "Backend Engineer", 95, 85, 92, 91),
        ("C004", "Sam Thomas",   "Backend Engineer", 40, 30, 35, 45),
        ("C005", "Priya Iyer",   "Backend Engineer", 70, 65, 72, 68),
        ("C006", "Arjun Menon",  "Backend Engineer", 78, 80, 74, 76),
        ("C007", "Divya Kumar",  "Backend Engineer", 55, 48, 50, 52),
        ("C008", "Kevin Jose",   "Backend Engineer", 30, 25, 20, 28),
    ]
    return [Candidate(*r) for r in raw]


if __name__ == "__main__":
    candidates = _sample_candidates()

    pipeline = CandidateShortlistingPipeline(
        shortlist_threshold=75.0,
        reject_threshold=50.0,
    )
    results = pipeline.run(candidates)

    print("RANKED CANDIDATE OUTPUT")
    print("=" * 60)
    print(RankedOutputGenerator.to_table(results))

    print("\nZONE SUMMARY")
    print("-" * 30)
    for zone, count in pipeline.shortlisting_module.summary(results).items():
        print(f"{zone:<15}: {count}")

    print("\nTOP 3 CANDIDATES")
    print("-" * 30)
    for c in RankedOutputGenerator.top_n(results, 3):
        print(f"#{c.rank} {c.name} — {c.final_score}")

    out_csv = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ats_engine_data", "day_14"), "ranked_candidates_output.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    RankedOutputGenerator.to_csv(results, out_csv)
    print(f"\nSaved: {out_csv}")
