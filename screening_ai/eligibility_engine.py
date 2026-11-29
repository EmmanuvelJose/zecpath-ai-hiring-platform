"""
Day 21 - Eligibility Decision Engine
=====================================

Automatically decides which candidates qualify for AI screening calls,
based on ATS (Applicant Tracking System) results and recruiter-defined
job rules.

This single file implements all three deliverables:
    1. Eligibility Decision Engine   -> class EligibilityEngine
    2. Rule Configuration Format     -> class JobRuleConfig (+ JSON schema)
    3. Candidate Eligibility Result  -> class EligibilityResult / RuleCheck

Run this file directly to see a worked example:
    python eligibility_engine.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional, Dict, Any


# ---------------------------------------------------------------------------
# 1. RULE CONFIGURATION FORMAT
# ---------------------------------------------------------------------------
# Recruiters define one JobRuleConfig per job role. This is the "contract"
# between recruiters and the engine: recruiters only ever edit this object
# (typically stored as JSON/YAML); no code changes are needed to change
# cutoffs, required skills, experience bands, or location rules.

@dataclass
class ExperienceRange:
    min_years: float = 0.0
    max_years: Optional[float] = None  # None = no upper bound


@dataclass
class LocationRules:
    allowed_locations: List[str] = field(default_factory=list)  # empty = any
    remote_ok: bool = True


@dataclass
class JobRuleConfig:
    job_id: str
    job_title: str

    # --- score-based parameters ---
    min_ats_score: float = 60.0          # candidates must reach this to pass
    review_band_width: float = 10.0      # score within this margin -> Review

    # --- rule-based (hard) parameters ---
    mandatory_skills: List[str] = field(default_factory=list)
    skills_required: str = "all"         # "all" or "any"
    experience_range: ExperienceRange = field(default_factory=ExperienceRange)
    location_rules: LocationRules = field(default_factory=LocationRules)

    # --- weighting between hard rules and ATS score (0-1) ---
    score_weight: float = 0.6
    rules_weight: float = 0.4

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "JobRuleConfig":
        data = dict(data)
        if "experience_range" in data and isinstance(data["experience_range"], dict):
            data["experience_range"] = ExperienceRange(**data["experience_range"])
        if "location_rules" in data and isinstance(data["location_rules"], dict):
            data["location_rules"] = LocationRules(**data["location_rules"])
        return JobRuleConfig(**data)


# Example rule-configuration JSON (recruiter-facing format) ----------------
EXAMPLE_RULE_CONFIG_JSON = """
{
  "job_id": "JR-2026-014",
  "job_title": "Senior Backend Engineer",
  "min_ats_score": 65,
  "review_band_width": 10,
  "mandatory_skills": ["Python", "SQL", "AWS"],
  "skills_required": "all",
  "experience_range": {"min_years": 3, "max_years": 8},
  "location_rules": {"allowed_locations": ["Bengaluru", "Remote-India"], "remote_ok": true},
  "score_weight": 0.6,
  "rules_weight": 0.4
}
"""


# ---------------------------------------------------------------------------
# 2. CANDIDATE INPUT (what the ATS gives us)
# ---------------------------------------------------------------------------

@dataclass
class CandidateATSData:
    candidate_id: str
    name: str
    ats_score: float                     # 0-100, from the ATS
    skills: List[str] = field(default_factory=list)
    experience_years: float = 0.0
    location: str = ""
    remote_preferred: bool = False


# ---------------------------------------------------------------------------
# 3. CANDIDATE ELIGIBILITY RESULT STRUCTURE
# ---------------------------------------------------------------------------

class EligibilityTag(str, Enum):
    ELIGIBLE = "Eligible"
    REVIEW = "Review"
    REJECTED = "Rejected"


@dataclass
class RuleCheck:
    """Result of a single rule evaluation, kept for auditability."""
    rule_name: str
    passed: bool
    rule_value: Any
    candidate_value: Any
    reason: str


@dataclass
class EligibilityResult:
    candidate_id: str
    job_id: str
    tag: EligibilityTag
    final_score: float
    ats_score: float
    rule_breakdown: List[RuleCheck]
    reasons: List[str]
    decided_at: str
    decided_by: str = "engine"
    next_action: str = ""  # auto_invite | send_to_recruiter | notify_reject

    def to_json(self) -> str:
        d = asdict(self)
        d["tag"] = self.tag.value
        return json.dumps(d, indent=2, default=str)


# ---------------------------------------------------------------------------
# 4. ELIGIBILITY DECISION ENGINE
# ---------------------------------------------------------------------------

class EligibilityEngine:
    """
    Combines rule-based (hard) filters with score-based (soft) logic to
    tag each candidate as Eligible / Review / Rejected for a given job.

    Decision flow:
        1. Normalize candidate data.
        2. Run hard-rule checks (mandatory skills, experience, location).
           -> Any hard-rule failure sends the candidate straight to
              Rejected (configurable to Review instead, see `hard_fail_tag`).
        3. If hard rules pass, compute a weighted final score combining
           the ATS score and a "rules strength" score.
        4. Compare the final score against the job's cutoff and review
           band to assign the final tag.
    """

    def __init__(self, hard_fail_tag: EligibilityTag = EligibilityTag.REJECTED):
        self.hard_fail_tag = hard_fail_tag

    # -- individual rule checks -------------------------------------------
    def _check_mandatory_skills(self, cfg: JobRuleConfig, cand: CandidateATSData) -> RuleCheck:
        cand_skills = {s.lower() for s in cand.skills}
        required = {s.lower() for s in cfg.mandatory_skills}
        if not required:
            return RuleCheck("mandatory_skills", True, cfg.mandatory_skills, cand.skills,
                              "No mandatory skills configured.")

        if cfg.skills_required == "any":
            passed = bool(cand_skills & required)
        else:  # "all"
            passed = required.issubset(cand_skills)

        missing = sorted(required - cand_skills)
        reason = "All required skills present." if passed else f"Missing skills: {missing}"
        return RuleCheck("mandatory_skills", passed, cfg.mandatory_skills, cand.skills, reason)

    def _check_experience(self, cfg: JobRuleConfig, cand: CandidateATSData) -> RuleCheck:
        rng = cfg.experience_range
        ok_min = cand.experience_years >= rng.min_years
        ok_max = rng.max_years is None or cand.experience_years <= rng.max_years
        passed = ok_min and ok_max
        band = f"{rng.min_years}-{rng.max_years if rng.max_years is not None else '∞'} yrs"
        reason = f"{cand.experience_years} yrs within {band}" if passed \
            else f"{cand.experience_years} yrs outside required {band}"
        return RuleCheck("experience_range", passed, band, cand.experience_years, reason)

    def _check_location(self, cfg: JobRuleConfig, cand: CandidateATSData) -> RuleCheck:
        loc = cfg.location_rules
        if cand.remote_preferred and loc.remote_ok:
            return RuleCheck("location", True, "remote_ok=True", "remote", "Remote candidate accepted.")
        if not loc.allowed_locations:
            return RuleCheck("location", True, "any", cand.location, "No location restriction.")
        passed = cand.location in loc.allowed_locations
        reason = "Location allowed." if passed else f"'{cand.location}' not in {loc.allowed_locations}"
        return RuleCheck("location", passed, loc.allowed_locations, cand.location, reason)

    # -- scoring -------------------------------------------------------
    def _rule_strength_score(self, checks: List[RuleCheck]) -> float:
        """Turns rule pass/fail results into a 0-100 'rules strength' score."""
        if not checks:
            return 100.0
        passed = sum(1 for c in checks if c.passed)
        return 100.0 * passed / len(checks)

    def _final_score(self, cfg: JobRuleConfig, ats_score: float, rule_score: float) -> float:
        return round(cfg.score_weight * ats_score + cfg.rules_weight * rule_score, 2)

    # -- public API -------------------------------------------------------
    def evaluate(self, cfg: JobRuleConfig, cand: CandidateATSData) -> EligibilityResult:
        checks = [
            self._check_mandatory_skills(cfg, cand),
            self._check_experience(cfg, cand),
            self._check_location(cfg, cand),
        ]
        reasons = [c.reason for c in checks]
        hard_failed = [c for c in checks if not c.passed]

        rule_score = self._rule_strength_score(checks)
        final_score = self._final_score(cfg, cand.ats_score, rule_score)

        if hard_failed:
            tag = self.hard_fail_tag
            reasons.insert(0, f"{len(hard_failed)} mandatory rule(s) failed.")
            next_action = "notify_reject" if tag == EligibilityTag.REJECTED else "send_to_recruiter"
        elif final_score >= cfg.min_ats_score:
            tag = EligibilityTag.ELIGIBLE
            next_action = "auto_invite"
        elif final_score >= (cfg.min_ats_score - cfg.review_band_width):
            tag = EligibilityTag.REVIEW
            next_action = "send_to_recruiter"
        else:
            tag = EligibilityTag.REJECTED
            next_action = "notify_reject"

        return EligibilityResult(
            candidate_id=cand.candidate_id,
            job_id=cfg.job_id,
            tag=tag,
            final_score=final_score,
            ats_score=cand.ats_score,
            rule_breakdown=checks,
            reasons=reasons,
            decided_at=datetime.now(timezone.utc).isoformat(),
            next_action=next_action,
        )

    def evaluate_batch(self, cfg: JobRuleConfig,
                        candidates: List[CandidateATSData]) -> List[EligibilityResult]:
        return [self.evaluate(cfg, c) for c in candidates]


# ---------------------------------------------------------------------------
# 5. DEMO / SELF-TEST
# ---------------------------------------------------------------------------

def _demo() -> None:
    cfg = JobRuleConfig.from_dict(json.loads(EXAMPLE_RULE_CONFIG_JSON))

    candidates = [
        CandidateATSData(
            candidate_id="C-1001", name="Anjali Menon", ats_score=82,
            skills=["Python", "SQL", "AWS", "Docker"],
            experience_years=5, location="Bengaluru",
        ),
        CandidateATSData(
            candidate_id="C-1002", name="Rahul Verma", ats_score=58,
            skills=["Python", "SQL"],  # missing AWS
            experience_years=4, location="Remote-India",
        ),
        CandidateATSData(
            candidate_id="C-1003", name="Sara Thomas", ats_score=70,
            skills=["Python", "SQL", "AWS"],
            experience_years=2, location="Hyderabad",  # too junior + wrong loc
        ),
    ]

    engine = EligibilityEngine()
    results = engine.evaluate_batch(cfg, candidates)

    print("=== Rule Configuration ===")
    print(cfg.to_json())
    print("\n=== Eligibility Results ===")
    for r in results:
        print(f"\n{r.candidate_id} -> {r.tag.value}  (final_score={r.final_score})")
        for reason in r.reasons:
            print(f"   - {reason}")


if __name__ == "__main__":
    _demo()
