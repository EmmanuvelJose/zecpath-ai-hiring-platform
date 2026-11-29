#!/usr/bin/env python3
"""
Day 33 - HR Interview Engine Design
====================================
Zecpath AI Recruitment Platform

Objective: design the foundational architecture of the AI HR Interview
system - the question bank, the role-based question generator, the
interview state structure, and the conversation-phase state machine -
then prove the design works by simulating two full interviews with it.

Deliverables produced by this file (+ the companion Word report):
    1. HR Interview AI structure diagram -> figures/00_structure_diagram.png
    2. Question bank architecture        -> hr_interview_question_bank.json
                                             (+ figures/01_question_bank_architecture.png)
    3. Interview flow design document    -> Emmanuvel Jose Day 33.docx
                                             (this module IS the reference implementation
                                             the design document explains)

Design summary
---------------------------------------------------------------------------
HR interview categories (6, per the Day 33 brief):
    self_introduction, career_journey, strengths_weaknesses,
    teamwork_culture_fit, career_goals, availability_commitment

Conversation phases (4, per the brief) - each phase draws a fixed set of
(category, stage) slots from the question bank:
    INTRODUCTION           -> self_introduction (stage=introduction)
    CORE_HR                -> career_journey, strengths_weaknesses,
                               teamwork_culture_fit, career_goals (stage=core)
    ROLE_BASED_EVALUATION  -> the SAME four categories again, but this time
                               at stage=role_based, where the role-based
                               question generator's (experience x role_type)
                               variants actually diverge from the core text
    CLOSING                -> availability_commitment (stage=closing) x2

Role-based question generator: every QuestionTemplate carries an optional
variants map keyed by (experience_level, role_type) in
{fresher, experienced} x {technical, non_technical}. Rendering a template
looks up the exact-match variant and falls back to the role-agnostic
base_text when no variant is defined for that combination - this is what
makes "core" questions identical for everyone while "role_based" questions
diverge by Fresher/Experienced and Technical/Non-technical.

Interview state structure (per the brief - Question ID, response capture,
follow-up eligibility): see QuestionInstance below.

Only the standard library is required for the design itself. matplotlib is
optional and only used to render the documentation figures.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

__version__ = "1.0.0-design"

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

CONFIG = {
    "follow_up": {
        "min_words_adequate": 12,   # below this word count -> eligible for follow-up
        "vague_phrases": [
            "not sure", "i guess", "maybe", "hard to say", "don't know",
            "i don't really know", "something like that", "kind of", "sort of",
        ],
    },
}


# =============================================================================
# 2. TAXONOMY - categories, phases, role dimensions
# =============================================================================

class Category(str, Enum):
    SELF_INTRODUCTION = "self_introduction"
    CAREER_JOURNEY = "career_journey"
    STRENGTHS_WEAKNESSES = "strengths_weaknesses"
    TEAMWORK_CULTURE_FIT = "teamwork_culture_fit"
    CAREER_GOALS = "career_goals"
    AVAILABILITY_COMMITMENT = "availability_commitment"


class Phase(str, Enum):
    INTRODUCTION = "introduction"
    CORE_HR = "core_hr"
    ROLE_BASED_EVALUATION = "role_based_evaluation"
    CLOSING = "closing"


class ExperienceLevel(str, Enum):
    FRESHER = "fresher"
    EXPERIENCED = "experienced"


class RoleType(str, Enum):
    TECHNICAL = "technical"
    NON_TECHNICAL = "non_technical"


# =============================================================================
# 3. INTERVIEW STATE STRUCTURE  (per the Day 33 brief)
# =============================================================================

@dataclass
class RoleProfile:
    candidate_id: str
    name: str
    experience_level: ExperienceLevel
    role_type: RoleType


@dataclass
class QuestionTemplate:
    """One entry in the question bank. `variants` implements the role-based
    question generator: keys are (experience_level, role_type) tuples; a
    missing key falls back to `base_text`, so a category can be role-neutral
    (no variants) or fully role-differentiated (all four variants defined)."""
    template_id: str
    category: Category
    stage: str                      # "introduction" | "core" | "role_based" | "closing"
    base_text: str
    variants: Dict[Tuple[str, str], str] = field(default_factory=dict)
    follow_up_template: Optional[str] = None


@dataclass
class QuestionInstance:
    """The interview-state record for one asked question - this is the
    'Question ID / response capture / follow-up eligibility' structure the
    Day 33 brief asks for."""
    question_id: str                # unique within the interview, e.g. "Q07"
    template_id: str
    category: str
    phase: str
    seq: int
    text: str
    is_follow_up: bool = False
    follow_up_of: Optional[str] = None
    response_text: Optional[str] = None
    response_word_count: Optional[int] = None
    follow_up_eligible: bool = False
    follow_up_reason: Optional[str] = None


@dataclass
class InterviewState:
    candidate_id: str
    role_profile: RoleProfile
    questions: List[QuestionInstance] = field(default_factory=list)
    completed: bool = False


# =============================================================================
# 4. QUESTION BANK  ("Question bank architecture" deliverable)
# =============================================================================
# 11 templates across the 6 categories. "core" stage templates are
# role-agnostic (no variants -> everyone gets base_text). "role_based" stage
# templates carry all four (experience x role_type) variants. "introduction"
# and "closing" carry lighter, experience-only variants where it is natural.

def _variant_key(exp: ExperienceLevel, role: RoleType) -> Tuple[str, str]:
    return (exp.value, role.value)


def build_question_bank() -> List[QuestionTemplate]:
    F, E = ExperienceLevel.FRESHER, ExperienceLevel.EXPERIENCED
    T, N = RoleType.TECHNICAL, RoleType.NON_TECHNICAL

    templates: List[QuestionTemplate] = [

        # ---------------- INTRODUCTION -----------------------------------
        QuestionTemplate(
            template_id="INTRO-01", category=Category.SELF_INTRODUCTION, stage="introduction",
            base_text="Tell me a little about yourself and your professional background.",
            variants={
                _variant_key(F, T): "Walk me through your academic background and the technical skills you've built so far.",
                _variant_key(F, N): "Walk me through your academic background and what drew you to this field.",
                _variant_key(E, T): "Walk me through your career so far, focusing on your current technical role.",
                _variant_key(E, N): "Walk me through your career so far and what you're currently responsible for.",
            },
            follow_up_template="Thanks - could you highlight the one achievement from that you're most proud of?",
        ),

        # ---------------- CAREER JOURNEY ----------------------------------
        QuestionTemplate(
            template_id="CJ-CORE-01", category=Category.CAREER_JOURNEY, stage="core",
            base_text="Tell me about your career journey so far and what led you to apply for this role.",
            follow_up_template="What was the single biggest turning point in that journey?",
        ),
        QuestionTemplate(
            template_id="CJ-ROLE-01", category=Category.CAREER_JOURNEY, stage="role_based",
            base_text="Tell me more about the most significant project on your journey so far.",
            variants={
                _variant_key(F, T): "Which academic or personal project are you most proud of, and what technology did it use?",
                _variant_key(F, N): "Which internship, college activity, or project best reflects the career path you want?",
                _variant_key(E, T): "Walk me through the most technically challenging project you've owned end-to-end.",
                _variant_key(E, N): "Walk me through a business outcome you personally drove in your last role.",
            },
            follow_up_template="What was your specific, individual contribution to that - not the team's?",
        ),

        # ---------------- STRENGTHS & WEAKNESSES ---------------------------
        QuestionTemplate(
            template_id="SW-CORE-01", category=Category.STRENGTHS_WEAKNESSES, stage="core",
            base_text="What would you say is your greatest strength, and where do you feel you still need to grow?",
            follow_up_template="Can you give one specific, real example that shows that strength in action?",
        ),
        QuestionTemplate(
            template_id="SW-ROLE-01", category=Category.STRENGTHS_WEAKNESSES, stage="role_based",
            base_text="Which of your professional skills gives you the biggest edge, and which one are you actively improving?",
            variants={
                _variant_key(F, T): "Which technical skill did you learn fastest during your studies, and which one still needs work?",
                _variant_key(F, N): "Which soft skill do you rely on most as a fresher, and which one are you building?",
                _variant_key(E, T): "Which technical skill are you strongest in today, and which one are you actively upskilling in?",
                _variant_key(E, N): "Which business or people skill gives you the biggest edge, and which one are you refining?",
            },
            follow_up_template="How are you actively working on the improvement area you just mentioned?",
        ),

        # ---------------- TEAMWORK & CULTURE FIT ----------------------------
        QuestionTemplate(
            template_id="TC-CORE-01", category=Category.TEAMWORK_CULTURE_FIT, stage="core",
            base_text="Tell me about a time you worked closely with a team - what was your role in it?",
            follow_up_template="Was there any conflict in that team, and how was it resolved?",
        ),
        QuestionTemplate(
            template_id="TC-ROLE-01", category=Category.TEAMWORK_CULTURE_FIT, stage="role_based",
            base_text="How do you typically handle a disagreement with a colleague over how something should be done?",
            variants={
                _variant_key(F, T): "In a group project, how did you handle a teammate disagreeing with your technical approach?",
                _variant_key(F, N): "In a group project or internship, how did you handle a disagreement about how to split the work?",
                _variant_key(E, T): "How do you handle disagreements with a teammate over a technical/architecture decision?",
                _variant_key(E, N): "How do you handle disagreements with a colleague or stakeholder over how a task should be run?",
            },
            follow_up_template="Looking back, would you handle it differently today?",
        ),

        # ---------------- CAREER GOALS ---------------------------------------
        QuestionTemplate(
            template_id="CG-CORE-01", category=Category.CAREER_GOALS, stage="core",
            base_text="Where do you see yourself professionally over the next few years?",
            follow_up_template="What is the first concrete step you're taking toward that right now?",
        ),
        QuestionTemplate(
            template_id="CG-ROLE-01", category=Category.CAREER_GOALS, stage="role_based",
            base_text="What are you hoping to build or achieve in your next role specifically?",
            variants={
                _variant_key(F, T): "What technical skills or certifications are you planning to build in your first year?",
                _variant_key(F, N): "What kind of business skills are you hoping to build early in your career?",
                _variant_key(E, T): "What kind of technical scope or ownership are you looking for in your next role?",
                _variant_key(E, N): "What kind of business impact are you looking to make in your next role?",
            },
            follow_up_template="Why is that particular goal the right next step for you, specifically?",
        ),

        # ---------------- AVAILABILITY & COMMITMENT ----------------------------
        QuestionTemplate(
            template_id="AC-CLOSE-01", category=Category.AVAILABILITY_COMMITMENT, stage="closing",
            base_text="What is your current notice period, and how soon could you join if selected?",
            variants={
                _variant_key(F, T): "As a fresher, how soon would you be able to join if selected?",
                _variant_key(F, N): "As a fresher, how soon would you be able to join if selected?",
            },
            follow_up_template="Is that joining date firm, or could it move earlier or later?",
        ),
        QuestionTemplate(
            template_id="AC-CLOSE-02", category=Category.AVAILABILITY_COMMITMENT, stage="closing",
            base_text="Do you have any commitments - current employer, education, or otherwise - that could affect your joining timeline?",
            follow_up_template="Have you already discussed this timeline with them?",
        ),
    ]
    return templates


class QuestionBank:
    def __init__(self, templates: List[QuestionTemplate]):
        self.templates = templates
        self._by_category_stage: Dict[Tuple[Category, str], List[QuestionTemplate]] = {}
        for t in templates:
            self._by_category_stage.setdefault((t.category, t.stage), []).append(t)

    def get(self, category: Category, stage: str) -> List[QuestionTemplate]:
        return self._by_category_stage.get((category, stage), [])

    def architecture_summary(self) -> Dict:
        """Machine-readable description of the question bank's shape -
        this dict IS the 'question bank architecture' deliverable."""
        by_cat: Dict[str, Dict] = {}
        for cat in Category:
            cat_templates = [t for t in self.templates if t.category == cat]
            by_cat[cat.value] = {
                "template_count": len(cat_templates),
                "stages": sorted({t.stage for t in cat_templates}),
                "role_differentiated_templates": [t.template_id for t in cat_templates if t.variants],
                "role_neutral_templates": [t.template_id for t in cat_templates if not t.variants],
            }
        return {
            "categories": [c.value for c in Category],
            "role_dimensions": {
                "experience_level": [e.value for e in ExperienceLevel],
                "role_type": [r.value for r in RoleType],
            },
            "template_count_total": len(self.templates),
            "by_category": by_cat,
            "templates": [
                {
                    "template_id": t.template_id,
                    "category": t.category.value,
                    "stage": t.stage,
                    "base_text": t.base_text,
                    "variants": {f"{k[0]}+{k[1]}": v for k, v in t.variants.items()},
                    "has_follow_up": t.follow_up_template is not None,
                    "follow_up_template": t.follow_up_template,
                }
                for t in self.templates
            ],
        }


# =============================================================================
# 5. ROLE-BASED QUESTION GENERATOR
# =============================================================================

class RoleBasedQuestionGenerator:
    """Renders a QuestionTemplate for a specific candidate. This is the
    'different questions for Fresher vs Experienced, Technical vs
    Non-technical roles' requirement from the brief, implemented as a single
    exact-match variant lookup with a role-neutral fallback."""

    def __init__(self, bank: QuestionBank):
        self.bank = bank

    def render(self, template: QuestionTemplate, role: RoleProfile) -> str:
        key = _variant_key(role.experience_level, role.role_type)
        return template.variants.get(key, template.base_text)

    def pick(self, category: Category, stage: str, exclude_ids: set) -> Optional[QuestionTemplate]:
        for t in self.bank.get(category, stage):
            if t.template_id not in exclude_ids:
                return t
        return None


# =============================================================================
# 6. FOLLOW-UP ELIGIBILITY ENGINE
# =============================================================================

class FollowUpEngine:
    """Decides whether a captured response is eligible for a follow-up
    question - short or hedging answers get probed once; substantive
    answers move the interview on. Deliberately simple/deterministic so the
    design is easy to audit and tune (see CONFIG['follow_up'])."""

    def __init__(self, cfg: Dict = CONFIG["follow_up"]):
        self.min_words = cfg["min_words_adequate"]
        self.vague_patterns = [re.compile(re.escape(p), re.I) for p in cfg["vague_phrases"]]

    def evaluate(self, response_text: str) -> Tuple[bool, Optional[str], int]:
        words = response_text.strip().split()
        word_count = len(words)
        if word_count < self.min_words:
            return True, f"response too short ({word_count} words < {self.min_words})", word_count
        for pat in self.vague_patterns:
            if pat.search(response_text):
                return True, f"hedging/vague language detected ('{pat.pattern}')", word_count
        return False, None, word_count


# =============================================================================
# 7. CONVERSATION PHASES  ("Interview flow design document" backbone)
# =============================================================================

PHASE_PLAN: List[Tuple[Phase, List[Tuple[Category, str]]]] = [
    (Phase.INTRODUCTION, [
        (Category.SELF_INTRODUCTION, "introduction"),
    ]),
    (Phase.CORE_HR, [
        (Category.CAREER_JOURNEY, "core"),
        (Category.STRENGTHS_WEAKNESSES, "core"),
        (Category.TEAMWORK_CULTURE_FIT, "core"),
        (Category.CAREER_GOALS, "core"),
    ]),
    (Phase.ROLE_BASED_EVALUATION, [
        (Category.CAREER_JOURNEY, "role_based"),
        (Category.STRENGTHS_WEAKNESSES, "role_based"),
        (Category.TEAMWORK_CULTURE_FIT, "role_based"),
        (Category.CAREER_GOALS, "role_based"),
    ]),
    (Phase.CLOSING, [
        (Category.AVAILABILITY_COMMITMENT, "closing"),
        (Category.AVAILABILITY_COMMITMENT, "closing"),
    ]),
]


class InterviewFlowController:
    """Drives an InterviewState through PHASE_PLAN in order. For each
    (category, stage) slot: render + ask the question, capture the
    response, evaluate follow-up eligibility, and - if eligible - ask
    exactly one follow-up before moving to the next slot. Phase transitions
    happen automatically once a phase's slot list is exhausted."""

    def __init__(self, bank: QuestionBank, generator: RoleBasedQuestionGenerator,
                 follow_up_engine: FollowUpEngine, phase_plan=PHASE_PLAN):
        self.bank = bank
        self.generator = generator
        self.follow_up_engine = follow_up_engine
        self.phase_plan = phase_plan

    def run(self, role_profile: RoleProfile,
             responder: Callable[[QuestionInstance], str]) -> InterviewState:
        state = InterviewState(candidate_id=role_profile.candidate_id, role_profile=role_profile)
        used_ids: set = set()
        seq = 0

        for phase, slots in self.phase_plan:
            for category, stage in slots:
                template = self.generator.pick(category, stage, used_ids)
                if template is None:
                    continue
                used_ids.add(template.template_id)
                seq += 1
                qi = self._ask(state, template, phase, seq, role_profile, responder,
                                is_follow_up=False, follow_up_of=None)

                if qi.follow_up_eligible and template.follow_up_template:
                    seq += 1
                    follow_up_qi = QuestionInstance(
                        question_id=f"Q{seq:02d}", template_id=template.template_id + "-FU",
                        category=category.value, phase=phase.value, seq=seq,
                        text=template.follow_up_template, is_follow_up=True,
                        follow_up_of=qi.question_id,
                    )
                    self._capture(follow_up_qi, responder(follow_up_qi))
                    state.questions.append(follow_up_qi)

        state.completed = True
        return state

    def _ask(self, state, template, phase, seq, role_profile, responder,
              is_follow_up, follow_up_of) -> QuestionInstance:
        text = self.generator.render(template, role_profile)
        qi = QuestionInstance(
            question_id=f"Q{seq:02d}", template_id=template.template_id,
            category=template.category.value, phase=phase.value, seq=seq, text=text,
            is_follow_up=is_follow_up, follow_up_of=follow_up_of,
        )
        self._capture(qi, responder(qi))
        state.questions.append(qi)
        return qi

    def _capture(self, qi: QuestionInstance, response_text: str) -> None:
        eligible, reason, word_count = self.follow_up_engine.evaluate(response_text)
        qi.response_text = response_text
        qi.response_word_count = word_count
        qi.follow_up_eligible = eligible
        qi.follow_up_reason = reason


# =============================================================================
# 8. DEMO DATA - synthetic candidates + synthetic responses
# =============================================================================

def build_demo_profiles() -> List[RoleProfile]:
    return [
        RoleProfile("CAND-01", "Ishaan Kapoor", ExperienceLevel.FRESHER, RoleType.TECHNICAL),
        RoleProfile("CAND-02", "Neha Bhatt", ExperienceLevel.EXPERIENCED, RoleType.NON_TECHNICAL),
    ]


def make_synthetic_responder(role: RoleProfile) -> Callable[[QuestionInstance], str]:
    """Returns a function that produces a plausible synthetic answer for a
    given question. A couple of answers are deliberately short/hedging so
    the demo run actually exercises the follow-up mechanism end-to-end."""

    strong = {
        Category.SELF_INTRODUCTION.value:
            f"I'm {role.name}, and I've spent my time so far building hands-on experience relevant to this role, "
            "with a strong focus on delivering measurable outcomes and continuously picking up new skills along the way.",
        Category.CAREER_JOURNEY.value:
            "My journey has been shaped by consistently seeking out challenging, high-ownership work, learning from "
            "every project, and steadily taking on more responsibility as I proved myself in each stage.",
        Category.STRENGTHS_WEAKNESSES.value:
            "My biggest strength is that I stay calm and methodical under pressure, which has helped me deliver "
            "even when timelines were tight; I'm actively working on delegating earlier instead of doing everything myself.",
        Category.TEAMWORK_CULTURE_FIT.value:
            "I worked on a cross-functional team where priorities clashed early on, and I made a point of getting "
            "everyone's concerns on the table before proposing a plan that all sides could commit to.",
        Category.CAREER_GOALS.value:
            "Over the next few years I want to keep deepening my expertise while taking on more ownership, and I'm "
            "already investing time outside work to build toward that.",
        Category.AVAILABILITY_COMMITMENT.value:
            "My notice period is thirty days, and I don't have any commitments that would push that timeline out.",
    }
    weak = {
        Category.STRENGTHS_WEAKNESSES.value: "I guess I'm not sure, maybe just being a hard worker.",
        Category.TEAMWORK_CULTURE_FIT.value: "It was fine, kind of a normal team thing.",
    }

    def responder(qi: QuestionInstance) -> str:
        if qi.is_follow_up:
            return strong.get(qi.category, "To add more detail: it directly shaped how I approach similar situations today.")
        # Deliberately weak answers for strengths_weaknesses / teamwork_culture_fit
        # at the "core" stage only, to demonstrate the follow-up trigger.
        if qi.category in weak and qi.phase == Phase.CORE_HR.value:
            return weak[qi.category]
        return strong.get(qi.category, "This reflects my general approach and experience in that area.")

    return responder




# =============================================================================
# 10. CLI / DEMO RUNNER
# =============================================================================

def state_to_dict(state: InterviewState) -> Dict:
    return {
        "candidate_id": state.candidate_id,
        "role_profile": {
            "candidate_id": state.role_profile.candidate_id,
            "name": state.role_profile.name,
            "experience_level": state.role_profile.experience_level.value,
            "role_type": state.role_profile.role_type.value,
        },
        "completed": state.completed,
        "question_count": len(state.questions),
        "follow_up_count": sum(1 for q in state.questions if q.is_follow_up),
        "questions": [asdict(q) for q in state.questions],
    }


def run_demo(outdir: Path, no_figures: bool) -> Tuple[Dict, List[Dict]]:
    templates = build_question_bank()
    bank = QuestionBank(templates)
    generator = RoleBasedQuestionGenerator(bank)
    follow_up_engine = FollowUpEngine()
    controller = InterviewFlowController(bank, generator, follow_up_engine)

    transcripts = []
    for profile in build_demo_profiles():
        responder = make_synthetic_responder(profile)
        state = controller.run(profile, responder)
        transcripts.append(state_to_dict(state))

    architecture = bank.architecture_summary()
    architecture["phase_plan"] = [
        {"phase": phase.value, "slots": [{"category": c.value, "stage": s} for c, s in slots]}
        for phase, slots in PHASE_PLAN
    ]
    architecture["follow_up_engine_config"] = CONFIG["follow_up"]
    architecture["system_version"] = __version__

    bank_path = outdir / "hr_interview_question_bank.json"
    bank_path.write_text(json.dumps(architecture, indent=2), encoding="utf-8")

    demo_path = outdir / "hr_interview_flow_demo.json"
    demo_path.write_text(json.dumps({"system_version": __version__, "interviews": transcripts}, indent=2),
                          encoding="utf-8")

    print(f"Wrote: {bank_path}")
    print(f"Wrote: {demo_path}")

    for t in transcripts:
        rp = t["role_profile"]
        print(f"\n=== {rp['name']} ({rp['experience_level']}/{rp['role_type']}) "
              f"- {t['question_count']} questions ({t['follow_up_count']} follow-ups) ===")
        for q in t["questions"]:
            tag = "  [follow-up]" if q["is_follow_up"] else ""
            print(f"  {q['question_id']} [{q['phase']}]{tag} {q['text']}")
            print(f"       -> \"{q['response_text'][:90]}{'...' if len(q['response_text']) > 90 else ''}\"")
            if q["follow_up_eligible"]:
                print(f"       follow-up eligible: {q['follow_up_reason']}")

    return architecture, transcripts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data" / "interview_ai_data" / "day_33"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    run_demo(outdir, args.no_figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
