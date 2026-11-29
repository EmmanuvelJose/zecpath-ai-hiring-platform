"""
question_generator.py

Interview AI: generates interview questions tailored to a candidate's
skill gaps and the job's required skills. Sample template-based version;
replace with an LLM-backed generator later.
"""

from utils.logger import get_logger

logger = get_logger(__name__)

QUESTION_TEMPLATES = {
    "skill": "Can you describe a project where you used {skill}? What challenges did you face?",
    "gap": "You don't list {skill} on your resume — do you have any exposure to it, even informally?",
    "general": "Walk me through a time you solved a difficult technical problem under a deadline.",
}


def generate_questions(matched_required: list, missing_required: list, max_questions: int = 5) -> list:
    """Generate a mixed set of interview questions from matched and missing skills."""
    logger.info("Generating interview questions (matched=%d, missing=%d)",
                len(matched_required), len(missing_required))

    questions = []

    for skill in matched_required:
        questions.append(QUESTION_TEMPLATES["skill"].format(skill=skill))

    for skill in missing_required:
        questions.append(QUESTION_TEMPLATES["gap"].format(skill=skill))

    questions.append(QUESTION_TEMPLATES["general"])

    final_questions = questions[:max_questions]
    logger.debug("Generated %d questions", len(final_questions))
    return final_questions


if __name__ == "__main__":
    qs = generate_questions(matched_required=["python", "sql"], missing_required=["docker"])
    for i, q in enumerate(qs, 1):
        print(f"{i}. {q}")
