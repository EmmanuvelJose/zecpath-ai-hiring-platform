from typing import List

def generate_questions(role: str, skills: List[str], count: int = 5) -> List[str]:
    """Generate simple role/skill-based interview questions."""
    questions = [
        f"Explain a project where you used {skills[0]}." if skills else f"Describe a project relevant to the {role} role.",
        f"How would you use {skills[1]} in a {role} project?" if len(skills) > 1 else f"What are the most important skills for a {role}?",
        "Describe a difficult technical problem you solved and how you approached it.",
        "How do you test and monitor a production-ready solution?",
        "How would you improve an existing system for reliability and scalability?",
    ]
    return questions[:max(0, count)]
