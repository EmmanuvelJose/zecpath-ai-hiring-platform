"""
skill_dictionary.py
=====================
Day 9 Deliverable component: Master Skill Dictionary
(technical, business, and creative skills)

Structure
---------
CANONICAL_SKILLS: canonical_name -> {
    "category": "Technical" | "Business" | "Creative",
    "synonyms": [alternate phrasings / abbreviations / common misspellings]
}

SKILL_STACKS: stack_name -> [list of canonical skill names it expands to]
    e.g. "MERN" -> MongoDB, Express.js, React, Node.js

Synonyms are written in lower case; matching is case-insensitive.
python skill_dictionary.py      checks the dictionary for consistency
"""

CATEGORIES = ("Technical", "Business", "Creative")

CANONICAL_SKILLS = {
    # ---------------- Technical ----------------
    "Python": {"category": "Technical", "synonyms": ["python3", "py", "pyhton", "python programming"]},
    "Java": {"category": "Technical", "synonyms": ["javaa", "core java", "j2ee"]},
    "JavaScript": {"category": "Technical", "synonyms": ["js", "javscript", "java script", "ecmascript"]},
    "TypeScript": {"category": "Technical", "synonyms": ["ts", "typscript"]},
    "SQL": {"category": "Technical", "synonyms": ["structured query language", "sql queries", "mysql", "postgresql", "t-sql"]},
    "MongoDB": {"category": "Technical", "synonyms": ["mongo", "mongodb database", "mongo db"]},
    "Express.js": {"category": "Technical", "synonyms": ["express", "expressjs", "express js"]},
    "React": {"category": "Technical", "synonyms": ["react.js", "reactjs", "react js"]},
    "Node.js": {"category": "Technical", "synonyms": ["node", "nodejs", "node js"]},
    "Angular": {"category": "Technical", "synonyms": ["angularjs", "angular.js", "angular js"]},
    "Machine Learning": {"category": "Technical", "synonyms": ["ml", "machine-learning", "machinelearning"]},
    "Deep Learning": {"category": "Technical", "synonyms": ["dl", "deep-learning", "neural networks"]},
    "Natural Language Processing": {"category": "Technical", "synonyms": ["nlp", "text mining", "natural language proccessing"]},
    "Docker": {"category": "Technical", "synonyms": ["dockerize", "containerization", "dcoker"]},
    "Kubernetes": {"category": "Technical", "synonyms": ["k8s", "kuberentes", "kubernetis"]},
    "AWS": {"category": "Technical", "synonyms": ["amazon web services", "aws cloud"]},
    "Git": {"category": "Technical", "synonyms": ["github", "gitlab", "version control", "gith"]},
    "REST API": {"category": "Technical", "synonyms": ["restful api", "rest apis", "restapi"]},
    "C++": {"category": "Technical", "synonyms": ["cpp", "c plus plus"]},
    "Data Structures": {"category": "Technical", "synonyms": ["dsa", "data structures and algorithms"]},
    "TensorFlow": {"category": "Technical", "synonyms": ["tensor flow", "tensorflow2"]},
    "PyTorch": {"category": "Technical", "synonyms": ["torch", "py-torch"]},

    # ---------------- Business ----------------
    # "pm" and "ba" are not synonyms: in a resume they are mostly a time ("5 PM") and a degree ("BA in English")
    "Project Management": {"category": "Business", "synonyms": ["project mgmt", "project managment"]},
    "Agile Methodology": {"category": "Business", "synonyms": ["agile", "scrum", "agile/scrum", "agail"]},
    "Business Analysis": {"category": "Business", "synonyms": ["business analyst", "business anlysis"]},
    "Financial Modeling": {"category": "Business", "synonyms": ["financial modelling", "fin modeling"]},
    "Stakeholder Management": {"category": "Business", "synonyms": ["stakeholder mgmt", "client management"]},
    "Market Research": {"category": "Business", "synonyms": ["marketing research", "market reserach"]},
    "Negotiation": {"category": "Business", "synonyms": ["negotiating", "negotiaton"]},
    "Leadership": {"category": "Business", "synonyms": ["team leadership", "leading teams", "ledership"]},
    "Communication": {"category": "Business", "synonyms": ["verbal communication", "communcation", "communication skills"]},
    "Strategic Planning": {"category": "Business", "synonyms": ["strategy planning", "strategic plannig"]},

    # ---------------- Creative ----------------
    "Graphic Design": {"category": "Creative", "synonyms": ["graphics design", "graphic desgin"]},
    "UI/UX Design": {"category": "Creative", "synonyms": ["ux design", "ui design", "user experience design", "ui/ux"]},
    "Adobe Photoshop": {"category": "Creative", "synonyms": ["photoshop", "adobe ps", "photshop"]},
    "Adobe Illustrator": {"category": "Creative", "synonyms": ["illustrator", "ai (adobe)"]},
    "Video Editing": {"category": "Creative", "synonyms": ["video editting", "premiere pro editing"]},
    "Content Writing": {"category": "Creative", "synonyms": ["copywriting", "content creation", "content wrting"]},
    "Brand Strategy": {"category": "Creative", "synonyms": ["branding", "brand stratgy"]},
    "Figma": {"category": "Creative", "synonyms": ["figma design", "fimga"]},
}

# Skill stacks: shorthand terms that expand into multiple canonical skills.
SKILL_STACKS = {
    "MERN": ["MongoDB", "Express.js", "React", "Node.js"],
    "MEAN": ["MongoDB", "Express.js", "Angular", "Node.js"],
    "LAMP": ["SQL"],  # Linux / Apache / MySQL / PHP (or Perl or Python): only MySQL (SQL) is certain
    "Full Stack JavaScript": ["JavaScript", "Node.js", "React", "MongoDB"],
}

def build_lookup_index():
    """Builds a flat {lowercased alias: canonical_name} index for fast exact/synonym matching."""
    index = {}
    for canon, meta in CANONICAL_SKILLS.items():
        index[canon.lower()] = canon
        for syn in meta["synonyms"]:
            index[syn.lower()] = canon
    return index


# Aliases written with a "/" ("ui/ux", "agile/scrum"). The engine splits resume lists on "/", so it keeps
# these together. Taken from the dictionary as written, when this module is imported.
SLASH_ALIASES = tuple(sorted((a for a in build_lookup_index() if "/" in a), key=lambda a: (-len(a), a)))


def validate_dictionary():
    """Consistency problems in CANONICAL_SKILLS / SKILL_STACKS; an empty list means the dictionary is sound."""
    problems, owner = [], {}
    for canon, meta in CANONICAL_SKILLS.items():
        if meta.get("category") not in CATEGORIES:
            problems.append(f"{canon}: category {meta.get('category')!r} is not one of {', '.join(CATEGORIES)}")
        for alias in [canon.lower()] + list(meta.get("synonyms", [])):
            if not alias or alias != alias.strip().lower():
                problems.append(f"{canon}: synonym {alias!r} must be lower case, without outer spaces")
            elif any(ch in alias for ch in ",;|\n\u2022"):
                problems.append(f"{canon}: {alias!r} contains a list separator, so it can never be matched")
            if owner.setdefault(alias.lower(), canon) != canon:
                problems.append(f"{alias!r} is listed for both {owner[alias.lower()]} and {canon}")
    for stack, members in SKILL_STACKS.items():
        if stack.lower() in owner:
            problems.append(f"stack {stack!r} has the same name as an alias of {owner[stack.lower()]}")
        for m in members:
            if m not in CANONICAL_SKILLS:
                problems.append(f"stack {stack!r}: {m!r} is not a canonical skill")
    return problems


if __name__ == "__main__":
    counts = ", ".join(f"{sum(m['category'] == c for m in CANONICAL_SKILLS.values())} {c}" for c in CATEGORIES)
    print(f"{len(CANONICAL_SKILLS)} canonical skills ({counts}), {len(build_lookup_index())} aliases, "
          f"{len(SKILL_STACKS)} skill stacks")
    found = validate_dictionary()
    for p in found:
        print("PROBLEM:", p)
    print("dictionary OK" if not found else f"{len(found)} problem(s) found")
    raise SystemExit(1 if found else 0)
