"""Days 6 and 8-11: each parser reproduces the results its day delivered (Day 11: follows its schema)."""

import collections
import datetime
import importlib
import json
import os
import sys

from utils import layout


def day_module(package, name):
    """Import a day module the way later days load it: its package folder on sys.path (sibling imports by name)."""
    folder = layout.abspath(package)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


def load(path):
    with open(layout.abspath(path), encoding="utf-8") as f:
        return json.load(f)


def test_day6_jd_parser_reproduces_report_samples():
    jdp = day_module("parsers", "job_description_parser")
    for sid, n in (("jd_00231", 1), ("jd_00232", 2)):
        expected = load(f"data/parser_data/day_06/sample_output_example_{n}.json")
        got = jdp.JobDescriptionParser().parse(jdp.SAMPLE_JDS[sid], source_id=sid)
        got["metadata"]["parsed_timestamp"] = expected["metadata"]["parsed_timestamp"]     # differs on every run
        assert got == expected


def test_day6_parser_interface():
    jdp = day_module("parsers", "job_description_parser")
    obj = jdp.JobDescriptionParser(jdp.DEFAULT_TAXONOMY).parse(
        "Senior Software Engineer (Python, Docker). 3-5 yrs exp required. B.Tech in Computer Science. "
        "Kubernetes is a plus.")
    assert (obj["role"]["role_name"], obj["role"]["seniority_level"]) == ("Software Engineer", "Senior")
    assert obj["skills"]["required_skills"] == ["Python", "Docker"]
    assert obj["skills"]["preferred_skills"] == ["Kubernetes"]
    assert (obj["experience"]["min_years"], obj["experience"]["max_years"]) == (3, 5)
    assert obj["education"]["degree_level"] == "Bachelor's"


def test_day8_classifier_reproduces_accuracy_report():
    clf = day_module("parsers", "resume_classifier").ResumeSectionClassifier()
    resumes = day_module("parsers", "eval_dataset").RESUMES
    expected = load("data/parser_data/day_08/accuracy_report.json")
    total = correct = 0
    per_resume, confusion = [], collections.defaultdict(collections.Counter)
    for name, lines in resumes.items():
        predicted = clf.classify_lines("\n".join(text for text, _ in lines))
        ok = n = 0
        for (_, truth), (_, section, _) in zip(lines, predicted):
            if truth == "HEADING":
                continue
            n += 1
            ok += section == truth
            confusion[truth][section] += 1
        per_resume.append([name, ok, n, round(100 * ok / n, 1)])
        total, correct = total + n, correct + ok
    assert round(100 * correct / total, 2) == expected["overall_accuracy"]
    assert total == expected["total_lines_evaluated"]
    assert per_resume == expected["per_resume_accuracy"]
    assert {k: dict(v) for k, v in confusion.items()} == expected["confusion_matrix"]


def test_day8_sample_resume_sections():
    clf = day_module("parsers", "resume_classifier").ResumeSectionClassifier()
    with open(layout.abspath("data/parser_data/day_08/sample_resume.txt"), encoding="utf-8") as f:
        blocks = clf.classify(f.read())
    assert [b.section for b in blocks] == ["Skills", "Work Experience", "Education", "Certifications", "Projects"]


def test_day9_skill_engine_reproduces_structured_output():
    engine = day_module("parsers", "skill_extraction_engine").SkillExtractionEngine()
    with open(layout.abspath("data/parser_data/day_09/sample_resume_skills.txt"), encoding="utf-8") as f:
        got = json.loads(engine.to_json(engine.extract(f.read())))
    assert got == load("data/parser_data/day_09/structured_skill_output.json")


def test_day10_experience_matches_example_output():
    """The example output records the date 'Present' was measured at, so the sample resume reproduces it exactly."""
    exp = day_module("parsers", "experience_engine")
    resume = """
    Experience
    Senior Data Engineer, Acme Analytics | Jun 2022 - Present
    Data Engineer, Beta Systems | Jan 2020 - May 2022
    Software Intern, Gamma Labs | Jun 2019 - Dec 2019
    """
    expected = load("data/parser_data/day_10/example_output.json")
    profile = exp.parse_experience(resume, candidate_id="cand_001", as_of=datetime.date.fromisoformat(expected["as_of"]))
    exp.score_profile_relevance(profile, exp.SAMPLE_REQUIREMENTS)
    assert json.loads(profile.to_json()) == expected


def test_day11_profile_follows_its_schema():
    edu = day_module("parsers", "education_certification_parser")
    schema = load("data/parser_data/day_11/structured_academic_profile_schema.json")
    profile = json.loads(edu.build_academic_profile(candidate_id="CAND-20931", resume_text=edu.SAMPLE_RESUME_TEXT,
                                                    source_file="resume_20931.pdf", target_role="cloud engineer").to_json())
    assert all(k in profile for k in schema["required"])
    assert len(profile["education"]) == 2 and len(profile["certifications"]) == 3
    tags = schema["properties"]["certifications"]["items"]["properties"]["relevance_tag"]["enum"]
    assert all(c["relevance_tag"] in tags for c in profile["certifications"])
    assert all(isinstance(e["graduation_year"], int) for e in profile["education"])
