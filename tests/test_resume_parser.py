"""Tests for parsers/resume_parser.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parsers.resume_parser import parse_resume_text


def test_parse_resume_text_extracts_email():
    text = "Jordan Lee\njordan.lee@example.com\nSkills: Python, SQL"
    result = parse_resume_text(text)
    assert result["email"] == "jordan.lee@example.com"


def test_parse_resume_text_extracts_skills():
    text = "Experience with Python and SQL and Docker."
    result = parse_resume_text(text)
    assert "Python" in result["skills"]
    assert "SQL" in result["skills"]
    assert "Docker" in result["skills"]


def test_parse_resume_text_handles_missing_email():
    text = "No contact info here, just skills: Python"
    result = parse_resume_text(text)
    assert result["email"] is None


if __name__ == "__main__":
    test_parse_resume_text_extracts_email()
    test_parse_resume_text_extracts_skills()
    test_parse_resume_text_handles_missing_email()
    print("All resume_parser tests passed.")
