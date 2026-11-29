"""
config.py

Central place for project-wide constants and paths.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

SAMPLE_RESUME_JSON = DATA_DIR / "parser_data" / "day_03" / "sample_resume.json"
SAMPLE_RESUME_TXT = DATA_DIR / "parser_data" / "day_03" / "sample_resume.txt"
SAMPLE_JD_JSON = DATA_DIR / "parser_data" / "day_03" / "sample_job_description.json"
SAMPLE_CANDIDATE_PROFILE_JSON = DATA_DIR / "parser_data" / "day_03" / "sample_candidate_profile.json"

APP_VERSION = "0.1.0"
