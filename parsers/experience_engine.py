"""
Day 10 - Experience Parsing & Relevance Engine
Reference implementation used to generate the Word report.

Pipeline
--------
1. Experience parser: each role line "Title, Company | Mon YYYY - Mon YYYY" ("Present" for a current job)
   gives the company, job title, start / end month and duration of one role.
2. Total experience: the months of all roles are merged first, so overlapping roles count once.
3. Gaps (months without a role between two roles) and overlaps (months held in two or more roles).
4. Relevance scoring: each role's title + company against the job requirements (token overlap, weighted
   by recency and duration), then a duration-weighted profile score.

Dates are whole months and both end months count: "Jan 2020 - May 2022" is 29 months, "Jun 2019 - Dec 2019"
is 7, and a role that ends in December followed by one that starts in January leaves no gap. "Present" and
recency are measured at one as-of date per profile (today unless one is given); later months do not count.

Usage
-----
python experience_engine.py [RESUME.txt] [--requirements TEXT] [--as-of YYYY-MM-DD] [--out FILE.json]
python experience_engine.py --selftest
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from datetime import date        # Days 56/57 swap this name to freeze 'Present': always call date.today()
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------
# 1. STRUCTURED EXPERIENCE OBJECT
# ---------------------------------------------------------------------

@dataclass
class DateRange:
    """Whole months, both ends included: start / end are the first day of the first / last month."""
    start: date
    end: date

    @property
    def months(self) -> int:
        return (self.end.year - self.start.year) * 12 + (self.end.month - self.start.month) + 1

    def to_dict(self):
        return {"start": self.start.isoformat(), "end": self.end.isoformat(), "months": self.months}


@dataclass
class ExperienceRole:
    role_id: str
    company: str
    job_title: str
    start_date: date                  # first day of the start month
    end_date: Optional[date]          # first day of the end month; None => "Present"
    duration_months: int = 0          # months held up to the as-of date, both end months included
    relevance_score: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)


@dataclass
class ExperienceProfile:
    candidate_id: str
    roles: List[ExperienceRole] = field(default_factory=list)
    total_experience_years: float = 0.0
    total_experience_months: int = 0
    gaps: List[DateRange] = field(default_factory=list)
    overlaps: List[DateRange] = field(default_factory=list)
    as_of: Optional[date] = None      # "Present" and recency are measured at this date (None => today)

    def to_json(self) -> str:
        d = asdict(self)
        d = {"candidate_id": d.pop("candidate_id"), "as_of": _iso(d.pop("as_of")), **d}
        for r in d["roles"]:
            r["start_date"] = _iso(r["start_date"])
            r["end_date"] = _iso(r["end_date"])
        d["gaps"] = [g.to_dict() if isinstance(g, DateRange) else g for g in self.gaps]
        d["overlaps"] = [o.to_dict() if isinstance(o, DateRange) else o for o in self.overlaps]
        return json.dumps(d, indent=2, default=str)


def _iso(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


# ---------------------------------------------------------------------
# 2. EXPERIENCE PARSER
# ---------------------------------------------------------------------

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
MONTH_NAME = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
              r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

# Matches lines like: "Software Engineer, Acme Corp | Jan 2020 - Mar 2022" ("Present" for a current job).
# Titles and companies may hold digits and . ' ( ) / & + # ("Sr. Engineer 2", "C++ Developer", "McDonald's");
# only real month names are dates ("Summer 2019" and "Janitor 2020" are not). Title and company are at most
# 100 characters each, which keeps the search linear on long lines without a role.
ROLE_LINE = re.compile(
    r"(?P<title>[^\W\d_][\w .'\u2019()/&+#-]{0,99}),\s*(?P<company>[^\W_][\w .'\u2019()/&+#!-]{0,99})\s*\|\s*"
    r"(?P<start>" + MONTH_NAME + r"\s+\d{4})\s*-\s*(?P<end>" + MONTH_NAME + r"\s+\d{4}|Present)\b",
    re.IGNORECASE,
)


def _parse_month_year(text: str) -> date:
    """First day of the month written as 'Jan 2020', 'January 2020' or 'Sept 2020' (ValueError otherwise)."""
    parts = text.split()
    if len(parts) != 2 or not re.fullmatch(MONTH_NAME, parts[0], re.IGNORECASE) or not re.fullmatch(r"\d{4}", parts[1]):
        raise ValueError(f"not a month and year: {text!r}")
    return date(int(parts[1]), MONTHS[parts[0][:3].lower()], 1)      # year 0000 raises ValueError as well


def _month_index(d: date) -> int:
    return d.year * 12 + d.month - 1


def _month_start(index: int) -> date:
    return date(index // 12, index % 12 + 1, 1)


def _months_held(role: ExperienceRole, as_of: date) -> Optional[Tuple[int, int]]:
    """(first, last) month index of a role, both included, cut at the as-of month; None when no month is
    left (the role starts after the as-of date, or it ends before it starts)."""
    first = _month_index(role.start_date)
    last = _month_index(as_of) if role.end_date is None else min(_month_index(role.end_date), _month_index(as_of))
    return (first, last) if last >= first else None


def _role_spans(profile: ExperienceProfile) -> List[Tuple[int, int]]:
    """Month spans of the roles that hold at least one month, in start order."""
    as_of = profile.as_of or date.today()
    return sorted(span for span in (_months_held(r, as_of) for r in profile.roles) if span)


def parse_experience(resume_text: str, candidate_id: str = "unknown", *,
                     as_of: Optional[date] = None) -> ExperienceProfile:
    """Extracts company, job title and duration for each role in a resume. 'Present' means the as-of date
    (default: today)."""
    as_of = date.today() if as_of is None else date(as_of.year, as_of.month, as_of.day)
    roles: List[ExperienceRole] = []

    for match in ROLE_LINE.finditer(resume_text or ""):
        end_raw = match.group("end")
        try:
            start = _parse_month_year(match.group("start"))
            end = None if end_raw.lower() == "present" else _parse_month_year(end_raw)
        except ValueError:            # e.g. year 0000: not a date, so not a role
            continue

        role = ExperienceRole(
            role_id=f"role_{len(roles) + 1}",
            company=match.group("company").strip(),
            job_title=match.group("title").strip(),
            start_date=start,
            end_date=end,
        )
        span = _months_held(role, as_of)
        role.duration_months = span[1] - span[0] + 1 if span else 0
        roles.append(role)

    profile = ExperienceProfile(candidate_id=candidate_id, roles=roles, as_of=as_of)
    _compute_total_experience(profile)
    _detect_gaps_and_overlaps(profile)
    return profile


def _compute_total_experience(profile: ExperienceProfile) -> None:
    """Counts every month held in at least one role, so overlapping roles are not double-counted."""
    merged = []
    for first, last in _role_spans(profile):
        if merged and first <= merged[-1][1] + 1:         # overlapping or back-to-back: one stretch of work
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))

    total_months = sum(last - first + 1 for first, last in merged)
    profile.total_experience_months = total_months
    profile.total_experience_years = round(total_months / 12, 1)


def _detect_gaps_and_overlaps(profile: ExperienceProfile) -> None:
    """Flags idle periods (gaps) and concurrent roles (overlaps). Each role is compared with every earlier
    role (the last month covered so far), not only with the one before it."""
    gaps, overlaps = [], []
    covered_to = None
    for first, last in _role_spans(profile):
        if covered_to is not None and first > covered_to + 1:
            gaps.append((covered_to + 1, first - 1))
        elif covered_to is not None and first <= covered_to:
            top = min(last, covered_to)
            if overlaps and first <= overlaps[-1][1] + 1:     # continues the previous overlap
                overlaps[-1] = (overlaps[-1][0], max(overlaps[-1][1], top))
            else:
                overlaps.append((first, top))
        covered_to = last if covered_to is None else max(covered_to, last)

    profile.gaps = [DateRange(_month_start(a), _month_start(b)) for a, b in gaps]
    profile.overlaps = [DateRange(_month_start(a), _month_start(b)) for a, b in overlaps]


# ---------------------------------------------------------------------
# 3. EXPERIENCE RELEVANCE SCORING MODULE
# ---------------------------------------------------------------------

def _tokenize(text: str) -> set:
    """Lower-case words; '+', '#' and '.' stay inside a word (C++, C#, Node.js, .NET), but a full stop after
    a word does not ("engineer." -> "engineer")."""
    return {t.rstrip(".") for t in re.findall(r"\.?[a-z0-9][a-z0-9+#.]*", text.lower())}


def _cosine_like_similarity(a: set, b: set) -> float:
    """Jaccard-style overlap used as a lightweight stand-in for embedding
    cosine similarity (swap in a real embedding model for production use)."""
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union


def score_role_relevance(role: ExperienceRole, job_requirements: str,
                          recency_half_life_years: float = 4.0, *, as_of: Optional[date] = None) -> float:
    """Scores one role against job requirements (0-100), combining
    text similarity with a recency weight (older roles count less)."""
    if recency_half_life_years <= 0:
        raise ValueError("recency_half_life_years must be positive")
    as_of = date.today() if as_of is None else date(as_of.year, as_of.month, as_of.day)
    role_text = f"{role.job_title} {role.company}"
    role_tokens = _tokenize(role_text)
    req_tokens = _tokenize(job_requirements or "")

    similarity = _cosine_like_similarity(role_tokens, req_tokens)
    role.matched_keywords = sorted(role_tokens & req_tokens)

    # a role lasts to the end of its last month; a current role, or one ending after the as-of month, is 0 years ago
    if role.end_date is None or _month_index(role.end_date) >= _month_index(as_of):
        years_ago = 0.0
    else:
        years_ago = (as_of - _month_start(_month_index(role.end_date) + 1)).days / 365.25
    recency_weight = 0.5 ** (years_ago / recency_half_life_years)

    duration_weight = min(role.duration_months / 24, 1.0)  # cap at 2 years

    score = similarity * (0.6 + 0.25 * recency_weight + 0.15 * duration_weight) * 100
    role.relevance_score = round(min(score, 100.0), 1)
    return role.relevance_score


def score_profile_relevance(profile: ExperienceProfile, job_requirements: str) -> float:
    """Scores every role, then returns the weighted overall profile score."""
    if not profile.roles:
        return 0.0
    for role in profile.roles:
        score_role_relevance(role, job_requirements, as_of=profile.as_of)

    weights = [max(r.duration_months, 1) for r in profile.roles]
    weighted_sum = sum(r.relevance_score * w for r, w in zip(profile.roles, weights))
    return round(weighted_sum / sum(weights), 1)


# ---------------------------------------------------------------------
# DEMO AND SELF-TEST
# ---------------------------------------------------------------------

SAMPLE_RESUME = """
Experience
Senior Data Engineer, Acme Analytics | Jun 2022 - Present
Data Engineer, Beta Systems | Jan 2020 - May 2022
Software Intern, Gamma Labs | Jun 2019 - Dec 2019
"""
SAMPLE_REQUIREMENTS = "Looking for a data engineer with Python, SQL and pipeline experience"
SAMPLE_CANDIDATE_ID = "cand_001"


def sample_profile(as_of: Optional[date] = None):
    """(profile, overall score) of the sample resume against the sample requirements."""
    profile = parse_experience(SAMPLE_RESUME, SAMPLE_CANDIDATE_ID, as_of=as_of)
    return profile, score_profile_relevance(profile, SAMPLE_REQUIREMENTS)


def _stored_output():
    """(path, data) of the example output: ExampleOutput.json next to this file (Day 10 folder),
    ../data/parser_data/day_10/example_output.json (repository) or ../JSON src/ExampleOutput.json (code copy);
    (None, None) when none is found."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "ExampleOutput.json"),
                 os.path.join(here, "..", "data", "parser_data", "day_10", "example_output.json"),
                 os.path.join(here, "..", "JSON src", "ExampleOutput.json")):
        path = os.path.normpath(path)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return path, json.load(f)
    return None, None


def selftest() -> int:
    as_of = date(2026, 11, 4)

    def parse(text):
        return parse_experience(text, "test", as_of=as_of)

    def rows(profile):
        return [(r.job_title, r.company, r.duration_months) for r in profile.roles]

    def ranges(items):
        return [(r.start.isoformat()[:7], r.end.isoformat()[:7], r.months) for r in items]

    def totals(profile):
        return profile.total_experience_months, ranges(profile.gaps), ranges(profile.overlaps)

    sample, sample_score = sample_profile(as_of)
    path, stored = _stored_output()
    if stored is None:
        stored_ok = None
    else:
        try:
            again, _ = sample_profile(date.fromisoformat(stored["as_of"]))
            stored_ok = json.loads(again.to_json()) == stored
        except (KeyError, TypeError, ValueError):      # no or unreadable "as_of": not this engine's output
            stored_ok = False

    reversed_and_valid = parse("Engineer, Acme | Jan 2022 - Jan 2020\nAnalyst, Beta | Jan 2010 - Dec 2010")
    future = parse("Engineer, Acme | Jan 2026 - Dec 2027\nLead, Beta | Mar 2027 - Present")
    rescored = parse_experience(SAMPLE_RESUME, "test", as_of=date(2023, 1, 1))
    score_profile_relevance(rescored, SAMPLE_REQUIREMENTS)
    rerun = parse("Analyst, Acme | Jan 2018 - Dec 2018\nEngineer, Beta | Mar 2019 - Present\n"
                  "Mentor, Gamma | Jan 2020 - Jun 2020")
    before = totals(rerun)
    _compute_total_experience(rerun)
    _detect_gaps_and_overlaps(rerun)

    class FrozenDate(date):
        @classmethod
        def today(cls):
            return cls(2030, 1, 15)

    real_date = globals()["date"]
    globals()["date"] = FrozenDate
    try:
        frozen = parse_experience("Dev, Acme | Jan 2030 - Present")
    finally:
        globals()["date"] = real_date

    checks = [
        ("sample resume: roles of 54 / 29 / 7 months, 90 months = 7.5 years, no gaps or overlaps, score 12.9",
         rows(sample) == [("Senior Data Engineer", "Acme Analytics", 54), ("Data Engineer", "Beta Systems", 29),
                          ("Software Intern", "Gamma Labs", 7)]
         and totals(sample) == (90, [], []) and sample.total_experience_years == 7.5
         and [r.relevance_score for r in sample.roles] == [14.3, 13.3, 0.0] and sample_score == 12.9),
        (f"sample output equals {path or 'ExampleOutput.json (not found)'}", stored_ok),
        ("both end months count: Mar-Mar 2021 is 1 month, Jun-Dec 2019 is 7, Jan 2020-May 2022 is 29",
         [r.duration_months for r in parse("Analyst, Acme | Mar 2021 - Mar 2021\nEngineer, Beta | Jun 2019 - "
                                           "Dec 2019\nLead, Gamma | Jan 2020 - May 2022").roles] == [1, 7, 29]),
        ("back-to-back roles leave no gap; a real gap lists its idle months",
         totals(parse("Analyst, Acme | Jan 2018 - Dec 2018\nEngineer, Beta | Jan 2019 - Mar 2019\n"
                      "Lead, Gamma | Jun 2019 - Present")) == (105, [("2019-04", "2019-05", 2)], [])),
        ("a long role over later ones hides no gap, and every role is checked for overlap with it",
         totals(parse("Manager, Acme | Jan 2015 - Dec 2020\nAdvisor, Beta | Mar 2016 - Jun 2016\n"
                      "Mentor, Gamma | Jan 2019 - Mar 2019"))
         == (72, [], [("2016-03", "2016-06", 4), ("2019-01", "2019-03", 3)])),
        ("concurrent roles count once in the total and form one overlap period",
         totals(parse("Engineer, Acme | Jan 2020 - Jun 2021\nConsultant, Beta | Mar 2021 - Present\n"
                      "Mentor, Gamma | May 2021 - Aug 2021")) == (83, [], [("2021-03", "2021-08", 6)])),
        ("a reversed date range adds nothing (the total is never negative)",
         rows(reversed_and_valid) == [("Engineer", "Acme", 0), ("Analyst", "Beta", 12)]
         and totals(reversed_and_valid) == (12, [], [])),
        ("months after the as-of date do not count (future start 0, future end cut at the as-of month)",
         rows(future) == [("Engineer", "Acme", 11), ("Lead", "Beta", 0)] and totals(future) == (11, [], [])),
        ("words that are not months and impossible years are skipped instead of crashing",
         rows(parse("Intern, Acme | Summer 2019 - Fall 2019\nEngineer, Beta | Jan 0000 - Present\n"
                    "Cleaner, Gamma | Janitor 2020 - Present\nAnalyst, Delta | Jan 2020 - Mar 2020"))
         == [("Analyst", "Delta", 3)]),
        ("titles and companies keep digits, punctuation and accents",
         [(r.job_title, r.company) for r in parse(
             "Sr. Data Engineer, Acme (India) | Jan 2020 - Present\nC++ Developer, McDonald's | Jan 2018 - Dec 2019\n"
             "Software Engineer 2, Soci\u00e9t\u00e9 G\u00e9n\u00e9rale | Jan 2017 - Dec 2017").roles]
         == [("Sr. Data Engineer", "Acme (India)"), ("C++ Developer", "McDonald's"),
             ("Software Engineer 2", "Soci\u00e9t\u00e9 G\u00e9n\u00e9rale")]),
        ("relevance: a full stop does not hide a keyword, and a future end date does not raise recency",
         _tokenize("Data engineer. C++, C#, Node.js and .NET.")
         == {"data", "engineer", "c++", "c#", "node.js", "and", ".net"}
         and score_role_relevance(parse("Data Engineer, Acme | Jan 2020 - Dec 2030").roles[0], "Data engineer.",
                                  as_of=as_of)
         == score_role_relevance(parse("Data Engineer, Acme | Jan 2020 - Present").roles[0], "Data engineer.",
                                 as_of=as_of) == 66.7),
        ("'Present', durations and recency use the profile's as-of date, and the JSON records it",
         [(r.duration_months, r.relevance_score) for r in rescored.roles] == [(8, 12.9), (29, 15.0), (7, 0.0)]
         and json.loads(rescored.to_json())["as_of"] == "2023-01-01"),
        ("totals, gaps and overlaps can be recomputed on the same profile without duplicates",
         before == totals(rerun) == (105, [("2019-01", "2019-02", 2)], [("2020-01", "2020-06", 6)])),
        ("text without role lines gives no roles, 0 months and a 0 profile score",
         parse("").roles == [] and parse(None).total_experience_months == 0
         and score_profile_relevance(parse("Experience\nVarious roles, see LinkedIn"), "data engineer") == 0.0),
        ("lines written in the Day 10 form by Days 56 / 57 / 68 still match ROLE_LINE",
         all(ROLE_LINE.search(s) for s in ("Data Engineer, Beta Systems | Jan 2020 - May 2022",
                                           "Front-End Dev, A.B. Corp & Co | Mar 2023 - Present"))),
        ("'Present' follows a replaced module-level date (Days 56 / 57 freeze the clock this way)",
         frozen.as_of == real_date(2030, 1, 15) and rows(frozen) == [("Dev", "Acme", 1)]),
    ]
    for name, ok in checks:
        print(f"  {'skip' if ok is None else 'ok  ' if ok else 'FAIL'} {name}")
    run = [ok for _, ok in checks if ok is not None]
    skipped = len(checks) - len(run)
    print(f"self-test: {sum(run)}/{len(run)} passed" + (f", {skipped} skipped" if skipped else ""))
    return 0 if all(run) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Day 10 experience engine: resume text -> structured experience JSON")
    ap.add_argument("resume", nargs="?", help="UTF-8 resume text file (default: the built-in sample resume)")
    ap.add_argument("--requirements", default=SAMPLE_REQUIREMENTS,
                    help="job requirements the roles are scored against (default: the sample data engineer job)")
    ap.add_argument("--candidate-id", default=SAMPLE_CANDIDATE_ID, help="candidate id written to the JSON")
    ap.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="the date 'Present' means (default: today)")
    ap.add_argument("--out", help="write the JSON to this file instead of printing it")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.resume:
        with open(a.resume, encoding="utf-8-sig") as f:
            text = f.read()
    else:
        text = SAMPLE_RESUME

    profile = parse_experience(text, a.candidate_id, as_of=a.as_of)
    overall_score = score_profile_relevance(profile, a.requirements)

    print("Total experience:", profile.total_experience_years, "years", f"(as of {profile.as_of.isoformat()})")
    print("Gaps:", [g.to_dict() for g in profile.gaps])
    print("Overall relevance score:", overall_score)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(profile.to_json() + "\n")
        print(f"{len(profile.roles)} roles written to {a.out}")
    else:
        print(profile.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
