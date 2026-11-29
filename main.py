"""
main.py

An end-to-end pipeline demonstrating how the modules connect:
parsers -> ats_engine -> screening_ai -> interview_ai -> scoring

Run with:  python main.py

It is also the entry point to every Day 1-70 module (each run is logged as an AI activity in
logs/ai_activity.jsonl and logs/ai_system.log):

    python main.py                         # the Day 3 sample pipeline (same as: python main.py pipeline)
    python main.py list                    # every module: day, package, file, self-test
    python main.py run 47 --gold           # a day's main module with its own arguments
    python main.py run technical_scoring_engine --selftest
    python main.py selftest [DAY ...]      # every module's self-test (or import check); e.g. selftest 40-50
    python main.py rebuild [FROM [TO]]     # regenerate the data/<stage>_data/day_NN artefacts in day order (default 40-70)
    python main.py activity                # the latest AI activity records
"""

import argparse
import sys

from parsers.resume_parser import parse_resume_file
from parsers.jd_parser import load_job_description, normalize_requirements
from ats_engine.matcher import match_candidate_to_job
from screening_ai.screener import screen_candidate
from interview_ai.question_generator import generate_questions
from scoring.scorer import compute_final_score
from utils.logger import get_logger, ai_activity, read_activity
from utils.config import SAMPLE_RESUME_TXT, SAMPLE_JD_JSON

logger = get_logger(__name__)


def run_pipeline():
    logger.info("=== Starting AI recruitment pipeline ===")

    # 1. Parse inputs
    with ai_activity("parsers", "parse_inputs", resume=SAMPLE_RESUME_TXT.name, jd=SAMPLE_JD_JSON.name) as act:
        candidate = parse_resume_file(str(SAMPLE_RESUME_TXT))
        jd_raw = load_job_description(str(SAMPLE_JD_JSON))
        jd = normalize_requirements(jd_raw)
        act.record(candidate=candidate["name"], skills=len(candidate["skills"]), job_id=jd["job_id"])

    # 2. ATS matching
    with ai_activity("ats_engine", "match", candidate=candidate["name"], job_id=jd["job_id"]) as act:
        match_report = match_candidate_to_job(candidate, jd)
        act.record(coverage=round(match_report["required_coverage"], 3), eligible=match_report["is_eligible"])

    # 3. Screening decision
    with ai_activity("screening_ai", "screen", candidate=candidate["name"]) as act:
        screening_result = screen_candidate(match_report)
        act.record(decision=screening_result["decision"])

    # 4. Interview question generation (only if not rejected)
    questions = []
    if screening_result["decision"] != "REJECT":
        with ai_activity("interview_ai", "generate_questions", candidate=candidate["name"]) as act:
            questions = generate_questions(
                matched_required=match_report["matched_required"],
                missing_required=match_report["missing_required"],
            )
            act.record(questions=len(questions))

    # 5. Final scoring
    with ai_activity("scoring", "final_score", candidate=candidate["name"]) as act:
        final = compute_final_score(
            ats_coverage=match_report["required_coverage"],
            screening_decision=screening_result["decision"],
        )
        act.record(final_score=final["final_score"])

    logger.info("=== Pipeline complete ===")

    print("\n--- Candidate ---")
    print(candidate)
    print("\n--- ATS Match Report ---")
    print(match_report)
    print("\n--- Screening Decision ---")
    print(screening_result)
    print("\n--- Interview Questions ---")
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q}")
    print("\n--- Final Score ---")
    print(final)
    return {"candidate": candidate, "match_report": match_report, "screening": screening_result,
            "questions": questions, "final": final}


def cli(argv=None):
    """Command line: the pipeline (default) or the Day 1-70 module runner (utils/runner.py)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] == "pipeline":
        run_pipeline()
        return 0
    from utils import runner

    if argv[0] == "run":                                 # everything after the module goes to the module itself
        if len(argv) < 2:
            print("usage: python main.py run <day | module> [module arguments ...]")
            return 2
        try:
            rc, _ = runner.run(argv[1], argv[2:])
        except ValueError as e:
            print(e)
            return 2
        return rc if isinstance(rc, int) else 1
    ap = argparse.ArgumentParser(prog="main.py", description="Zecpath AI hiring platform - Days 1-70")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pipeline", help="the Day 3 sample pipeline (default)")
    sub.add_parser("list", help="every module with its day, package and check")
    sub.add_parser("run", help="run a day's module: python main.py run <day | module> [args ...]")
    st = sub.add_parser("selftest", help="self-tests (or import checks) of every module or of the given days")
    st.add_argument("days", nargs="*", help="days or ranges, e.g. 8 40-50")
    st.add_argument("--workers", type=int, default=2, help="modules checked at the same time (default 2)")
    rb = sub.add_parser("rebuild", help="regenerate data/<stage>_data/day_NN artefacts in day order")
    rb.add_argument("first", nargs="?", type=int, default=runner.DEFAULT_REBUILD[0])
    rb.add_argument("last", nargs="?", type=int, default=None)
    ac = sub.add_parser("activity", help="the latest AI activity records")
    ac.add_argument("-n", type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("\n".join(runner.describe()))
        return 0
    if a.cmd == "selftest":
        try:
            days = runner.day_numbers(a.days)
        except ValueError as e:
            print(e)
            return 2
        if a.workers < 1:
            print("--workers must be 1 or more")
            return 2
        res = runner.selftest(days, workers=a.workers)
        if not res:                                      # e.g. Day 1: a report, no module to check
            print(f"no Python module in the days given ({' '.join(a.days)}): use 'python main.py list'")
            return 2
        bad = [r for r in res if not r["ok"]]
        print(f"\n{len(res) - len(bad)}/{len(res)} modules pass" + (f"; failing: {', '.join(r['path'] for r in bad)}"
                                                                     if bad else ""))
        return 1 if bad else 0
    if a.cmd == "rebuild":
        last = a.last if a.last is not None else runner.DEFAULT_REBUILD[1]
        if not runner.LAST_DAY >= last >= a.first >= 1:
            print(f"rebuild takes a first and a last day between 1 and {runner.LAST_DAY}, first day first "
                  f"(got {a.first} {last})")
            return 2
        res = runner.rebuild(a.first, last)
        bad = ["Day %s %s" % (r["day"], r["module"]) for r in res if r["exit_code"] != 0]
        print(f"\nrebuilt Days {a.first}-{last}: {len(res) - len(bad)}/{len(res)} commands exit 0"
              + (f"; exit != 0: {', '.join(bad)}" if bad else ""))
        return 1 if bad else 0
    if a.cmd == "activity":
        for r in read_activity(a.n):
            print(r)
        return 0
    run_pipeline()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
