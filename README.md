# Zecpath AI Hiring Platform

The AI system of the **Zecpath AI Job Portal**, built day by day during a 70-day internship at Zecser Business LLP
(Emmanuvel Jose, Data Science Engineer intern). A candidate goes from resume to decision:

```
resume / JD parsing -> ATS scoring -> AI voice screening -> HR interview -> technical interview + machine test
  -> integrity check -> cross-round aggregation -> final recommendation (Selected / Hold / Rejected)
```

with governance and security, an API gateway, performance tuning, observability, releases and the final handover
around it. Every Python module written on Days 1-70 is in this repository, arranged by pipeline stage, and every
day's datasets and reports are kept with it.

## Repository layout

```
zecpath-ai-hiring-platform/
├── main.py           Day 3 end-to-end pipeline + the entry point to every day's module
├── data/             datasets, schemas and generated reports: one folder per day, in the data folder of its stage
│   ├── parser_data/         day_03 ... day_11           samples, resume / JD schemas, parser outputs
│   ├── ats_engine_data/     day_12 ... day_20           matching, performance, documentation, production ATS
│   ├── screening_ai_data/   day_21 ... day_32           question bank, transcripts, screening scores and reports
│   ├── interview_ai_data/   day_33 ... day_50 (not 41)  HR and technical interview, behaviour, integrity, machine test
│   ├── scoring_data/        day_41, day_51 ... day_54   unified scores, decisions, hiring reports
│   └── ai_platform_data/    day_55 ... day_70           governance, simulation, API, observability, releases, handover
├── parsers/          Days 3, 6, 8-11    resume and JD parsing: sections, skills, experience, education
├── ats_engine/       Days 3, 12-20      semantic matching, ATS scoring, ranking, fairness, ATS API, testing, production ATS
├── screening_ai/     Days 3, 21-32      eligibility, screening question bank, transcripts, intent, screening score, flow
├── interview_ai/     Days 3, 33-50      HR interview AI (33-45), technical interview, behaviour, integrity, machine test
├── scoring/          Days 3, 41, 51-54  unified score, cross-round aggregation, final recommendation, hiring reports
├── ai_platform/      Days 55-70         governance, full-system simulation, stable release, API gateway, performance,
│                                        observability, handbook, demo, release 1.2.0, submission and handover
├── utils/            logger.py (AI activity logging), config.py, layout.py (where every day's file lives), runner.py
├── tests/            pytest suite
├── logs/             ai_system.log and ai_activity.jsonl, written at runtime
├── requirements.txt  pinned third-party packages, with the days that need each one
└── .github/          GitHub Actions workflow that runs the pipeline and the test suite
```

`utils/layout.py` records, for every file, its day and the folder it was delivered in (`1 to 20 Days`,
`21 to 40 Days`, `41 to 60 Days`, `61 to 70 Days`), so the tools that reason about days (Days 61, 62, 68, 69, 70)
see the same files they saw in the day folders. Its `DATA_FOLDERS` table says which data folder holds each day
(`layout.data_dir(47)` -> `data/interview_ai_data/day_47`).

## Setup

Python 3.14 is required (the Day 35/36 modules use 3.14 syntax; Days 44/45 check it).

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Most modules use only the standard library; `requirements.txt` names the days that need each package.

Get the code with `git clone` (or GitHub's "Download ZIP"), not by copying files through an editor:
`.gitattributes` keeps every file byte-for-byte, because the Day 45 and Day 68 release checks compare sha256
fingerprints and the delivered files mix CRLF and LF line endings.

## Running it

```
python main.py                          # Day 3 sample pipeline: parse -> ATS -> screening -> interview -> score
python main.py list                     # every module with its day, package and check
python main.py run 47 --gold            # a day's main module with its own arguments (logged as an AI activity)
python main.py run final_recommendation_engine --candidate T05
python main.py selftest                 # every module's self-test or import check (about 4 minutes)
python main.py selftest 40-50           # only some days
python main.py rebuild                  # regenerate the Day 40-70 reports in day order (about 35 minutes)
python main.py activity                 # the latest AI activity records
pytest                                  # test suite (quick module checks; ZECPATH_FULL_SELFTEST=1 runs all 70 days)
```

Every module also keeps its own command line and can be run directly, for example
`python interview_ai/technical_scoring_engine.py --gold`, `python ai_platform/release_ready_system.py --verify-release`
or `python ai_platform/final_demo_handover.py --doctor`. The Day 16 ATS API starts with
`python ats_engine/ats_api.py --serve` (or `uvicorn ats_engine.ats_api:app --reload`); the Day 3 modules run as a
package from this folder, e.g. `python -m scoring.candidate_scorer`.

## Tests

`pytest` runs the Day 3 unit tests and checks that the layout is complete (every file present, every module
compiles, every day's data in the data folder of its stage, no old day-folder paths left), that Days 6, 8, 9 and
10 reproduce their delivered results, the Day 11 parser, the Day 16 API flow and error envelope, the logging
system and its `LOG_LEVEL` setting, the `main.py` pipeline and runner (including that it refuses days and modules
that do not exist), the quick self-tests of the day modules, that every JSON file under `data/` is valid and free
of paths of the machine that built it, that the JSON schemas of Days 4, 11 and 23-28 are well formed and the
sample documents delivered with them validate against them, that the Day 45 and Day 68 releases verify against
their manifests, and that the built Day 68 report passes all of its release gates.
`ZECPATH_FULL_SELFTEST=1 pytest` adds the slower self-tests of Days 50, 55-57 and 59-66.

GitHub Actions (`.github/workflows/tests.yml`) installs `requirements.txt` and runs the Day 3 pipeline and this
suite on Windows with Python 3.14 for every push and pull request. The project was built and verified on Windows;
other systems are not part of the test run.

## Logging system for AI activities

`utils/logger.py` (Day 3) gives every module a logger with console output and a rotating file,
`logs/ai_system.log` (1 MB, 3 backups). On top of it every AI activity is recorded as one JSON object per line in
`logs/ai_activity.jsonl` - which component ran, the action, its inputs, the result, how long it took and how it ended
(`started` / `ok` / `error` / `failed`, with the exit code for module runs):

```python
from utils.logger import get_logger, ai_activity, log_ai_event

with ai_activity("ats_engine", "match", candidate="Jordan Lee") as act:
    report = match_candidate_to_job(candidate, jd)
    act.record(coverage=report["required_coverage"])
```

Each stage of the `main.py` pipeline and every module run through `main.py run / selftest / rebuild` is logged this
way. The level comes from the `LOG_LEVEL` environment variable or from a `.env` file in this folder (copy
`.env.example` to `.env`; a variable that is already set in the environment wins). Day 61 (`ai_platform/ai_observability_system.py`) designs
the platform-level observability on top: structured privacy-safe logs, metrics, traces, alerts and dashboards.

## How the days connect

Later days load earlier modules by file path, so each day stays runnable on its own exactly as it was delivered
(Day 26 loads its sibling modules by name, Day 51 loads Days 13 and 26, Day 57 loads Day 56 which loads Days 8-55,
and so on). A module writes its JSON report to its own `data/<stage>_data/day_NN/` folder and reads earlier days'
reports from theirs.

The Day 40-70 reports record sha256 fingerprints of the modules they load. After changing code, rebuild them in
day order (`python main.py rebuild`; Day 54's report is refreshed under both of its delivered names). Two commands
check the files on disk against the built reports:

```
python ai_platform/release_ready_system.py --verify-release     # release zecpath-ai 1.2.0 (Day 68)
python interview_ai/hr_interview_module.py --verify-release     # HR interview module 1.1.0 (Day 45)
```

Days 1-39 keep their data as delivered; `python main.py rebuild 12 39` regenerates it too (Day 36's sample was
produced by an earlier version of its code, so it would change).

The Day 69 / Day 70 submission tools also read the Word / PDF reports, task briefs and decks. Those stay in the
original day folders: they are found through `ZECPATH_WORKSPACE` or the folder this repository sits in, and are
placed under `docs/day_NN/` in a written package. A clone without the day folders (the reports are not part of
this repository) still runs every module and passes the test suite, but these two tools then report the documents
as missing: the Day 69 build fails check SUB-01 (a report for every day) and exits 1, the Day 70 build reads NOT
READY (FS-01, FS-02, FS-06), and `python ai_platform/final_demo_handover.py --doctor` flags the Day 66 deck
(KT-1). The Day 69 and Day 70 reports in `data/` were built with the day folders present.

## Day index

| Day | Module(s) | Data |
|-----|-----------|------|
| 3 | `main.py`, `parsers/resume_parser.py`, `parsers/jd_parser.py`, `ats_engine/matcher.py`, `ats_engine/ats_analyzer.py`, `screening_ai/screener.py`, `screening_ai/candidate_screening.py`, `interview_ai/question_generator.py`, `interview_ai/interview_generator.py`, `scoring/scorer.py`, `scoring/candidate_scorer.py`, `utils/logger.py`, `utils/config.py` | `data/parser_data/day_03` |
| 4 | resume and JD JSON schemas | `data/parser_data/day_04` |
| 6 | `parsers/job_description_parser.py` | `data/parser_data/day_06` |
| 8 | `parsers/resume_classifier.py`, `parsers/eval_dataset.py` | `data/parser_data/day_08` |
| 9 | `parsers/skill_extraction_engine.py`, `parsers/skill_dictionary.py` | `data/parser_data/day_09` |
| 10 | `parsers/experience_engine.py` | `data/parser_data/day_10` |
| 11 | `parsers/education_certification_parser.py` | `data/parser_data/day_11` |
| 12 | `ats_engine/semantic_matching_engine.py`, `ats_engine/semantic_matching_figures.py` | `data/ats_engine_data/day_12` |
| 13 | `ats_engine/ats_scoring_engine.py` | - |
| 14 | `ats_engine/candidate_ranking_system.py` | `data/ats_engine_data/day_14` (written when run) |
| 15 | `ats_engine/resume_fairness.py` | - |
| 16 | `ats_engine/ats_api.py` | - |
| 17 | `ats_engine/ats_testing.py` | `data/ats_engine_data/day_17` (written when run) |
| 18 | `ats_engine/ats_engine_optimized.py` | `data/ats_engine_data/day_18` |
| 19 | `ats_engine/ats_documentation.py` | `data/ats_engine_data/day_19` |
| 20 | `ats_engine/ats_production_system.py` (File 1), `ats_engine/ATS_AI_System.py` (File 2) | `data/ats_engine_data/day_20` |
| 21 | `screening_ai/eligibility_engine.py` | `data/screening_ai_data/day_21` |
| 22 | `screening_ai/hr_screening_dataset.py` | `data/screening_ai_data/day_22` |
| 23 | `screening_ai/transcript_data_architecture.py` | `data/screening_ai_data/day_23` |
| 24 | `screening_ai/clean_transcript_processor.py`, `screening_ai/transcript_normalization_module.py`, `screening_ai/stt_accuracy_test_report.py` | `data/screening_ai_data/day_24` |
| 25 | `screening_ai/answer_understanding_engine.py`, `screening_ai/intent_classifier.py`, `screening_ai/structured_answer_format.py` | `data/screening_ai_data/day_25` |
| 26 | `screening_ai/screening_scoring_engine.py`, `screening_ai/per_question_score_breakdown.py`, `screening_ai/final_screening_score_object.py` | `data/screening_ai_data/day_26` |
| 27 | `screening_ai/confidence_sentiment_analyzer.py` | `data/screening_ai_data/day_27` |
| 28 | `screening_ai/screening_report_builder.py` | `data/screening_ai_data/day_28` |
| 29 | `screening_ai/conversation_flow_engine.py` | `data/screening_ai_data/day_29` |
| 30 | `screening_ai/screening_optimization_suite.py` | `data/screening_ai_data/day_30` |
| 31 | `screening_ai/edge_case_failure_handling.py` | `data/screening_ai_data/day_31` |
| 32 | `screening_ai/ai_screening_system.py` | `data/screening_ai_data/day_32` |
| 33 | `interview_ai/hr_interview_engine.py` | `data/interview_ai_data/day_33` |
| 34 | `interview_ai/dynamic_followup_engine.py` | `data/interview_ai_data/day_34` |
| 35 | `interview_ai/communication_scoring_model.py` | `data/interview_ai_data/day_35` |
| 36 | `interview_ai/confidence_stress_analyzer.py` | `data/interview_ai_data/day_36` |
| 37 | `interview_ai/hr_interview_scoring_engine.py` | `data/interview_ai_data/day_37` |
| 38 | `interview_ai/aptitude_logic_engine.py` | `data/interview_ai_data/day_38` |
| 39 | `interview_ai/interview_summary_generator.py` | `data/interview_ai_data/day_39` |
| 40 | `interview_ai/hr_interview_simulation.py` | `data/interview_ai_data/day_40` |
| 41 | `scoring/unified_scoring_engine.py` | `data/scoring_data/day_41` |
| 42 | `interview_ai/stable_hr_interview_aii.py` | `data/interview_ai_data/day_42` |
| 43 | `interview_ai/ethics_compliance_review.py` | `data/interview_ai_data/day_43` |
| 44 | `interview_ai/hr_interview_api.py` | `data/interview_ai_data/day_44` |
| 45 | `interview_ai/hr_interview_module.py` | `data/interview_ai_data/day_45` |
| 46 | `interview_ai/technical_interview_blueprint.py` | `data/interview_ai_data/day_46` |
| 47 | `interview_ai/technical_scoring_engine.py` | `data/interview_ai_data/day_47` |
| 48 | `interview_ai/behavioral_analysis_framework.py` | `data/interview_ai_data/day_48` |
| 49 | `interview_ai/integrity_detection_engine.py` | `data/interview_ai_data/day_49` |
| 50 | `interview_ai/machine_test_engine.py` | `data/interview_ai_data/day_50` |
| 51 | `scoring/cross_round_aggregation_engine.py` | `data/scoring_data/day_51` |
| 52 | `scoring/final_recommendation_engine.py` | `data/scoring_data/day_52` |
| 53 | `scoring/hiring_report_generator.py` | `data/scoring_data/day_53` |
| 54 | `scoring/optimization_refinement_engine.py` | `data/scoring_data/day_54` |
| 55 | `ai_platform/ai_governance_security.py` | `data/ai_platform_data/day_55` |
| 56 | `ai_platform/full_system_simulation.py` | `data/ai_platform_data/day_56` |
| 57 | `ai_platform/stable_ai_system.py` | `data/ai_platform_data/day_57` |
| 58 | `ai_platform/advanced_feature_proposal.py` | `data/ai_platform_data/day_58` |
| 59 | `ai_platform/ai_integration_gateway.py` | `data/ai_platform_data/day_59` |
| 60 | `ai_platform/performance_scaling_engine.py` | `data/ai_platform_data/day_60` |
| 61 | `ai_platform/ai_observability_system.py` | `data/ai_platform_data/day_61` |
| 62 | `ai_platform/zecpath_handbook_builder.py` | `data/ai_platform_data/day_62` |
| 63 | `ai_platform/demo_simulation_environment.py` | `data/ai_platform_data/day_63` |
| 64 | `ai_platform/internal_review_engine.py` | `data/ai_platform_data/day_64` |
| 65 | `ai_platform/production_ai_system.py` | `data/ai_platform_data/day_65` |
| 66 | `ai_platform/demo_presentation_kit.py` | `data/ai_platform_data/day_66` |
| 67 | `ai_platform/mock_demo_day.py` | `data/ai_platform_data/day_67` |
| 68 | `ai_platform/release_ready_system.py` | `data/ai_platform_data/day_68` |
| 69 | `ai_platform/final_submission_package.py` | `data/ai_platform_data/day_69` |
| 70 | `ai_platform/final_demo_handover.py` | `data/ai_platform_data/day_70` |

Days 1, 2, 5 and 7 delivered reports only (product study, architecture, extraction design, data pipeline).

## What changed when the days were arranged here

- Each file moved into its stage package or its day's data folder under the same name, except Day 6's
  JobDescriptionParser.py and SampleOutputExample1/2.json -> `parsers/job_description_parser.py` and
  `data/parser_data/day_06/sample_output_example_1/2.json`, Day 12's generate_figures.py (from its download bundle) ->
  `ats_engine/semantic_matching_figures.py`, Day 10's ExampleOutput.json -> `data/parser_data/day_10/example_output.json`,
  and a data file that had no `.json` extension (Day 11).
- Path handling only: tables like `("41 to 60 Days", "Day 47", "technical_scoring_engine.py")` now read
  `("interview_ai", "technical_scoring_engine.py")` or `("data", "interview_ai_data", "day_47", "...json")`,
  outputs go to the day's data folder, and the Day 61/62/68/69/70 scanners read `utils/layout.py`. Scoring,
  decisions and every other computation are unchanged.
- Data grouped by stage: the day folders first sat directly under `data/` (`data/day_47/`). Each one then moved,
  unchanged, into the data folder of its stage (`data/interview_ai_data/day_47/`), and the path tables of the
  modules gained that folder name. Path handling only again.
- The Day 40-70 reports were rebuilt after the last of these changes (14 November 2026), and the reports that
  fingerprint the Day 23-26 modules or the tooling (Days 62 and 66-70) again after the schema fixes below
  (17 November 2026): their fingerprints match the files in this repository, both `--verify-release` checks pass,
  and they name files by their paths here.
- Fixes needed to make every day run, or run the same on every machine:
  - Day 3: the two Day 3 repository variants are merged (the `main.py` pipeline plus the second variant's modules
    and test; its `parse_resume()` joins `parsers/resume_parser.py`). `scoring/scorer.py` reports the weights it
    used rounded to four decimals (0.375, not 0.37499999999999994); the score itself is computed as before.
  - Day 6: the delivered file was the parser's interface only (its stages did not exist). The five stages are
    implemented, and the Day 6 folder holds the same corrected parser and samples. The parser reproduces both
    sample outputs of the Day 6 report (plus a per-field `metadata.field_confidence`); `--selftest` checks this.
  - Days 8 and 9: the demos opened sample files that were never delivered. `data/parser_data/day_08/sample_resume.txt` is
    resume 1 of the Day 8 evaluation set; `data/parser_data/day_09/sample_resume_skills.txt` reproduces
    `data/parser_data/day_09/structured_skill_output.json` exactly.
  - Day 8: the classifier took any line with a section word for a heading and dropped it ("I have 5 years of
    experience in Java", "Skills: React, Node.js", "Product Manager, Education Technology Startup"), let the
    keyword list's order beat the heading's own words ("PROJECT EXPERIENCE" became Work Experience), gave a
    resume without headings one NLP vote for all its lines (2/6 right on the evaluation set), filed a header
    with a GitHub link under Projects, and did not split table cells or side-by-side columns.
    `resume_classifier.py` and `eval_dataset.py` are corrected and the Day 8 folder holds the same files;
    `--selftest` runs 21 checks, the demo has its sample resume built in, and `accuracy_report.json` is
    regenerated (92.31% on the 26 labelled lines, was 80.77%). The decisions and the agreement figures of Days 56-70
    stay the same. With the corrected Day 8 and Day 10 modules four Day 57 edge cases (EC-11 to EC-14) already pass
    before its fixes (10/49, was 6/49), so three of its 38 bugs (P06, P07, P08) count as hardened instead of fixed,
    and Day 56's metamorphic tests give 9/16 (was 8/16).
  - Day 9: the skill engine read ordinary words as skills ("mean" / "lamp" as the MEAN / LAMP stacks, "laws" as
    AWS, "Gita" as Git, "nodes" as Node.js, "5 PM" as Project Management, "BA in English" as Business Analysis),
    expanded LAMP to Python, could never match the aliases written with a "/" ("ui/ux", "agile/scrum"), missed or
    only fuzzy-matched a skill next to punctuation ("(ML)", "AWS."), and also read "Java Script" as Java. Both
    files are corrected and the Day 9 folder holds the same two; `--selftest` runs 15 checks, the demo has its
    sample resume built in, and `structured_skill_output.json` is unchanged and still reproduced exactly. On the
    resumes of Days 56, 57 and 63 the extracted skills, ATS scores and decisions stay the same.
  - Day 10: the experience engine counted every role a month short ("Jan 2020 - May 2022" gave 28 months), so
    back-to-back roles showed a one-month gap; it compared each role only with the one before it (a long role
    around later ones gave false gaps and missed overlaps), let reversed or future dates take months off or add
    them to the total, crashed on words like "Summer 2019", dropped or cut roles whose title or company has
    digits, punctuation or accents ("Sr. Data Engineer", "C++ Developer", "McDonald's"), missed a keyword before a
    full stop, raised recency for end dates in the future, and did not record the date "Present" was measured at.
    The engine and `example_output.json` are corrected (the JSON now has `as_of`, and gaps / overlaps list their
    `months`), and the Day 10 folder holds the same two files; `--selftest` runs 16 checks, including that the
    sample resume reproduces the JSON exactly. Totals rise by about a month per role.
  - Day 16: every error response failed (the job id was passed as the HTTP status). Statuses now follow the Day 16
    report (400 / 404 / 409 / 415 / 500); `--serve` starts the server; `python-multipart` is listed; the shortlist
    request uses Pydantic's `min_length` (its `min_items` is deprecated and warned on every import).
  - Day 18: the report was written to a hard-coded `/home/claude/...` path; it now goes to `data/ats_engine_data/day_18/`.
  - Days 23, 25 and 26: three screening schemas rejected the documents their own day delivered. Day 23's voice
    transcript schema required a string `recording_url`, but the sample transcript has no recording (null). Day
    25's answer `entities` were `oneOf` five shapes that each accepted any object, so no answer matched exactly
    one; each shape now lists its fields and allows no others, and an answer must match one of them (`anyOf`).
    Day 26's final score schema pointed at `#/definitions/PerQuestionScoreBreakdown` in the per-question schema,
    which has no definitions; it now refers to that schema document itself. The three modules and their schema
    files are corrected; `tests/test_schemas.py` validates every delivered sample against its schema.
  - Day 46: `effective_experience()` still counted every role a month short of the corrected Day 10 engine
    ("Jan 2020 - May 2022" gave 28 months, and a December end followed by a January start left a one-month hole
    in `total_years` and `relevant_years`), and its built-in parser for a missing Day 10 file still had the old
    Day 10 pattern: it crashed on words like "Summer 2019" and on year 0000, and dropped or cut roles whose title
    or company has digits or punctuation ("Sr. Data Engineer", "C++ Developer", "McDonald's"). Both end months
    now count up to `AS_OF` (a role that starts later, or ends before it starts, adds nothing), and the built-in
    parser matches Day 10's `ROLE_LINE` and `_parse_month_year`. `technical_interview_blueprint.py` is corrected
    and its JSON regenerated, and the Day 46 folder holds the same two files; `--selftest` runs 14 checks. The
    five demo candidates gain about a month per role (the career switcher T04: 3.83 relevant of 9.83 years, was
    3.75 of 9.67); their bands, level windows, budgets and interview traces stay the same.
  - Day 62: the handbook's doctor check D10 recorded the output folder as an absolute path of the machine that
    built it; it records the repository path (`data/ai_platform_data/day_62`).
  - Day 68: release gate FV-01 needs every bug of the release to reproduce on 1.2.0-rc1 and to be fixed on 1.2.0.
    BF-15 (Day 61's self-test feeds latencies measured during its own run into its simulated production week, so
    it passes or fails with the load on the machine) had no test of its own: it counted as reproduced only when
    the Day 61 self-test happened to fail during the build, so a fast machine reported NO-GO 13/14. The regression
    suite has a new case, E68-61: Day 61's "no false pages" check with fixed busy-machine latencies (half the
    calls of every endpoint at twice its latency target). It fails on 1.2.0-rc1 and passes on 1.2.0, where fix
    FX-13 now also makes `profile_from_run` return the traffic profile Day 61's build recorded. The verdict is
    the same on every machine: GO, 14/14 gates, 16/16 bugs fixed.
  - Day 70: the knowledge-transfer list named the Day 66 deck by its first file name. The deck was renamed in its
    day folder (Emmanuvel Jose Day 66 Demo presentation.pptx), so handover check HO-02 failed and the submission
    read NOT READY. The list has the current name, and a renamed deck is still found when it is the only file of
    its type in its day folder.

## Known limitations (inherited from the days, not from the move)

- Machine-test scores (Day 50) time the candidate's code as it runs, so they drift by up to about a point with
  machine load. The scores and decision ids of Days 51-70 move with them, and Day 50's re-measurement check (V7) can
  fail on a busy machine (Days 64, 68 and 69 list this: IM-18 / IM-19, roadmap item R-03). Days 66 and 67 compare
  a live demo run with stored output and can report a mismatch for the same reason.
- Day 61's own self-test (`python ai_platform/ai_observability_system.py --selftest`, part of
  `python main.py selftest`) can fail one of its 23 checks on a busy machine: this is bug BF-15 of Day 68, which
  validates Day 61 with its recorded traffic profile instead. Run it again on a quiet machine.
- The reports record wall-clock measurements of the machine that built them (Days 18, 20, 32, 42, 44, 57-61 and
  64-68), so those figures differ from build to build. Day 42's gate "re-scoring at least 1.5x faster" sits close
  to its threshold (1.6-1.7x on a quiet machine) and fails when the machine is busy during the build; rebuild on
  a quiet machine.
- Day 24's speech-to-text simulator seeds itself with Python's `hash()`, which changes between processes, so its
  accuracy figures differ from run to run.
- Day 36's delivered sample was produced by an earlier version of the Day 36 code; it is kept as delivered because
  Days 39-45 read it.
