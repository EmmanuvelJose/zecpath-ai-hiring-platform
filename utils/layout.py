"""
layout.py

Where every Day 1-70 deliverable lives in this repository.

Days 1-70 were delivered in four block folders ("1 to 20 Days" ... "61 to 70 Days"), one folder per day with the
day's code, its JSON artefacts and its report side by side. This repository arranges the same code by pipeline
stage and keeps every day's data in its own folder under data/, grouped by the same stages:

    parsers/        Days 3, 6, 8-11     resume and JD parsing: sections, skills, experience, education
    ats_engine/     Days 3, 12-20       semantic matching, ATS scoring, ranking, fairness, API, testing, production ATS
    screening_ai/   Days 3, 21-32       eligibility, screening question bank, transcripts, intent, screening score
    interview_ai/   Days 3, 33-50       HR interview AI (Days 33-45), technical interview, behaviour, integrity,
                                        machine test
    scoring/        Days 3, 41, 51-54   unified score, cross-round aggregation, final recommendation, hiring reports
    ai_platform/    Days 55-70          governance, full-system simulation, stable release, API gateway, performance,
                                        observability, handbook, demo, releases, submission and handover
    utils/          Day 3 + shared      logging, configuration, this layout, the module runner
    data/<stage>_data/day_NN/           every day's datasets, schemas and generated reports, in the data folder of
                                        its stage (DATA_FOLDERS): parser_data, ats_engine_data, screening_ai_data,
                                        interview_ai_data, scoring_data, ai_platform_data

FILES maps each file to its day and to the path it had in the day folders. Tools that reason about days (the
Day 61 model registry, the Day 62 handbook, the Day 68 module sweep, the Day 69 package, the Day 70 handover)
read it to see the same files they saw in the day folders. Standard library only and imports nothing from this
project, so every module can load it.
"""

import os
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
BLOCKS = ("1 to 20 Days", "21 to 40 Days", "41 to 60 Days", "61 to 70 Days")
PACKAGES = ("parsers", "ats_engine", "screening_ai", "interview_ai", "scoring", "ai_platform", "utils")
DATA_FOLDERS = (   # (folder under data/, its days): a day's data sits with the stage its code belongs to
    ("parser_data", tuple(range(1, 12))),                   # Day 3 samples, Day 4 schemas, Days 6-11
    ("ats_engine_data", tuple(range(12, 21))),
    ("screening_ai_data", tuple(range(21, 33))),
    ("interview_ai_data", tuple(range(33, 41)) + tuple(range(42, 51))),
    ("scoring_data", (41, 51, 52, 53, 54)),
    ("ai_platform_data", tuple(range(55, 71))),
)
WORKSPACE_ENV = "ZECPATH_WORKSPACE"
DAY3 = "1 to 20 Days/Day 3/files/ai_recruitment_system/ai_recruitment_system"
DAY3B = "1 to 20 Days/Day 3/files/zecpath_ai__repository/zecpath_ai_repository"

FILES = (   # (day, path in the day folders - None for a file added in this repository, path in this repository)
    (3, DAY3 + "/ats_engine/__init__.py", "ats_engine/__init__.py"),
    (3, DAY3B + "/ats_engine/ats_analyzer.py", "ats_engine/ats_analyzer.py"),
    (3, DAY3 + "/ats_engine/matcher.py", "ats_engine/matcher.py"),
    (3, DAY3 + "/interview_ai/__init__.py", "interview_ai/__init__.py"),
    (3, DAY3B + "/interview_ai/interview_generator.py", "interview_ai/interview_generator.py"),
    (3, DAY3 + "/interview_ai/question_generator.py", "interview_ai/question_generator.py"),
    (3, DAY3 + "/main.py", "main.py"),
    (3, DAY3 + "/parsers/__init__.py", "parsers/__init__.py"),
    (3, DAY3 + "/parsers/jd_parser.py", "parsers/jd_parser.py"),
    (3, DAY3 + "/parsers/resume_parser.py", "parsers/resume_parser.py"),
    (3, DAY3 + "/scoring/__init__.py", "scoring/__init__.py"),
    (3, DAY3B + "/scoring/candidate_scorer.py", "scoring/candidate_scorer.py"),
    (3, DAY3 + "/scoring/scorer.py", "scoring/scorer.py"),
    (3, DAY3 + "/screening_ai/__init__.py", "screening_ai/__init__.py"),
    (3, DAY3B + "/screening_ai/candidate_screening.py", "screening_ai/candidate_screening.py"),
    (3, DAY3 + "/screening_ai/screener.py", "screening_ai/screener.py"),
    (3, DAY3 + "/tests/__init__.py", "tests/__init__.py"),
    (3, DAY3B + "/tests/test_ai_pipeline.py", "tests/test_ai_pipeline.py"),
    (3, DAY3 + "/tests/test_ats_matcher.py", "tests/test_ats_matcher.py"),
    (3, DAY3 + "/tests/test_resume_parser.py", "tests/test_resume_parser.py"),
    (3, DAY3 + "/tests/test_scorer.py", "tests/test_scorer.py"),
    (3, DAY3 + "/utils/__init__.py", "utils/__init__.py"),
    (3, DAY3 + "/utils/config.py", "utils/config.py"),
    (3, DAY3 + "/utils/logger.py", "utils/logger.py"),
    (3, DAY3B + "/data/sample_resume.json", "data/parser_data/day_03/sample_candidate_profile.json"),
    (3, DAY3 + "/data/sample_job_description.json", "data/parser_data/day_03/sample_job_description.json"),
    (3, DAY3 + "/data/sample_resume.json", "data/parser_data/day_03/sample_resume.json"),
    (3, DAY3 + "/data/sample_resume.txt", "data/parser_data/day_03/sample_resume.txt"),
    (4, "1 to 20 Days/Day 4/job_description_schema.json", "data/parser_data/day_04/job_description_schema.json"),
    (4, "1 to 20 Days/Day 4/resume_schema.json", "data/parser_data/day_04/resume_schema.json"),
    (6, "1 to 20 Days/Day 6/JobDescriptionParser.py", "parsers/job_description_parser.py"),
    (6, "1 to 20 Days/Day 6/SampleOutputExample1.json", "data/parser_data/day_06/sample_output_example_1.json"),
    (6, "1 to 20 Days/Day 6/SampleOutputExample2.json", "data/parser_data/day_06/sample_output_example_2.json"),
    (8, "1 to 20 Days/Day 8/eval_dataset.py", "parsers/eval_dataset.py"),
    (8, "1 to 20 Days/Day 8/resume_classifier.py", "parsers/resume_classifier.py"),
    (8, "1 to 20 Days/Day 8/accuracy_report.json", "data/parser_data/day_08/accuracy_report.json"),
    (8, None, "data/parser_data/day_08/sample_resume.txt"),
    (9, "1 to 20 Days/Day 9/skill_dictionary.py", "parsers/skill_dictionary.py"),
    (9, "1 to 20 Days/Day 9/skill_extraction_engine.py", "parsers/skill_extraction_engine.py"),
    (9, None, "data/parser_data/day_09/sample_resume_skills.txt"),
    (9, "1 to 20 Days/Day 9/structured_skill_output.json", "data/parser_data/day_09/structured_skill_output.json"),
    (10, "1 to 20 Days/Day 10/experience_engine.py", "parsers/experience_engine.py"),
    (10, "1 to 20 Days/Day 10/ExampleOutput.json", "data/parser_data/day_10/example_output.json"),
    (11, "1 to 20 Days/Day 11/education_certification_parser.py", "parsers/education_certification_parser.py"),
    (11, "1 to 20 Days/Day 11/Structured Academic Profile JSON Schema", "data/parser_data/day_11/structured_academic_profile_schema.json"),
    (12, "1 to 20 Days/Day 12/semantic_matching_engine.py", "ats_engine/semantic_matching_engine.py"),
    (12, "1 to 20 Days/Day 12/files/generate_figures.py", "ats_engine/semantic_matching_figures.py"),
    (12, "1 to 20 Days/Day 12/matching_accuracy_report.json", "data/ats_engine_data/day_12/matching_accuracy_report.json"),
    (13, "1 to 20 Days/Day 13/ats_scoring_engine.py", "ats_engine/ats_scoring_engine.py"),
    (14, "1 to 20 Days/Day 14/candidate_ranking_system.py", "ats_engine/candidate_ranking_system.py"),
    (15, "1 to 20 Days/Day 15/resume_fairness.py", "ats_engine/resume_fairness.py"),
    (16, "1 to 20 Days/Day 16/ats_api.py", "ats_engine/ats_api.py"),
    (17, "1 to 20 Days/Day 17/ats_testing.py", "ats_engine/ats_testing.py"),
    (18, "1 to 20 Days/Day 18/ats_engine_optimized.py", "ats_engine/ats_engine_optimized.py"),
    (18, "1 to 20 Days/Day 18/performance_report.json", "data/ats_engine_data/day_18/performance_report.json"),
    (19, "1 to 20 Days/Day 19/ats_documentation.py", "ats_engine/ats_documentation.py"),
    (19, "1 to 20 Days/Day 19/DEVELOPER_GUIDE.md", "data/ats_engine_data/day_19/DEVELOPER_GUIDE.md"),
    (19, "1 to 20 Days/Day 19/documentation_manifest.json", "data/ats_engine_data/day_19/documentation_manifest.json"),
    (20, "1 to 20 Days/Day 20/File 2/ATS_AI_System.py", "ats_engine/ATS_AI_System.py"),
    (20, "1 to 20 Days/Day 20/File 1/ats_production_system.py", "ats_engine/ats_production_system.py"),
    (20, "1 to 20 Days/Day 20/File 2/demo_candidates.csv", "data/ats_engine_data/day_20/ats_ai_system/demo_candidates.csv"),
    (20, "1 to 20 Days/Day 20/File 2/demo_jobs.csv", "data/ats_engine_data/day_20/ats_ai_system/demo_jobs.csv"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/confusion_matrix.png", "data/ats_engine_data/day_20/ats_ai_system/outputs/confusion_matrix.png"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/demo_candidates.csv", "data/ats_engine_data/day_20/ats_ai_system/outputs/demo_candidates.csv"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/demo_jobs.csv", "data/ats_engine_data/day_20/ats_ai_system/outputs/demo_jobs.csv"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/evaluation_report.json", "data/ats_engine_data/day_20/ats_ai_system/outputs/evaluation_report.json"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/precision_recall_at_5.png", "data/ats_engine_data/day_20/ats_ai_system/outputs/precision_recall_at_5.png"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/roc_curve.png", "data/ats_engine_data/day_20/ats_ai_system/outputs/roc_curve.png"),
    (20, "1 to 20 Days/Day 20/File 2/outputs/score_distribution.png", "data/ats_engine_data/day_20/ats_ai_system/outputs/score_distribution.png"),
    (20, "1 to 20 Days/Day 20/File 1/demo_datasets/README.md", "data/ats_engine_data/day_20/production_system/demo_datasets/README.md"),
    (20, "1 to 20 Days/Day 20/File 1/demo_datasets/ground_truth.csv", "data/ats_engine_data/day_20/production_system/demo_datasets/ground_truth.csv"),
    (20, "1 to 20 Days/Day 20/File 1/demo_datasets/job_descriptions.json", "data/ats_engine_data/day_20/production_system/demo_datasets/job_descriptions.json"),
    (20, "1 to 20 Days/Day 20/File 1/demo_datasets/resumes.json", "data/ats_engine_data/day_20/production_system/demo_datasets/resumes.json"),
    (20, "1 to 20 Days/Day 20/File 1/evaluation_report.json", "data/ats_engine_data/day_20/production_system/evaluation_report.json"),
    (21, "21 to 40 Days/Day 21/eligibility_engine.py", "screening_ai/eligibility_engine.py"),
    (21, "21 to 40 Days/Day 21/rule_config_example.json", "data/screening_ai_data/day_21/rule_config_example.json"),
    (22, "21 to 40 Days/Day 22/hr_screening_dataset.py", "screening_ai/hr_screening_dataset.py"),
    (22, "21 to 40 Days/Day 22/ai_conversation_objects.json", "data/screening_ai_data/day_22/ai_conversation_objects.json"),
    (22, "21 to 40 Days/Day 22/hr_question_dataset.json", "data/screening_ai_data/day_22/hr_question_dataset.json"),
    (22, "21 to 40 Days/Day 22/question_category_mapping.json", "data/screening_ai_data/day_22/question_category_mapping.json"),
    (23, "21 to 40 Days/Day 23/transcript_data_architecture.py", "screening_ai/transcript_data_architecture.py"),
    (23, "21 to 40 Days/Day 23/ai_screening_data_structure.json", "data/screening_ai_data/day_23/ai_screening_data_structure.json"),
    (23, "21 to 40 Days/Day 23/metadata_standards.json", "data/screening_ai_data/day_23/metadata_standards.json"),
    (23, "21 to 40 Days/Day 23/sample_ai_screening_record.json", "data/screening_ai_data/day_23/sample_ai_screening_record.json"),
    (23, "21 to 40 Days/Day 23/sample_voice_transcript.json", "data/screening_ai_data/day_23/sample_voice_transcript.json"),
    (23, "21 to 40 Days/Day 23/screening_interactions_schema.sql", "data/screening_ai_data/day_23/screening_interactions_schema.sql"),
    (23, "21 to 40 Days/Day 23/voice_transcript_schema.json", "data/screening_ai_data/day_23/voice_transcript_schema.json"),
    (24, "21 to 40 Days/Day 24/clean_transcript_processor.py", "screening_ai/clean_transcript_processor.py"),
    (24, "21 to 40 Days/Day 24/stt_accuracy_test_report.py", "screening_ai/stt_accuracy_test_report.py"),
    (24, "21 to 40 Days/Day 24/transcript_normalization_module.py", "screening_ai/transcript_normalization_module.py"),
    (24, "21 to 40 Days/Day 24/sample_cleaned_transcript.json", "data/screening_ai_data/day_24/sample_cleaned_transcript.json"),
    (24, "21 to 40 Days/Day 24/stt_accuracy_test_report.json", "data/screening_ai_data/day_24/stt_accuracy_test_report.json"),
    (25, "21 to 40 Days/Day 25/answer_understanding_engine.py", "screening_ai/answer_understanding_engine.py"),
    (25, "21 to 40 Days/Day 25/intent_classifier.py", "screening_ai/intent_classifier.py"),
    (25, "21 to 40 Days/Day 25/structured_answer_format.py", "screening_ai/structured_answer_format.py"),
    (25, "21 to 40 Days/Day 25/structured_answer_examples.json", "data/screening_ai_data/day_25/structured_answer_examples.json"),
    (25, "21 to 40 Days/Day 25/structured_answer_schema.json", "data/screening_ai_data/day_25/structured_answer_schema.json"),
    (26, "21 to 40 Days/Day 26/final_screening_score_object.py", "screening_ai/final_screening_score_object.py"),
    (26, "21 to 40 Days/Day 26/per_question_score_breakdown.py", "screening_ai/per_question_score_breakdown.py"),
    (26, "21 to 40 Days/Day 26/screening_scoring_engine.py", "screening_ai/screening_scoring_engine.py"),
    (26, "21 to 40 Days/Day 26/final_screening_score_sample.json", "data/screening_ai_data/day_26/final_screening_score_sample.json"),
    (26, "21 to 40 Days/Day 26/final_screening_score_schema.json", "data/screening_ai_data/day_26/final_screening_score_schema.json"),
    (26, "21 to 40 Days/Day 26/per_question_score_examples.json", "data/screening_ai_data/day_26/per_question_score_examples.json"),
    (26, "21 to 40 Days/Day 26/per_question_score_schema.json", "data/screening_ai_data/day_26/per_question_score_schema.json"),
    (27, "21 to 40 Days/Day 27/confidence_sentiment_analyzer.py", "screening_ai/confidence_sentiment_analyzer.py"),
    (27, "21 to 40 Days/Day 27/behavioral_indicators_report.json", "data/screening_ai_data/day_27/behavioral_indicators_report.json"),
    (28, "21 to 40 Days/Day 28/screening_report_builder.py", "screening_ai/screening_report_builder.py"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-004821.html", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-004821.html"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-004821.json", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-004821.json"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-004821.md", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-004821.md"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-004821.txt", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-004821.txt"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005102.html", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005102.html"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005102.json", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005102.json"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005102.md", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005102.md"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005102.txt", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005102.txt"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005377.html", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005377.html"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005377.json", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005377.json"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005377.md", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005377.md"),
    (28, "21 to 40 Days/Day 28/sample_screening_reports/screening_report_CAND-005377.txt", "data/screening_ai_data/day_28/sample_screening_reports/screening_report_CAND-005377.txt"),
    (28, "21 to 40 Days/Day 28/screening_report_schema.json", "data/screening_ai_data/day_28/screening_report_schema.json"),
    (29, "21 to 40 Days/Day 29/conversation_flow_engine.py", "screening_ai/conversation_flow_engine.py"),
    (29, "21 to 40 Days/Day 29/conversation_flow_config.json", "data/screening_ai_data/day_29/conversation_flow_config.json"),
    (29, "21 to 40 Days/Day 29/conversation_simulation_results.json", "data/screening_ai_data/day_29/conversation_simulation_results.json"),
    (30, "21 to 40 Days/Day 30/screening_optimization_suite.py", "screening_ai/screening_optimization_suite.py"),
    (30, "21 to 40 Days/Day 30/screening_test_report.json", "data/screening_ai_data/day_30/screening_test_report.json"),
    (31, "21 to 40 Days/Day 31/edge_case_failure_handling.py", "screening_ai/edge_case_failure_handling.py"),
    (31, "21 to 40 Days/Day 31/edge_case_test_report.json", "data/screening_ai_data/day_31/edge_case_test_report.json"),
    (32, "21 to 40 Days/Day 32/ai_screening_system.py", "screening_ai/ai_screening_system.py"),
    (32, "21 to 40 Days/Day 32/screening_evaluation_report.json", "data/screening_ai_data/day_32/screening_evaluation_report.json"),
    (32, "21 to 40 Days/Day 32/screening_live_demo_output.json", "data/screening_ai_data/day_32/screening_live_demo_output.json"),
    (33, "21 to 40 Days/Day 33/hr_interview_engine.py", "interview_ai/hr_interview_engine.py"),
    (33, "21 to 40 Days/Day 33/hr_interview_flow_demo.json", "data/interview_ai_data/day_33/hr_interview_flow_demo.json"),
    (33, "21 to 40 Days/Day 33/hr_interview_question_bank.json", "data/interview_ai_data/day_33/hr_interview_question_bank.json"),
    (34, "21 to 40 Days/Day 34/dynamic_followup_engine.py", "interview_ai/dynamic_followup_engine.py"),
    (34, "21 to 40 Days/Day 34/followup_engine_report.json", "data/interview_ai_data/day_34/followup_engine_report.json"),
    (35, "21 to 40 Days/Day 35/communication_scoring_model.py", "interview_ai/communication_scoring_model.py"),
    (35, "21 to 40 Days/Day 35/communication_score_samples.json", "data/interview_ai_data/day_35/communication_score_samples.json"),
    (36, "21 to 40 Days/Day 36/confidence_stress_analyzer.py", "interview_ai/confidence_stress_analyzer.py"),
    (36, "21 to 40 Days/Day 36/behavioral_signals_sample.json", "data/interview_ai_data/day_36/behavioral_signals_sample.json"),
    (37, "21 to 40 Days/Day 37/hr_interview_scoring_engine.py", "interview_ai/hr_interview_scoring_engine.py"),
    (37, "21 to 40 Days/Day 37/hr_score_reports.json", "data/interview_ai_data/day_37/hr_score_reports.json"),
    (38, "21 to 40 Days/Day 38/aptitude_logic_engine.py", "interview_ai/aptitude_logic_engine.py"),
    (38, "21 to 40 Days/Day 38/aptitude_reports.json", "data/interview_ai_data/day_38/aptitude_reports.json"),
    (39, "21 to 40 Days/Day 39/interview_summary_generator.py", "interview_ai/interview_summary_generator.py"),
    (39, "21 to 40 Days/Day 39/interview_summary_reports.json", "data/interview_ai_data/day_39/interview_summary_reports.json"),
    (40, "21 to 40 Days/Day 40/hr_interview_simulation.py", "interview_ai/hr_interview_simulation.py"),
    (40, "21 to 40 Days/Day 40/hr_interview_test_report.json", "data/interview_ai_data/day_40/hr_interview_test_report.json"),
    (41, "41 to 60 Days/Day 41/unified_scoring_engine.py", "scoring/unified_scoring_engine.py"),
    (41, "41 to 60 Days/Day 41/unified_score_reports.json", "data/scoring_data/day_41/unified_score_reports.json"),
    (42, "41 to 60 Days/Day 42/stable_hr_interview_aii.py", "interview_ai/stable_hr_interview_aii.py"),
    (42, "41 to 60 Days/Day 42/optimization_report.json", "data/interview_ai_data/day_42/optimization_report.json"),
    (43, "41 to 60 Days/Day 43/ethics_compliance_review.py", "interview_ai/ethics_compliance_review.py"),
    (43, "41 to 60 Days/Day 43/ethics_compliance_report.json", "data/interview_ai_data/day_43/ethics_compliance_report.json"),
    (44, "41 to 60 Days/Day 44/hr_interview_api.py", "interview_ai/hr_interview_api.py"),
    (44, "41 to 60 Days/Day 44/hr_interview_api_spec.json", "data/interview_ai_data/day_44/hr_interview_api_spec.json"),
    (45, "41 to 60 Days/Day 45/hr_interview_module.py", "interview_ai/hr_interview_module.py"),
    (45, "41 to 60 Days/Day 45/hr_interview_demo_handover.json", "data/interview_ai_data/day_45/hr_interview_demo_handover.json"),
    (46, "41 to 60 Days/Day 46/technical_interview_blueprint.py", "interview_ai/technical_interview_blueprint.py"),
    (46, "41 to 60 Days/Day 46/technical_interview_blueprint.json", "data/interview_ai_data/day_46/technical_interview_blueprint.json"),
    (47, "41 to 60 Days/Day 47/technical_scoring_engine.py", "interview_ai/technical_scoring_engine.py"),
    (47, "41 to 60 Days/Day 47/technical_evaluation_reports.json", "data/interview_ai_data/day_47/technical_evaluation_reports.json"),
    (48, "41 to 60 Days/Day 48/behavioral_analysis_framework.py", "interview_ai/behavioral_analysis_framework.py"),
    (48, "41 to 60 Days/Day 48/behavioral_signal_model.json", "data/interview_ai_data/day_48/behavioral_signal_model.json"),
    (49, "41 to 60 Days/Day 49/integrity_detection_engine.py", "interview_ai/integrity_detection_engine.py"),
    (49, "41 to 60 Days/Day 49/integrity_risk_model.json", "data/interview_ai_data/day_49/integrity_risk_model.json"),
    (50, "41 to 60 Days/Day 50/machine_test_engine.py", "interview_ai/machine_test_engine.py"),
    (50, "41 to 60 Days/Day 50/machine_test_scoring_model.json", "data/interview_ai_data/day_50/machine_test_scoring_model.json"),
    (51, "41 to 60 Days/Day 51/cross_round_aggregation_engine.py", "scoring/cross_round_aggregation_engine.py"),
    (51, "41 to 60 Days/Day 51/unified_candidate_scores.json", "data/scoring_data/day_51/unified_candidate_scores.json"),
    (52, "41 to 60 Days/Day 52/final_recommendation_engine.py", "scoring/final_recommendation_engine.py"),
    (52, "41 to 60 Days/Day 52/candidate_decisions.json", "data/scoring_data/day_52/candidate_decisions.json"),
    (53, "41 to 60 Days/Day 53/hiring_report_generator.py", "scoring/hiring_report_generator.py"),
    (53, "41 to 60 Days/Day 53/candidate_ai_profile_reports.json", "data/scoring_data/day_53/candidate_ai_profile_reports.json"),
    (54, "41 to 60 Days/Day 54/optimization_refinement_engine.py", "scoring/optimization_refinement_engine.py"),
    (54, "41 to 60 Days/Day 54/optimization_refinement_report.json", "data/scoring_data/day_54/optimization_refinement_report.json"),
    (54, "41 to 60 Days/Day 54/optimization_report.json", "data/scoring_data/day_54/optimization_report.json"),
    (55, "41 to 60 Days/Day 55/ai_governance_security.py", "ai_platform/ai_governance_security.py"),
    (55, "41 to 60 Days/Day 55/ai_governance_framework.json", "data/ai_platform_data/day_55/ai_governance_framework.json"),
    (56, "41 to 60 Days/Day 56/full_system_simulation.py", "ai_platform/full_system_simulation.py"),
    (56, "41 to 60 Days/Day 56/end_to_end_test_report.json", "data/ai_platform_data/day_56/end_to_end_test_report.json"),
    (57, "41 to 60 Days/Day 57/stable_ai_system.py", "ai_platform/stable_ai_system.py"),
    (57, "41 to 60 Days/Day 57/debugging_stabilization_report.json", "data/ai_platform_data/day_57/debugging_stabilization_report.json"),
    (58, "41 to 60 Days/Day 58/advanced_feature_proposal.py", "ai_platform/advanced_feature_proposal.py"),
    (58, "41 to 60 Days/Day 58/ai_roadmap_innovation_proposal.json", "data/ai_platform_data/day_58/ai_roadmap_innovation_proposal.json"),
    (59, "41 to 60 Days/Day 59/ai_integration_gateway.py", "ai_platform/ai_integration_gateway.py"),
    (59, "41 to 60 Days/Day 59/ai_api_integration_spec.json", "data/ai_platform_data/day_59/ai_api_integration_spec.json"),
    (60, "41 to 60 Days/Day 60/performance_scaling_engine.py", "ai_platform/performance_scaling_engine.py"),
    (60, "41 to 60 Days/Day 60/performance_benchmark_report.json", "data/ai_platform_data/day_60/performance_benchmark_report.json"),
    (61, "61 to 70 Days/61/ai_observability_system.py", "ai_platform/ai_observability_system.py"),
    (61, "61 to 70 Days/61/ai_observability_spec.json", "data/ai_platform_data/day_61/ai_observability_spec.json"),
    (62, "61 to 70 Days/62/zecpath_handbook_builder.py", "ai_platform/zecpath_handbook_builder.py"),
    (62, "61 to 70 Days/62/zecpath_technical_handbook.json", "data/ai_platform_data/day_62/zecpath_technical_handbook.json"),
    (63, "61 to 70 Days/63/demo_simulation_environment.py", "ai_platform/demo_simulation_environment.py"),
    (63, "61 to 70 Days/63/zecpath_demo_dataset.json", "data/ai_platform_data/day_63/zecpath_demo_dataset.json"),
    (64, "61 to 70 Days/64/internal_review_engine.py", "ai_platform/internal_review_engine.py"),
    (64, "61 to 70 Days/64/internal_review_action_plan.json", "data/ai_platform_data/day_64/internal_review_action_plan.json"),
    (65, "61 to 70 Days/65/production_ai_system.py", "ai_platform/production_ai_system.py"),
    (65, "61 to 70 Days/65/feature_enhancement_report.json", "data/ai_platform_data/day_65/feature_enhancement_report.json"),
    (66, "61 to 70 Days/66/demo_presentation_kit.py", "ai_platform/demo_presentation_kit.py"),
    (66, "61 to 70 Days/66/zecpath_demo_presentation.json", "data/ai_platform_data/day_66/zecpath_demo_presentation.json"),
    (67, "61 to 70 Days/67/mock_demo_day.py", "ai_platform/mock_demo_day.py"),
    (67, "61 to 70 Days/67/demo_feedback_readiness.json", "data/ai_platform_data/day_67/demo_feedback_readiness.json"),
    (68, "61 to 70 Days/68/release_ready_system.py", "ai_platform/release_ready_system.py"),
    (68, "61 to 70 Days/68/bug_fix_validation_report.json", "data/ai_platform_data/day_68/bug_fix_validation_report.json"),
    (69, "61 to 70 Days/69/final_submission_package.py", "ai_platform/final_submission_package.py"),
    (69, "61 to 70 Days/69/ai_internship_portfolio.json", "data/ai_platform_data/day_69/ai_internship_portfolio.json"),
    (70, "61 to 70 Days/70/final_demo_handover.py", "ai_platform/final_demo_handover.py"),
    (70, "61 to 70 Days/70/final_demo_handover.json", "data/ai_platform_data/day_70/final_demo_handover.json"),
)

_BY_PATH = {p: (d, legacy) for d, legacy, p in FILES}
_BY_LEGACY = {legacy: (d, p) for d, legacy, p in FILES if legacy}
_DATA_DAY = re.compile(r"^data/(?:\w+_data/)?day_(\d{2})(?:/|$)")   # also data/day_NN, as older reports wrote it
_LEGACY_DAY = re.compile(r"(?:^|/)(?:\d{1,2} to \d{1,2} Days/)?Day ?(\d{1,2})/|(?:^|/)61 to 70 Days/(\d{2})/")


def rel(path):
    """Repository-relative path with '/' separators. A path outside the repository keeps its absolute form."""
    s = os.fspath(path)
    if os.path.isabs(s):
        try:
            r = os.path.relpath(s, PROJECT_ROOT)
        except ValueError:                      # another drive on Windows
            return s.replace("\\", "/")
        if r == os.pardir or r.startswith(os.pardir + os.sep):
            return s.replace("\\", "/")
        s = r
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def abspath(rel_path):
    """Absolute path of a repository-relative path."""
    return os.path.join(PROJECT_ROOT, *rel_path.split("/"))


def data_folder(day):
    """The folder under data/ that holds a day's data: the one of its stage, e.g. 47 -> 'interview_ai_data'.
    A day after the listed ones belongs to the platform stage."""
    day = int(day)
    return next((name for name, days in DATA_FOLDERS if day in days), DATA_FOLDERS[-1][0])


def data_dir(day):
    """Absolute path of data/<stage>_data/day_NN: the data, schemas and generated reports of one day."""
    return os.path.join(DATA_DIR, data_folder(day), f"day_{int(day):02d}")


def day_of(path):
    """The day a file belongs to. Accepts a repository path (absolute or relative) or a day-folder path such as
    '41 to 60 Days/Day 51/a.py' or '61 to 70 Days/68/b.json'. None for files that belong to no day."""
    r = rel(path)
    if r in _BY_PATH:
        return _BY_PATH[r][0]
    m = _DATA_DAY.match(r)
    if m:
        return int(m.group(1))
    m = _LEGACY_DAY.search(r)
    if m:
        return int(m.group(1) or m.group(2))
    return None


def legacy_path(path):
    """Path a repository file had in the day folders, e.g. 'interview_ai/technical_scoring_engine.py' ->
    '41 to 60 Days/Day 47/technical_scoring_engine.py'. None for files added in this repository."""
    return _BY_PATH.get(rel(path), (None, None))[1]


def repo_path(legacy):
    """Repository-relative path of a day-folder file (the reverse of legacy_path); None if it was not carried over."""
    hit = _BY_LEGACY.get(legacy.replace("\\", "/"))
    return hit[1] if hit else None


def files(day=None, legacy_only=False):
    """(day, legacy path, repository path) rows in day order, optionally for one day and/or only the files that
    existed in the day folders."""
    return [f for f in FILES if (day is None or f[0] == day) and (f[1] is not None or not legacy_only)]


def modules(day=None):
    """Repository paths of the Python modules of one day (or of every day)."""
    return [p for d, _, p in files(day) if p.endswith(".py")]


def workspace_root():
    """The folder that holds the original day folders (the four blocks with the Word / PDF reports and the decks):
    $ZECPATH_WORKSPACE, else the folder this repository sits in. None when neither holds them."""
    for c in (os.environ.get(WORKSPACE_ENV), os.path.dirname(PROJECT_ROOT)):
        if c and sum(os.path.isdir(os.path.join(c, b)) for b in BLOCKS) >= 3:
            return os.path.abspath(c)
    return None


def check():
    """Problems with the layout: files listed in FILES but missing on disk, duplicate module names, data files
    outside the data folder of their day."""
    missing = [p for _, _, p in FILES if not os.path.isfile(abspath(p))]
    stems = [os.path.basename(p) for p in modules() if not p.endswith("__init__.py")]
    dups = sorted({s for s in stems if stems.count(s) > 1})
    misplaced = [p for d, _, p in FILES
                 if p.startswith("data/") and not p.startswith(f"data/{data_folder(d)}/day_{d:02d}/")]
    return {"files": len(FILES), "missing": missing, "duplicate_module_names": dups, "misplaced_data": misplaced}


if __name__ == "__main__":
    import json

    print(json.dumps(check(), indent=2))
