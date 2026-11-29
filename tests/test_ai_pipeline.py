import unittest

from parsers.resume_parser import parse_resume
from ats_engine.ats_analyzer import analyze_ats
from screening_ai.candidate_screening import screen_candidate
from interview_ai.interview_generator import generate_questions
from scoring.candidate_scorer import calculate_final_score

class TestAIPipeline(unittest.TestCase):

    def setUp(self):
        self.candidate = parse_resume({
            "name": "Test Candidate",
            "skills": ["Python", "SQL"],
            "experience_years": 2,
            "education": "B.Tech Computer Science",
            "summary": "Python developer with SQL experience",
        })

    def test_resume_parser(self):
        self.assertEqual(self.candidate["name"], "Test Candidate")
        self.assertEqual(self.candidate["experience_years"], 2.0)

    def test_ats_matching(self):
        result = analyze_ats(self.candidate, ["Python", "SQL", "Java"])
        self.assertEqual(result["matched_keywords"], ["Python", "SQL"])
        self.assertEqual(result["score"], 66.67)

    def test_screening(self):
        result = screen_candidate(self.candidate, minimum_experience=1, ats_score=80)
        self.assertTrue(result["selected"])

    def test_interview_generation(self):
        questions = generate_questions("Data Scientist", ["Python", "SQL"], 4)
        self.assertEqual(len(questions), 4)

    def test_final_score_range(self):
        score = calculate_final_score(80, 2)
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)

if __name__ == "__main__":
    unittest.main()
