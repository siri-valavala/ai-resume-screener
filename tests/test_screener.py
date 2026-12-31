"""Unit tests for the resume screener (stdlib unittest only)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screener import (  # noqa: E402
    cosine_similarity,
    extract_skills,
    rank_resumes,
    screen_resume,
    text_similarity,
)

RESUME = (
    "Python developer skilled in machine learning, scikit-learn, pandas, "
    "SQL, Git and GitHub. Built NLP projects with Streamlit."
)
JOB = (
    "We need a Python engineer with machine learning, pandas, SQL, Docker "
    "and AWS experience. Git required."
)


class TestExtractSkills(unittest.TestCase):
    def test_finds_known_skills_and_aliases(self):
        skills = extract_skills("I use Python, sklearn and JS daily.")
        self.assertIn("Python", skills)
        self.assertIn("Scikit-learn", skills)
        self.assertIn("JavaScript", skills)

    def test_java_does_not_match_javascript(self):
        self.assertNotIn("Java", extract_skills("Expert in JavaScript only."))

    def test_no_skills(self):
        self.assertEqual(extract_skills("I enjoy long walks and cooking."), [])


class TestSimilarity(unittest.TestCase):
    def test_identical_texts_score_one(self):
        self.assertAlmostEqual(text_similarity(RESUME, RESUME), 1.0, places=6)

    def test_unrelated_texts_score_low(self):
        score = text_similarity(RESUME, "Gardening roses tulips soil watering sunshine")
        self.assertLess(score, 0.2)

    def test_cosine_empty_vector(self):
        self.assertEqual(cosine_similarity({}, {"python": 1.0}), 0.0)


class TestScreenResume(unittest.TestCase):
    def test_matched_and_missing_skills(self):
        result = screen_resume(RESUME, JOB)
        self.assertIn("Python", result["matched_skills"])
        self.assertIn("Machine Learning", result["matched_skills"])
        self.assertIn("Docker", result["missing_skills"])
        self.assertIn("AWS", result["missing_skills"])
        self.assertIn("Streamlit", result["extra_skills"])

    def test_score_in_range(self):
        result = screen_resume(RESUME, JOB)
        self.assertGreaterEqual(result["match_score"], 0)
        self.assertLessEqual(result["match_score"], 100)
        self.assertGreater(result["skill_coverage"], 0)
        self.assertLess(result["skill_coverage"], 1)

    def test_stronger_resume_scores_higher(self):
        weak = screen_resume("Python basics and HTML.", JOB)
        strong = screen_resume(RESUME, JOB)
        self.assertGreater(strong["match_score"], weak["match_score"])

    def test_empty_inputs_raise(self):
        with self.assertRaises(ValueError):
            screen_resume("", JOB)
        with self.assertRaises(ValueError):
            screen_resume(RESUME, "  ")

    def test_rank_resumes_orders_best_first(self):
        ranked = rank_resumes(
            {"Weak": "HTML and CSS only.", "Strong": RESUME}, JOB
        )
        self.assertEqual(ranked[0]["candidate"], "Strong")
        self.assertGreaterEqual(ranked[0]["match_score"], ranked[1]["match_score"])


if __name__ == "__main__":
    unittest.main()
