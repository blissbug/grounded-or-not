"""Human-labelled challenge cases; report baseline mistakes without hiding them."""

import json
import unittest
from pathlib import Path

import checker


CASES = json.loads((Path(__file__).resolve().parents[1] / "eval_cases.json").read_text(encoding="utf-8"))


class EvaluationTests(unittest.TestCase):
    def test_cases_are_well_formed(self):
        self.assertEqual(sum(len(case["expected"]) for case in CASES), 10)
        for case in CASES:
            with self.subTest(case=case["case"]):
                self.assertEqual(len(checker.split_sentences(case["answer"])), len(case["expected"]))
                self.assertTrue(set(case["expected"]) <= {"supported", "unsupported"})

    def test_baseline_results_are_recorded(self):
        observed = [
            (case["case"], [result["verdict"] for result in checker.check_answer(case["reference"], case["answer"])])
            for case in CASES
        ]
        self.assertEqual(observed, [
            ("Exact support", ["supported"]),
            ("Paraphrase", ["unsupported"]),
            ("Added detail", ["unsupported"]),
            ("Changed number", ["unsupported"]),
            ("Negation", ["unsupported"]),
            ("Missing condition", ["supported"]),
            ("Mixed answer", ["supported", "unsupported"]),
            ("Rule and exception", ["unsupported"]),
            ("Dropped nonnumeric condition", ["supported"]),
        ])

    def test_false_support_count(self):
        pairs = [
            (expected, result["verdict"])
            for case in CASES
            for expected, result in zip(
                case["expected"], checker.check_answer(case["reference"], case["answer"])
            )
        ]
        self.assertEqual(sum(expected == "unsupported" and actual == "supported" for expected, actual in pairs), 2)


if __name__ == "__main__":
    unittest.main()
