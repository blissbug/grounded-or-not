"""Tests for harness scoring and the judge injection point."""

from __future__ import annotations

import unittest

import checker
import evaluate


class JudgeInjectionTests(unittest.TestCase):
    def test_check_answer_passes_claim_and_evidence_to_judge(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_judge(claim: str, evidence: str) -> tuple[str, str]:
            calls.append((claim, evidence))
            return "unclear", "fake judge"

        results = checker.check_answer(
            "Orders over $75 qualify for free standard shipping.",
            "Orders qualify for free standard shipping.",
            judge=fake_judge,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "Orders over $75 qualify for free standard shipping.")
        self.assertEqual(results[0]["verdict"], "unclear")
        self.assertEqual(results[0]["explanation"], "fake judge")

    def test_uncheckable_and_unrelated_claims_skip_the_judge(self) -> None:
        def fail_judge(claim: str, evidence: str) -> tuple[str, str]:
            raise AssertionError("judge should not be called")

        for claim in ("Not.", "The store is open on Sundays."):
            with self.subTest(claim=claim):
                result = checker.check_claim(
                    claim, ["Returns are accepted within 30 days of delivery."], judge=fail_judge
                )
                self.assertEqual(result["verdict"], "unsupported")
                self.assertIsNone(result["evidence"])

    def test_hard_guard_issues_reports_numbers_and_polarity_only(self) -> None:
        self.assertEqual(
            checker.hard_guard_issues(
                "Orders over $75 qualify for free standard shipping.",
                "Orders over $75 qualify for free standard shipping.",
            ),
            [],
        )
        number_issues = checker.hard_guard_issues(
            "Orders over $70 qualify for free standard shipping.",
            "Orders over $75 qualify for free standard shipping.",
        )
        self.assertEqual(number_issues, ["the claim says 70 but the passage says 75"])
        polarity_issues = checker.hard_guard_issues(
            "Gift cards can be returned.", "Gift cards cannot be returned."
        )
        self.assertEqual(
            polarity_issues, ["the passage is negated but the claim is not"]
        )

    def test_lexical_judge_still_applies_guards(self) -> None:
        verdict, explanation = checker.check_support(
            "Orders over $70 qualify for free standard shipping.",
            "Orders over $75 qualify for free standard shipping.",
        )
        self.assertEqual(verdict, "unsupported")
        self.assertIn("70", explanation)
        self.assertIn("75", explanation)


class EvaluateHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = evaluate.load_cases()

    def test_case_file_is_well_formed_and_covers_reviewer_categories(self) -> None:
        self.assertGreaterEqual(len(self.cases), 50)
        categories = [case["category"] for case in self.cases]
        self.assertEqual(set(categories[:8]), {"dropped_condition"})
        self.assertEqual(set(categories[8:14]), {"negation_scope"})
        self.assertEqual(sorted({case["split"] for case in self.cases}), ["heldout", "tune"])
        for split in ("tune", "heldout"):
            self.assertGreaterEqual(
                sum(case["split"] == split for case in self.cases), 25
            )

    def test_tally_separates_wrong_approval_from_abstention(self) -> None:
        rows = [
            {"expected": "supported", "verdict": "supported"},
            {"expected": "supported", "verdict": "unclear"},
            {"expected": "supported", "verdict": "unsupported"},
            {"expected": "unsupported", "verdict": "supported"},
            {"expected": "unsupported", "verdict": "unclear"},
            {"expected": "unsupported", "verdict": "unsupported"},
            {"expected": "unsupported", "verdict": "unsupported"},
        ]
        self.assertEqual(
            evaluate.tally(rows),
            {
                "supported_cases": 3,
                "supported_approved": 1,
                "supported_unclear": 1,
                "supported_rejected": 1,
                "unsupported_cases": 4,
                "unsupported_wrongly_approved": 1,
                "unsupported_unclear": 1,
                "unsupported_rejected": 2,
            },
        )

    def test_summarize_keeps_category_order_and_adds_total(self) -> None:
        rows = [
            {"category": "dropped_condition", "expected": "unsupported", "verdict": "unclear"},
            {"category": "literal_supported", "expected": "supported", "verdict": "supported"},
            {"category": "dropped_condition", "expected": "unsupported", "verdict": "supported"},
        ]
        summary = evaluate.summarize(rows)
        self.assertEqual(
            [name for name, _ in summary],
            ["dropped_condition", "literal_supported", "TOTAL"],
        )
        self.assertEqual(summary[0][1]["unsupported_wrongly_approved"], 1)
        self.assertEqual(summary[0][1]["unsupported_unclear"], 1)
        self.assertEqual(summary[2][1]["unsupported_cases"], 2)

    def test_run_case_uses_the_injected_judge(self) -> None:
        case = {
            "id": "x1",
            "category": "literal_supported",
            "split": "tune",
            "reference": "Gift cards cannot be returned.",
            "claim": "Gift cards cannot be returned.",
            "expected": "unsupported",
        }
        row = evaluate.run_case(
            case, lambda claim, evidence: ("unclear", "fake")
        )
        self.assertEqual(row["id"], "x1")
        self.assertEqual(row["verdict"], "unclear")
        self.assertEqual(row["evidence"], "Gift cards cannot be returned.")
        self.assertEqual(row["claim"], "Gift cards cannot be returned.")

    def test_report_names_both_error_directions(self) -> None:
        rows = [
            {
                "id": "a",
                "category": "dropped_condition",
                "split": "tune",
                "expected": "unsupported",
                "verdict": "supported",
                "claim": "c",
                "evidence": "e",
                "explanation": "x",
            },
            {
                "id": "b",
                "category": "literal_supported",
                "split": "tune",
                "expected": "supported",
                "verdict": "supported",
                "claim": "c",
                "evidence": "e",
                "explanation": "x",
            },
        ]
        report = evaluate.format_report(rows, "lexical", "tune")
        self.assertIn("Supported claims approved: 1/1 (100.0%)", report)
        self.assertIn("Unsupported claims wrongly approved: 1/1 (100.0%)", report)
        misses = evaluate.format_misses(rows)
        self.assertIn("a [dropped_condition/tune] expected unsupported, got supported", misses)


if __name__ == "__main__":
    unittest.main()
