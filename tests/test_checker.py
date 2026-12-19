"""Tests for the groundedness checker.

Run from the repository root with:

    python -m unittest
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import checker

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def load_example(name: str) -> str:
    return (EXAMPLES / name).read_text(encoding="utf-8")


class SentenceSplittingTests(unittest.TestCase):
    def test_splits_on_sentence_endings(self) -> None:
        self.assertEqual(
            checker.split_sentences("One. Two! Three?"),
            ["One.", "Two!", "Three?"],
        )

    def test_does_not_split_decimals(self) -> None:
        text = "Express shipping costs $12.99 total."
        self.assertEqual(checker.split_sentences(text), [text])

    def test_does_not_split_times(self) -> None:
        text = "Contact support between 9 a.m. and 5 p.m. on weekdays."
        self.assertEqual(checker.split_sentences(text), [text])

    def test_does_not_split_common_abbreviations(self) -> None:
        text = "Dr. Smith pays by card, e.g. a credit card."
        self.assertEqual(checker.split_sentences(text), [text])

    def test_handles_bullets_and_blank_lines(self) -> None:
        text = "\n- First claim.\n- Second claim.\n\n"
        self.assertEqual(
            checker.split_sentences(text),
            ["First claim.", "Second claim."],
        )

    def test_empty_text_has_no_sentences(self) -> None:
        self.assertEqual(checker.split_sentences(" \n\n"), [])


class TokenizationTests(unittest.TestCase):
    def test_expands_contractions_and_keeps_numbers(self) -> None:
        self.assertEqual(
            checker.tokenize("Don't return $12.99 items at 9 a.m."),
            ["do", "not", "return", "12.99", "items", "at", "9", "a", "m"],
        )

    def test_matches_plural_and_verb_forms(self) -> None:
        result = checker.check_claim(
            "You cannot return gift cards.",
            ["Gift cards cannot be returned or exchanged and never expire."],
        )
        self.assertEqual(result["verdict"], "supported")

    def test_matches_spelling_variant_of_plural(self) -> None:
        result = checker.check_claim(
            "Deliveries take 5 business days.",
            ["Delivery takes 5 business days."],
        )
        self.assertEqual(result["verdict"], "supported")


class SupportRuleTests(unittest.TestCase):
    def test_within_is_not_after(self) -> None:
        reference = "Refunds are processed within 30 days."
        result = checker.check_claim("Refunds are processed after 30 days.", [reference])
        self.assertEqual(result["verdict"], "unsupported")
        self.assertEqual(result["evidence"], reference)
        self.assertIn("after", result["explanation"])

    def test_changed_number_is_rejected(self) -> None:
        reference = "Refunds are processed within 30 days."
        result = checker.check_claim("Refunds are processed within 60 days.", [reference])
        self.assertEqual(result["verdict"], "unsupported")
        self.assertEqual(result["evidence"], reference)
        self.assertIn("60", result["explanation"])
        self.assertIn("30", result["explanation"])

    def test_changed_price_is_rejected(self) -> None:
        reference = "Express shipping is available for $12.99."
        result = checker.check_claim(
            "Express shipping is available for $19.99.", [reference]
        )
        self.assertEqual(result["verdict"], "unsupported")
        self.assertIn("19.99", result["explanation"])
        self.assertIn("12.99", result["explanation"])

    def test_dropped_negation_is_rejected(self) -> None:
        reference = "Shipping costs are not refunded."
        result = checker.check_claim("Shipping costs are refunded.", [reference])
        self.assertEqual(result["verdict"], "unsupported")
        self.assertEqual(result["evidence"], reference)
        self.assertIn("negated", result["explanation"])

    def test_added_negation_is_rejected(self) -> None:
        reference = "Shipping costs are refunded."
        result = checker.check_claim("Shipping costs are not refunded.", [reference])
        self.assertEqual(result["verdict"], "unsupported")
        self.assertIn("negated", result["explanation"])

    def test_matching_contracted_negation_is_supported(self) -> None:
        reference = "Gift cards cannot be returned."
        result = checker.check_claim("Gift cards can't be returned.", [reference])
        self.assertEqual(result["verdict"], "supported")

    def test_off_topic_claim_has_no_evidence(self) -> None:
        reference = "Returns are accepted within 30 days."
        result = checker.check_claim("The warehouse is in Texas.", [reference])
        self.assertEqual(result["verdict"], "unsupported")
        self.assertIsNone(result["evidence"])
        self.assertIn("No reference sentence", result["explanation"])

    def test_content_free_fragments_are_unsupported(self) -> None:
        reference = "Returns are accepted within 30 days. Shipping costs are not refunded."
        for fragment in ("It is what it is.", "Not.", "30"):
            with self.subTest(fragment=fragment):
                result = checker.check_claim(fragment, checker.split_sentences(reference))
                self.assertEqual(result["verdict"], "unsupported")
                self.assertIsNone(result["evidence"])
                self.assertIn("no checkable content words", result["explanation"])

    def test_retrieval_prefers_the_most_relevant_sentence(self) -> None:
        reference = [
            "Shipping costs are not refunded.",
            "Shipping costs are calculated at checkout.",
        ]
        result = checker.check_claim("Shipping costs are refunded.", reference)
        self.assertEqual(result["evidence"], reference[0])


class KnownLimitationTests(unittest.TestCase):
    """These lock in behavior the README calls out as imperfect."""

    def test_valid_paraphrase_is_a_known_false_negative(self) -> None:
        reference = "Standard shipping takes 3 to 5 business days."
        result = checker.check_claim(
            "Standard delivery takes 3 to 5 business days.", [reference]
        )
        self.assertEqual(result["verdict"], "unsupported")
        self.assertIn("delivery", result["explanation"])

    def test_multi_part_claim_is_a_known_false_negative(self) -> None:
        reference = [
            "Returns are accepted within 30 days of delivery.",
            "Shipping costs are not refunded.",
        ]
        result = checker.check_claim(
            "Returns are accepted within 30 days of delivery and shipping "
            "costs are not refunded.",
            reference,
        )
        self.assertEqual(result["verdict"], "unsupported")
        self.assertIn(result["evidence"], reference)
        self.assertIn("shipping", result["explanation"])

    def test_dropped_condition_is_a_known_false_positive(self) -> None:
        reference = "Orders over $75 qualify for free standard shipping."
        result = checker.check_claim(
            "Orders qualify for free standard shipping.", [reference]
        )
        self.assertEqual(result["verdict"], "supported")


class ExampleCaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = load_example("policy.txt")
        self.sentences = checker.split_sentences(self.reference)

    def test_supported_example_is_fully_supported(self) -> None:
        results = checker.check_answer(
            self.reference, load_example("supported_answer.txt")
        )
        self.assertEqual(len(results), 6)
        self.assertEqual([result["verdict"] for result in results], ["supported"] * 6)
        for result in results:
            self.assertIn(result["evidence"], self.sentences)

    def test_unsupported_example_is_fully_unsupported(self) -> None:
        results = checker.check_answer(
            self.reference, load_example("unsupported_answer.txt")
        )
        self.assertEqual(len(results), 4)
        self.assertEqual(
            [result["verdict"] for result in results], ["unsupported"] * 4
        )
        self.assertIn("after", results[0]["explanation"])
        self.assertIn("10", results[1]["explanation"])
        self.assertIn("5", results[1]["explanation"])
        self.assertIn("negated", results[2]["explanation"])

    def test_mixed_example_has_three_supported_claims(self) -> None:
        results = checker.check_answer(self.reference, load_example("mixed_answer.txt"))
        self.assertEqual(
            [result["verdict"] for result in results],
            ["supported", "unsupported", "unsupported", "supported", "supported"],
        )
        self.assertIn("negated", results[1]["explanation"])
        self.assertEqual(
            results[2]["evidence"],
            "Orders over $75 qualify for free standard shipping.",
        )
        self.assertIn("50", results[2]["explanation"])
        self.assertIn("75", results[2]["explanation"])
        for result in results:
            if result["evidence"] is not None:
                self.assertIn(result["evidence"], self.sentences)

    def test_empty_answer_has_no_results(self) -> None:
        self.assertEqual(checker.check_answer(self.reference, "\n"), [])


class CliTests(unittest.TestCase):
    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "checker.py"), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def test_cli_prints_readable_json(self) -> None:
        completed = self.run_cli(
            str(EXAMPLES / "policy.txt"),
            str(EXAMPLES / "mixed_answer.txt"),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        results = json.loads(completed.stdout)
        self.assertEqual(len(results), 5)
        self.assertEqual(
            set(results[0]), {"claim", "verdict", "evidence", "explanation"}
        )
        self.assertEqual(results[0]["verdict"], "supported")
        self.assertEqual(results[1]["verdict"], "unsupported")

    def test_cli_reports_missing_file(self) -> None:
        completed = self.run_cli(
            str(EXAMPLES / "policy.txt"),
            str(EXAMPLES / "does-not-exist.txt"),
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("error", completed.stderr.lower())


if __name__ == "__main__":
    unittest.main()
