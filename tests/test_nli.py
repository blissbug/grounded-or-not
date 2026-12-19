"""Tests for the optional NLI judge using a fake scorer (no model download)."""

from __future__ import annotations

import unittest

import checker
import nli_judge

REFERENCE = "Orders over $75 qualify for free standard shipping."
CLAIM = "Orders over $75 qualify for free standard shipping."


def make_scorer(entailment: float, neutral: float, contradiction: float):
    calls: list[tuple[str, str]] = []
    probabilities = {
        "entailment": entailment,
        "neutral": neutral,
        "contradiction": contradiction,
    }

    def scorer(claim: str, evidence: str) -> dict[str, float]:
        calls.append((claim, evidence))
        return probabilities

    return scorer, calls


class LabelMapTests(unittest.TestCase):
    def test_reads_both_model_label_orders(self) -> None:
        small = nli_judge.normalise_label_map(
            {0: "contradiction", 1: "entailment", 2: "neutral"}
        )
        base = nli_judge.normalise_label_map(
            {0: "entailment", 1: "neutral", 2: "contradiction"}
        )
        self.assertEqual(
            small, {0: "contradiction", 1: "entailment", 2: "neutral"}
        )
        self.assertEqual(
            base, {0: "entailment", 1: "neutral", 2: "contradiction"}
        )

    def test_rejects_unknown_or_incomplete_label_maps(self) -> None:
        with self.assertRaises(ValueError):
            nli_judge.normalise_label_map({0: "entailment", 1: "neutral", 2: "other"})
        with self.assertRaises(ValueError):
            nli_judge.normalise_label_map({0: "entailment", 1: "neutral"})

    def test_model_revisions_are_pinned(self) -> None:
        self.assertEqual(
            set(nli_judge.MODELS), {"nli-small", "nli-base"}
        )
        for spec in nli_judge.MODELS.values():
            self.assertEqual(len(spec["revision"]), 40)
            self.assertTrue(all(char in "0123456789abcdef" for char in spec["revision"]))


class FakeScorerJudgeTests(unittest.TestCase):
    def test_confident_entailment_is_supported(self) -> None:
        scorer, calls = make_scorer(0.92, 0.06, 0.02)
        judge = nli_judge.make_judge("nli-small", threshold=0.6, scorer=scorer)
        verdict, explanation = judge(CLAIM, REFERENCE)
        self.assertEqual(verdict, "supported")
        self.assertIn("entailment 0.92", explanation)
        self.assertIn("threshold 0.60", explanation)
        self.assertIn("not a proof of entailment", explanation)
        self.assertEqual(calls, [(CLAIM, REFERENCE)])

    def test_entailment_at_threshold_is_supported(self) -> None:
        scorer, _ = make_scorer(0.6, 0.3, 0.1)
        judge = nli_judge.make_judge("nli-small", threshold=0.6, scorer=scorer)
        self.assertEqual(judge(CLAIM, REFERENCE)[0], "supported")

    def test_weak_entailment_is_unclear(self) -> None:
        scorer, _ = make_scorer(0.45, 0.40, 0.15)
        judge = nli_judge.make_judge("nli-small", threshold=0.6, scorer=scorer)
        verdict, explanation = judge(CLAIM, REFERENCE)
        self.assertEqual(verdict, "unclear")
        self.assertIn("weak entailment", explanation)
        self.assertIn("0.45", explanation)

    def test_neutral_is_unclear_even_with_high_entailment(self) -> None:
        scorer, _ = make_scorer(0.40, 0.55, 0.05)
        judge = nli_judge.make_judge("nli-small", threshold=0.3, scorer=scorer)
        verdict, explanation = judge(CLAIM, REFERENCE)
        self.assertEqual(verdict, "unclear")
        self.assertIn("neutral", explanation)

    def test_contradiction_is_unsupported(self) -> None:
        scorer, _ = make_scorer(0.10, 0.10, 0.80)
        judge = nli_judge.make_judge("nli-small", threshold=0.5, scorer=scorer)
        verdict, explanation = judge(CLAIM, REFERENCE)
        self.assertEqual(verdict, "unsupported")
        self.assertIn("contradiction", explanation)
        self.assertIn("0.80", explanation)

    def test_number_guard_short_circuits_before_the_scorer(self) -> None:
        scorer, calls = make_scorer(0.99, 0.005, 0.005)
        judge = nli_judge.make_judge("nli-small", threshold=0.5, scorer=scorer)
        verdict, explanation = judge(
            "Orders over $70 qualify for free standard shipping.",
            "Orders over $75 qualify for free standard shipping.",
        )
        self.assertEqual(verdict, "unsupported")
        self.assertIn("deterministic checks", explanation)
        self.assertIn("70", explanation)
        self.assertEqual(calls, [])

    def test_polarity_guard_short_circuits_before_the_scorer(self) -> None:
        scorer, calls = make_scorer(0.99, 0.005, 0.005)
        judge = nli_judge.make_judge("nli-small", threshold=0.5, scorer=scorer)
        verdict, explanation = judge(
            "Gift cards can be returned.", "Gift cards cannot be returned."
        )
        self.assertEqual(verdict, "unsupported")
        self.assertIn("negated", explanation)
        self.assertEqual(calls, [])

    def test_judge_plugs_into_check_answer(self) -> None:
        scorer, calls = make_scorer(0.9, 0.08, 0.02)
        judge = nli_judge.make_judge("nli-small", threshold=0.5, scorer=scorer)
        results = checker.check_answer(REFERENCE, CLAIM, judge=judge)
        self.assertEqual(len(calls), 1)
        self.assertEqual(results[0]["verdict"], "supported")
        self.assertEqual(results[0]["evidence"], REFERENCE)

    def test_invalid_threshold_and_model_are_rejected(self) -> None:
        scorer, _ = make_scorer(0.9, 0.05, 0.05)
        with self.assertRaises(ValueError):
            nli_judge.make_judge("nli-small", threshold=1.5, scorer=scorer)
        with self.assertRaises(ValueError):
            nli_judge.load_scorer("not-a-model")

    def test_default_thresholds_are_per_model(self) -> None:
        self.assertEqual(nli_judge.default_threshold("nli-small"), 0.80)
        self.assertEqual(nli_judge.default_threshold("nli-base"), 0.85)
        scorer, _ = make_scorer(0.82, 0.10, 0.08)
        small = nli_judge.make_judge("nli-small", scorer=scorer)
        base = nli_judge.make_judge("nli-base", scorer=scorer)
        self.assertEqual(small(CLAIM, REFERENCE)[0], "supported")
        self.assertEqual(base(CLAIM, REFERENCE)[0], "unclear")
        with self.assertRaises(ValueError):
            nli_judge.default_threshold("not-a-model")


if __name__ == "__main__":
    unittest.main()
