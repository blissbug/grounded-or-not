"""CLI judge selection without downloading models."""

import contextlib
import io
import unittest
from unittest.mock import patch

import checker
import nli_judge


class CliJudgeTests(unittest.TestCase):
    def test_nli_selection_uses_injected_judge(self):
        fake = lambda claim, evidence: ("unclear", "fake NLI")
        with patch.object(nli_judge, "make_judge", return_value=fake) as factory:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                result = checker.main([
                    "examples/policy.txt", "examples/supported_answer.txt",
                    "--judge", "nli-small",
                ])
        self.assertEqual(result, 0)
        factory.assert_called_once_with("nli-small")
        self.assertIn("fake NLI", output.getvalue())

    def test_model_load_error_is_reported(self):
        with patch.object(nli_judge, "make_judge", side_effect=RuntimeError("model unavailable")):
            with contextlib.redirect_stderr(io.StringIO()) as output:
                result = checker.main([
                    "examples/policy.txt", "examples/supported_answer.txt",
                    "--judge", "nli-base",
                ])
        self.assertEqual(result, 2)
        self.assertIn("model unavailable", output.getvalue())
