#!/usr/bin/env python3
"""Score a checker judge on the labelled evaluation set.

Usage:
    python evaluate.py --judge lexical [--split tune|heldout|all] [--misses]

Expected labels are binary: "supported" means the reference entails the claim,
"unsupported" means it does not. The checker can also answer "unclear", which
counts as an abstention: on unsupported claims it is safer than a wrong
"supported", but it is not a correct approval on supported claims.

Standard library only for the lexical judge.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import checker

DEFAULT_CASES = Path(__file__).resolve().parent / "eval" / "cases.json"
SPLITS = ("tune", "heldout", "all")
JUDGES = ("lexical", "nli-small", "nli-base")
VERDICTS = ("supported", "unclear", "unsupported")


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, str]]:
    """Read and validate the case file."""
    cases = json.loads(path.read_text(encoding="utf-8"))
    seen_ids: set[str] = set()
    for case in cases:
        missing = {
            "id",
            "category",
            "split",
            "reference",
            "claim",
            "expected",
        } - case.keys()
        if missing:
            raise ValueError(f"case is missing fields {sorted(missing)}: {case}")
        if case["id"] in seen_ids:
            raise ValueError(f"duplicate case id: {case['id']}")
        seen_ids.add(case["id"])
        if case["split"] not in ("tune", "heldout"):
            raise ValueError(f"bad split in {case['id']}: {case['split']}")
        if case["expected"] not in ("supported", "unsupported"):
            raise ValueError(f"bad expected label in {case['id']}")
        if len(checker.split_sentences(case["claim"])) != 1:
            raise ValueError(f"claim must be one sentence: {case['id']}")
    return cases


def load_judge(name: str, threshold: float | None = None) -> checker.Judge:
    """Return a judge callable by CLI name, importing NLI dependencies lazily."""
    if name == "lexical":
        return checker.check_support
    if name in ("nli-small", "nli-base"):
        import nli_judge

        chosen = (
            nli_judge.default_threshold(name) if threshold is None else threshold
        )
        return nli_judge.make_judge(name, threshold=chosen)
    raise ValueError(f"unknown judge: {name}")


def run_case(case: dict[str, str], judge: checker.Judge) -> dict[str, Any]:
    """Run one case and return the case fields plus the checker result."""
    results = checker.check_answer(case["reference"], case["claim"], judge=judge)
    if len(results) != 1:
        raise ValueError(f"expected one claim result for {case['id']}")
    result = results[0]
    return {
        **case,
        "verdict": result["verdict"],
        "evidence": result["evidence"],
        "explanation": result["explanation"],
    }


def empty_tally() -> dict[str, int]:
    return {
        "supported_cases": 0,
        "supported_approved": 0,
        "supported_unclear": 0,
        "supported_rejected": 0,
        "unsupported_cases": 0,
        "unsupported_wrongly_approved": 0,
        "unsupported_unclear": 0,
        "unsupported_rejected": 0,
    }


def tally(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count outcomes for supported and unsupported expected labels."""
    counts = empty_tally()
    for row in rows:
        expected = row["expected"]
        verdict = row["verdict"]
        if expected == "supported":
            counts["supported_cases"] += 1
            if verdict == "supported":
                counts["supported_approved"] += 1
            elif verdict == "unclear":
                counts["supported_unclear"] += 1
            else:
                counts["supported_rejected"] += 1
        else:
            counts["unsupported_cases"] += 1
            if verdict == "supported":
                counts["unsupported_wrongly_approved"] += 1
            elif verdict == "unclear":
                counts["unsupported_unclear"] += 1
            else:
                counts["unsupported_rejected"] += 1
    return counts


def summarize(
    rows: list[dict[str, Any]],
) -> list[tuple[str, dict[str, int]]]:
    """Per-category tallies in first-seen category order, then TOTAL."""
    categories: list[str] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        category = row["category"]
        if category not in by_category:
            categories.append(category)
            by_category[category] = []
        by_category[category].append(row)
    summary = [(category, tally(by_category[category])) for category in categories]
    summary.append(("TOTAL", tally(rows)))
    return summary


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{100.0 * numerator / denominator:.1f}%"


def format_report(
    rows: list[dict[str, Any]],
    judge_name: str,
    split_name: str,
) -> str:
    lines = [
        f"Judge: {judge_name} | Split: {split_name} | Cases: {len(rows)}",
        "",
        f"{'category':<20} {'supported ok/n':<18} "
        f"{'unsupported wrong / unclear / rejected (n)'}",
        "-" * 92,
    ]
    for category, counts in summarize(rows):
        supported = (
            f"{counts['supported_approved']}/{counts['supported_cases']}"
            if counts["supported_cases"]
            else "-"
        )
        if counts["unsupported_cases"]:
            unsupported = (
                f"{counts['unsupported_wrongly_approved']} / "
                f"{counts['unsupported_unclear']} / "
                f"{counts['unsupported_rejected']} "
                f"({counts['unsupported_cases']})"
            )
        else:
            unsupported = "-"
        lines.append(f"{category:<20} {supported:<18} {unsupported}")

    overall = tally(rows)
    lines.extend(
        [
            "",
            "Supported claims approved: "
            f"{overall['supported_approved']}/{overall['supported_cases']} "
            f"({_rate(overall['supported_approved'], overall['supported_cases'])}); "
            f"unclear: {overall['supported_unclear']}; "
            f"rejected: {overall['supported_rejected']}",
            "Unsupported claims wrongly approved: "
            f"{overall['unsupported_wrongly_approved']}/{overall['unsupported_cases']} "
            f"({_rate(overall['unsupported_wrongly_approved'], overall['unsupported_cases'])}); "
            f"unclear: {overall['unsupported_unclear']}; "
            f"rejected: {overall['unsupported_rejected']}",
        ]
    )
    return "\n".join(lines)


def format_misses(rows: list[dict[str, Any]]) -> str:
    misses = [row for row in rows if row["verdict"] != row["expected"]]
    if not misses:
        return "No misses."
    lines = [f"Misses ({len(misses)}):"]
    for row in misses:
        lines.append(
            f"  {row['id']} [{row['category']}/{row['split']}] "
            f"expected {row['expected']}, got {row['verdict']}"
        )
        lines.append(f"    claim: {row['claim']}")
        lines.append(f"    evidence: {row['evidence']}")
        lines.append(f"    explanation: {row['explanation']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge", choices=JUDGES, default="lexical")
    parser.add_argument("--split", choices=SPLITS, default="all")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="entailment threshold for NLI judges (default: tuned per model)",
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--misses", action="store_true", help="list non-matching cases")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
        judge = load_judge(args.judge, threshold=args.threshold)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as error:
        print(f"evaluate.py: error: {error}", file=sys.stderr)
        return 2

    if args.split != "all":
        cases = [case for case in cases if case["split"] == args.split]
    rows = [run_case(case, judge) for case in cases]
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    print(format_report(rows, args.judge, args.split))
    if args.misses:
        print()
        print(format_misses(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
