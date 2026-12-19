#!/usr/bin/env python3
"""Grounded or not: a small deterministic groundedness checker.

Usage:
    python checker.py REFERENCE.txt ANSWER.txt

Both documents are split into sentences. For every claim in the answer, the
checker retrieves the single reference sentence with the most content-word
overlap and then applies three conservative checks: content coverage, number
agreement, and negation polarity.

Each claim gets one of three verdicts:
    supported    - every check passes and the passage has no number the claim
                   leaves out. This means "passed lexical checks", not
                   "entailment was proven".
    unclear      - the wording matches, but the passage contains a number or
                   condition cue the claim omits; it may have dropped a condition.
    unsupported  - a check failed (changed number, polarity mismatch, missing
                   wording, or no shared wording at all).

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from pathlib import Path

SUPPORTED = "supported"
UNCLEAR = "unclear"
UNSUPPORTED = "unsupported"

# A judge inspects one (claim, evidence sentence) pair and returns a verdict
# and explanation. The default is the lexical check_support; an NLI judge can
# be passed instead without changing retrieval or the result format.
Judge = Callable[[str, str], tuple[str, str]]

# Function words that carry no factual content in policy-style prose.
# Numbers, negation cues, and relation words (within/after/over/...) are
# deliberately absent, so they must be matched by the passage.
STOPWORDS = frozenset(
    """
    a an the
    i me my mine we us our ours you your yours he him his she her hers
    it its they them their theirs this that these those
    who whom whose which what when where why how whether
    am is are was were be been being
    have has had having do does did done
    of in on at for from with to into onto about as per via upon
    than then there here also just very please because so
    """.split()
)

# Negation is checked as a polarity flag, not as ordinary content.
NEGATION_CUES = frozenset(
    "not no never none nothing nobody nowhere neither nor without non "
    "hardly barely seldom rarely".split()
)

# Explicit condition cues are only a warning, not a parser: an omitted cue
# may belong to an unrelated clause, and conditions can be expressed otherwise.
CONDITION_CUES = frozenset("if when unless only after before weekdays".split())

# Sentence splitting protects these common abbreviations from false breaks.
_ABBREVIATIONS = frozenset("a.m p.m etc e.g i.e vs dr no".split())

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+|%")
_SENTENCE_END = re.compile(r"[.!?]+")
_ABBREVIATION_AT_END = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*)\.$")
_LIST_MARKER = re.compile(r"^(?:[-*\u2022]|\d+[.)]|#+)\s*")
_CLOSERS = "\"')]}\u201d\u2019"

# Three n't forms are irregular; every other n't form splits as word + "n't".
_IRREGULAR_CONTRACTIONS = re.compile(r"\b(?:cannot|can't|won't)\b", re.IGNORECASE)
_IRREGULAR_MAP = {"cannot": "can not", "can't": "can not", "won't": "will not"}
_NEGATED_CONTRACTION = re.compile(r"\b([a-z]+)n't\b", re.IGNORECASE)
_AUX_CONTRACTIONS = (
    (re.compile(r"\b(\w+)'re\b", re.IGNORECASE), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b", re.IGNORECASE), r"\1 will"),
    (re.compile(r"\b(\w+)'d\b", re.IGNORECASE), r"\1 would"),
    (re.compile(r"\b(\w+)'m\b", re.IGNORECASE), r"\1 am"),
    (re.compile(r"\b(\w+)'s\b", re.IGNORECASE), r"\1"),
)


def _normalize(text: str) -> str:
    """Normalize typography and contractions before tokenization."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _IRREGULAR_CONTRACTIONS.sub(
        lambda match: _IRREGULAR_MAP[match.group(0).lower()], text
    )
    text = _NEGATED_CONTRACTION.sub(r"\1 not", text)
    for pattern, replacement in _AUX_CONTRACTIONS:
        text = pattern.sub(replacement, text)
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Return lowercase word, number, and percent tokens."""
    return _TOKEN.findall(_normalize(text))


def content_tokens(text: str) -> list[str]:
    """Tokens that must be matched for a claim to be supported."""
    return [token for token in tokenize(text) if token not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking decimals or abbreviations."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = _LIST_MARKER.sub("", raw_line.strip()).strip()
        if not line:
            continue
        start = 0
        for match in _SENTENCE_END.finditer(line):
            end = match.end()
            if end < len(line) and not (line[end].isspace() or line[end] in _CLOSERS):
                continue  # e.g. 12.99 or a dotted abbreviation
            if line[match.start()] == ".":
                abbreviation = _ABBREVIATION_AT_END.search(line[:end])
                if (
                    abbreviation
                    and abbreviation.group(1).lower() in _ABBREVIATIONS
                ):
                    continue
            sentence = line[start:end].strip()
            if sentence:
                sentences.append(sentence)
            start = end
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


@lru_cache(maxsize=None)
def _stems(token: str) -> frozenset[str]:
    """Possible base forms of a token, using four small suffix rules."""
    if not token.isalpha() or len(token) <= 3:
        return frozenset((token,))
    forms = {token}
    if token.endswith("ies") and len(token) > 4:
        forms.add(token[:-3] + "y")
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
        forms.add(token[:-1])
    if token.endswith("ed"):
        forms.add(token[:-2])
    if token.endswith("ing") and len(token) > 5:
        forms.add(token[:-3])
    return frozenset(forms)


def _stem_union(tokens: Iterable[str]) -> set[str]:
    stems: set[str] = set()
    for token in tokens:
        stems.update(_stems(token))
    return stems


def _is_number(token: str) -> bool:
    return bool(token) and token[0].isdigit()


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _closest_number(value: str, candidates: Sequence[str]) -> str | None:
    if not candidates:
        return None
    target = float(value)
    best = candidates[0]
    best_delta = abs(float(best) - target)
    for candidate in candidates[1:]:
        delta = abs(float(candidate) - target)
        if delta < best_delta:
            best, best_delta = candidate, delta
    return best


def _format_words(words: Sequence[str]) -> str:
    return ", ".join(f"'{word}'" for word in words)


def _format_numbers(numbers: Sequence[str]) -> str:
    label = "the number" if len(numbers) == 1 else "the numbers"
    return f"{label} " + ", ".join(numbers)


def retrieve_passage(claim: str, reference_sentences: Sequence[str]) -> str | None:
    """Return the reference sentence with the most content-word overlap.

    Ties prefer the shorter sentence, then the earlier sentence. Returns None
    when no reference sentence shares a content word with the claim.
    """
    claim_terms = set(content_tokens(claim))
    if not claim_terms:
        return None
    best_sentence: str | None = None
    best_score = (0, 0, 0)
    for index, sentence in enumerate(reference_sentences):
        sentence_terms = content_tokens(sentence)
        sentence_stems = _stem_union(sentence_terms)
        matched = sum(1 for term in claim_terms if _stems(term) & sentence_stems)
        score = (matched, -len(sentence_terms), -index)
        if score > best_score:
            best_score = score
            best_sentence = sentence
    return best_sentence if best_score[0] > 0 else None


def hard_guard_issues(claim: str, evidence: str) -> list[str]:
    """Apply the deterministic checks that every judge must respect.

    Numbers must appear unchanged and negation polarity must match. Any issue
    returned here makes the claim unsupported regardless of the judge used.
    """
    claim_terms = content_tokens(claim)
    evidence_terms = content_tokens(evidence)
    issues: list[str] = []

    # Numbers are never stopwords: a changed quantity is not a paraphrase.
    claim_numbers = _unique(token for token in claim_terms if _is_number(token))
    evidence_numbers = [token for token in evidence_terms if _is_number(token)]
    for number in claim_numbers:
        if number in evidence_numbers:
            continue
        closest = _closest_number(number, evidence_numbers)
        if closest is None:
            issues.append(
                f"the claim gives the number {number}, which the passage does not"
            )
        else:
            issues.append(f"the claim says {number} but the passage says {closest}")

    # Presence of a negation cue is compared, not its scope.
    claim_negated = any(token in NEGATION_CUES for token in claim_terms)
    evidence_negated = any(token in NEGATION_CUES for token in evidence_terms)
    if claim_negated != evidence_negated:
        if claim_negated:
            issues.append("the claim is negated but the passage is not")
        else:
            issues.append("the passage is negated but the claim is not")

    return issues


def check_support(claim: str, evidence: str) -> tuple[str, str]:
    """Lexical judge: supported, unclear, or unsupported against one sentence."""
    claim_terms = content_tokens(claim)
    evidence_terms = content_tokens(evidence)
    evidence_stems = _stem_union(evidence_terms)
    issues = hard_guard_issues(claim, evidence)

    # Every remaining content word in the claim must appear in the passage.
    missing = [
        term
        for term in _unique(claim_terms)
        if not _is_number(term)
        and term not in NEGATION_CUES
        and not (_stems(term) & evidence_stems)
    ]
    if missing:
        issues.append("the passage does not mention " + _format_words(missing))

    if issues:
        return UNSUPPORTED, "Not supported: " + "; ".join(issues) + "."

    # The claim may have dropped a numeric condition or range bound that the
    # passage states; the lexical rules cannot tell, so flag it for review.
    claim_numbers = _unique(token for token in claim_terms if _is_number(token))
    evidence_numbers = [token for token in evidence_terms if _is_number(token)]
    extra_numbers = _unique(
        number for number in evidence_numbers if number not in claim_numbers
    )
    if extra_numbers:
        return UNCLEAR, (
            "Unclear: the claim's wording matches this passage, but the passage "
            f"also gives {_format_numbers(extra_numbers)} that the claim leaves "
            "out, so the claim may have dropped a condition or bound."
        )

    # Compare normalized tokens rather than content words: "when" is a
    # stopword but can introduce a condition.
    claim_tokens = set(tokenize(claim))
    omitted_cues = _unique(
        token for token in tokenize(evidence)
        if token in CONDITION_CUES and token not in claim_tokens
    )
    if omitted_cues:
        return UNCLEAR, (
            "Unclear: the passage includes " + _format_words(omitted_cues)
            + ", which the claim leaves out; it may have omitted a condition."
        )

    return (
        SUPPORTED,
        "Passed lexical checks: every claim word, number, and negation matches "
        "this passage (not a proof of entailment).",
    )


def check_claim(
    claim: str,
    reference_sentences: Sequence[str],
    judge: Judge = check_support,
) -> dict[str, object]:
    """Return one result record for a single claim, judged against its best passage."""
    claim = claim.strip()
    claim_terms = content_tokens(claim)
    checkable = [
        token for token in claim_terms if token not in NEGATION_CUES and token.isalpha()
    ]
    if not checkable:
        return {
            "claim": claim,
            "verdict": UNSUPPORTED,
            "evidence": None,
            "explanation": "The claim sentence has no checkable content words.",
        }
    evidence = retrieve_passage(claim, reference_sentences)
    if evidence is None:
        return {
            "claim": claim,
            "verdict": UNSUPPORTED,
            "evidence": None,
            "explanation": (
                "No reference sentence shares any content word with this claim; "
                "the whole claim sentence is unverified, not necessarily false."
            ),
        }
    verdict, explanation = judge(claim, evidence)
    if re.search(r"\b(?:and|or|but)\b", claim, re.IGNORECASE):
        explanation += " Verdict applies to the whole claim sentence; clauses are not judged separately."
    return {
        "claim": claim,
        "verdict": verdict,
        "evidence": evidence,
        "explanation": explanation,
    }


def check_answer(
    reference: str,
    answer: str,
    judge: Judge = check_support,
) -> list[dict[str, object]]:
    """Check every claim in an answer against a reference document."""
    reference_sentences = split_sentences(reference)
    claims = split_sentences(answer)
    return [check_claim(claim, reference_sentences, judge) for claim in claims]


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8-sig")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="checker.py",
        description=(
            "Report which claims in an answer are supported, unclear, or "
            "unsupported given a reference document."
        ),
    )
    parser.add_argument("reference", help="path to the reference document")
    parser.add_argument("answer", help="path to the answer to check")
    parser.add_argument(
        "--judge", choices=("lexical", "nli-small", "nli-base"), default="lexical",
        help="support judge (default: lexical; NLI requires optional dependencies)",
    )
    args = parser.parse_args(argv)

    try:
        reference = _read_text(args.reference)
        answer = _read_text(args.answer)
    except OSError as error:
        print(f"checker.py: error: {error}", file=sys.stderr)
        return 2

    try:
        if args.judge == "lexical":
            judge = check_support
        else:
            from nli_judge import make_judge

            judge = make_judge(args.judge)
        results = check_answer(reference, answer, judge=judge)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"checker.py: error: {error}", file=sys.stderr)
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
