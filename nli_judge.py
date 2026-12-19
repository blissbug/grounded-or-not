#!/usr/bin/env python3
"""Optional NLI judge for the groundedness checker.

The base checker stays standard-library only. This module is imported only when
an NLI judge is requested; torch and transformers are imported lazily inside
load_scorer().

Verdict mapping for one (evidence, claim) pair:
    hard guard failure          -> unsupported (the model is not called)
    contradiction is top label  -> unsupported
    neutral is top label        -> unclear
    entailment is top label     -> supported if p >= threshold, else unclear
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import checker

# Pinned public checkpoints. Revisions are full commit hashes so a model cannot
# change underneath an experiment.
MODELS: dict[str, dict[str, str]] = {
    "nli-small": {
        "repo_id": "cross-encoder/nli-deberta-v3-xsmall",
        "revision": "a150876415327c80daeff35ca6f68f5ed8cf5c24",
    },
    "nli-base": {
        "repo_id": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "revision": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    },
}

# Tuned on the tune split only; heldout is reported untouched. Both models stay
# below threshold on very few cases, so the effect is small and the README
# reports heldout numbers rather than tuning results.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "nli-small": 0.80,
    "nli-base": 0.85,
}

# A scorer returns probabilities keyed by canonical label name.
Scorer = Callable[[str, str], Mapping[str, float]]


def normalise_label_map(id2label: Mapping[int | str, str]) -> dict[int, str]:
    """Map a model's config.id2label onto entailment/neutral/contradiction."""
    labels: dict[int, str] = {}
    for index, raw_label in id2label.items():
        label = str(raw_label).strip().lower()
        if "entail" in label:
            name = "entailment"
        elif "contradict" in label:
            name = "contradiction"
        elif "neutral" in label:
            name = "neutral"
        else:
            raise ValueError(f"unrecognised NLI label: {raw_label!r}")
        number = int(index)
        if number in labels:
            raise ValueError(f"duplicate label index: {index}")
        labels[number] = name
    if set(labels.values()) != {"entailment", "neutral", "contradiction"}:
        raise ValueError(f"expected three NLI labels, got {sorted(labels.values())}")
    return labels


def load_scorer(model_name: str) -> Scorer:
    """Load a pinned Hugging Face checkpoint and return a probability scorer."""
    if model_name not in MODELS:
        raise ValueError(f"unknown NLI model: {model_name}")
    spec = MODELS[model_name]
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "NLI judging needs torch and transformers; "
            "install them with: pip install -r requirements-nli.txt"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo_id"], revision=spec["revision"]
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["repo_id"], revision=spec["revision"]
    )
    model.eval()
    labels = normalise_label_map(model.config.id2label)

    def scorer(claim: str, evidence: str) -> dict[str, float]:
        inputs = tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        return {labels[index]: float(probabilities[index]) for index in labels}

    return scorer


def _format_probabilities(probabilities: Mapping[str, float]) -> str:
    return ", ".join(
        f"{name} {probabilities[name]:.2f}"
        for name in ("entailment", "neutral", "contradiction")
    )


def default_threshold(model_name: str) -> float:
    if model_name not in DEFAULT_THRESHOLDS:
        raise ValueError(f"unknown NLI model: {model_name}")
    return DEFAULT_THRESHOLDS[model_name]


def make_judge(
    model_name: str = "nli-small",
    threshold: float | None = None,
    scorer: Scorer | None = None,
) -> checker.Judge:
    """Build a judge callable; pass scorer=... to test without loading a model."""
    if threshold is None:
        threshold = default_threshold(model_name)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    active_scorer = scorer if scorer is not None else load_scorer(model_name)

    def judge(claim: str, evidence: str) -> tuple[str, str]:
        issues = checker.hard_guard_issues(claim, evidence)
        if issues:
            return (
                checker.UNSUPPORTED,
                "Not supported by deterministic checks: " + "; ".join(issues) + ".",
            )

        probabilities = active_scorer(claim, evidence)
        top_label = max(
            ("entailment", "neutral", "contradiction"),
            key=lambda label: probabilities[label],
        )
        entailment = probabilities["entailment"]
        summary = _format_probabilities(probabilities)

        if top_label == "contradiction":
            return (
                checker.UNSUPPORTED,
                f"NLI: contradiction ({summary}).",
            )
        if top_label == "neutral":
            return (
                checker.UNCLEAR,
                f"NLI: neutral, the passage neither clearly supports nor contradicts "
                f"the claim ({summary}).",
            )
        if entailment >= threshold:
            return (
                checker.SUPPORTED,
                f"NLI: entailment {entailment:.2f} >= threshold {threshold:.2f} "
                f"({summary}); hard guards passed, not a proof of entailment.",
            )
        return (
            checker.UNCLEAR,
            f"NLI: weak entailment {entailment:.2f} < threshold {threshold:.2f} "
            f"({summary}); a human should check.",
        )

    return judge
