# Grounded or not

A small Python checker that compares an AI answer with a reference policy.
It splits the answer into claims and returns a verdict, evidence, and
explanation for each one.

**A `supported` verdict is not proof of entailment.** The default judge uses
simple lexical checks; optional NLI models can still make confident mistakes.
Review important decisions yourself.

## Quick start

The default checker needs only Python 3.11 and the standard library:

```bash
python checker.py examples/policy.txt examples/mixed_answer.txt
python -m unittest
```

The CLI takes a reference file and an answer file and outputs a JSON array:

```json
[
  {
    "claim": "Returns are accepted within 30 days of delivery.",
    "verdict": "supported",
    "evidence": "Returns are accepted within 30 days of delivery.",
    "explanation": "Passed lexical checks: every claim word, number, and negation matches this passage (not a proof of entailment)."
  }
]
```

It exits with code `0` even if claims are unsupported; file or model loading
errors exit with code `2`. From Python, use
`checker.check_answer(reference_text, answer_text)`.

### Optional: try the NLI judges

```bash
python -m pip install -r requirements-nli.txt
python checker.py examples/policy.txt examples/mixed_answer.txt --judge nli-small
python checker.py examples/policy.txt examples/mixed_answer.txt --judge nli-base
```

The first run downloads a public, pinned model to the Hugging Face cache; no
API key is needed. The small checkpoint is approximately 283 MB and the base
checkpoint 369 MB; cache use can be larger. CPU inference is slower than the
lexical checker. `--judge lexical` is the default.

## How it works

1. **Split** the answer and reference into sentences.
2. **Retrieve** the single reference sentence with the most content-word
   overlap. If there is no overlap, evidence is `null`.
3. **Judge** the claim against that sentence. Both judges check number
   agreement and the presence of negation; these checks do not understand
   arithmetic or negation scope.

| Verdict | Lexical judge | NLI judge |
|---|---|---|
| `supported` | The lexical checks pass. | Entailment is the top model label and meets the threshold. |
| `unclear` | The otherwise-matching claim omits a number or an explicit condition cue from the passage. | Neutral or low-confidence entailment; a person should review it. |
| `unsupported` | A lexical check fails, or no passage is retrieved. | A guard fails, the top label is contradiction, or no passage is retrieved. |

The lexical check requires claim content words and numbers to appear in the
passage, with simple suffix matching and matching negation presence. Its
`unclear` rule flags omitted numbers and the cues `if`, `when`, `unless`,
`only`, `after`, `before`, and `weekdays`. For example, “Repairs are covered”
is unclear if the passage says coverage applies only after one year. This is
not condition parsing: it can miss other wording or flag an unrelated clause.
In NLI mode the number and negation guards run before the model, and the
explanation includes model scores; the condition-cue rule is lexical only.

Each verdict applies to the **whole answer sentence**, not individual clauses.
For a mixed sentence such as “Returns are accepted within 30 days and include
free pickup,” the checker returns one verdict and identifies missing words; it
does not separately approve the true clause. `unsupported` includes both
contradictions and missing evidence—it does not mean the claim is proven false.

## Examples

All example text is invented. The baseline's current output is:

| Answer file | What it demonstrates | Lexical results |
|---|---|---|
| `examples/supported_answer.txt` | Mostly faithful claims; one omits the refund start condition | 5 supported, 1 unclear |
| `examples/unsupported_answer.txt` | Changed wording, numbers, and negation | 4 unsupported |
| `examples/mixed_answer.txt` | Faithful claims and several challenge cases | 3 supported, 2 unclear, 5 unsupported |

The challenge test in `tests/test_checker.py` records ten labelled entries
from the examples, including repeated claims. After the condition-cue change,
lexical wrongly approved 0 of the 7 unsupported entries, down from 2; both
are now unclear. Earlier NLI runs approved 2 (small) and 0 (base).
These examples are not an independent benchmark.

## Experiments

`eval/cases.json` contains 65 hand-written cases, including dropped conditions,
negation scope, paraphrases, changed numbers, role swaps, and compound claims.
The expected label says whether the **full reference** justifies each claim.
`unclear` is an abstention, not a correct approval.

```bash
# Run all cases, or choose --split tune or --split heldout
python evaluate.py --judge lexical --split heldout --misses
python evaluate.py --judge nli-small --split heldout --misses
python evaluate.py --judge nli-base --split heldout --misses
```

### Results

On the 31-case heldout split:

| Outcome | Lexical | NLI small | NLI base |
|---|---:|---:|---:|
| Supported claims approved | 2/8 | 6/8 | 6/8 |
| Supported claims unclear / rejected | 1 / 5 | 0 / 2 | 0 / 2 |
| Unsupported claims wrongly approved | 6/23 | 5/23 | 4/23 |
| Unsupported claims unclear / rejected | 4 / 13 | 4 / 14 | 4 / 15 |

Both NLI models approved all three heldout paraphrases and rejected all three
negation-scope traps; lexical approved none of the paraphrases and wrongly
approved all three traps. But NLI small wrongly approved all four heldout
dropped-condition cases; NLI base approved three and abstained on one.
High model confidence is not a guarantee.

**Interpretation:** NLI improved several results on this set, but dropped
conditions remain a serious risk. The lexical change moved two heldout wrong
approvals to `unclear` (8/23 to 6/23), rather than proving them false. The set is small, hand-written, and contains
related templates. Although thresholds were chosen using the tune split,
heldout results at several thresholds were also viewed during exploration, so
this is **not a blind final evaluation**. Use fresh cases for a stronger test.

### What we tried and what is next

We kept lexical matching as a dependency-free, auditable baseline and compared
it with two NLI models to test whether paraphrases and negation improved.
NLI helped on those examples but still missed conditions. Some claims need
more than one passage; the current results do not establish that embeddings
would fix them.

With more time, we would label relevant evidence in a fresh set of longer
policies, including exceptions, and compare single- and multi-passage retrieval
using lexical and hybrid/embedding methods. Running judges against the same
labelled evidence would separate retrieval failures from judging failures.
We would also investigate clause-level verdicts and condition handling, because
better retrieval alone cannot fix a judge that misreads the right passage.

## Limitations

- **Dropped conditions and relations:** lexical matching is a bag of words;
  neither judge reliably catches every missing condition or role reversal.
- **Numbers and negation:** the guards catch some flips but can also reject
  valid inferences, such as an $80 order under an “over $75” rule.
- **One passage:** a claim may need several sentences, or an exception may be
  overlooked. Even a correct verdict can cite the wrong evidence.
- **Lexical abstention:** an omitted number or condition cue can trigger
  `unclear` even when it belongs to an unrelated clause; other conditions can
  still be missed.

The optional models are `cross-encoder/nli-deberta-v3-xsmall` (Apache-2.0,
threshold 0.80) and `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT,
threshold 0.85). Model revisions and label handling are in `nli_judge.py`.
Earlier full 65-case CPU runs took about 26 seconds for small and 65 seconds
for base, including loading; timings vary.
