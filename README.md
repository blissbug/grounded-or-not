# Grounded or not

A small groundedness checker for the "Grounded or not" take-home. Give it a
reference document and an AI answer; it splits the answer into claims and
reports, for each claim, whether one reference passage passes its lexical
checks, looks unclear, or does not support it.

The default lexical checker uses only the standard library and requires no
network access. An optional NLI judge downloads a public model; no API key is
required.

## Run it

```bash
python checker.py examples/policy.txt examples/mixed_answer.txt
python -m unittest
```

To try an NLI judge (Python 3.11, CPU):

```bash
pip install -r requirements-nli.txt
python checker.py examples/policy.txt examples/mixed_answer.txt --judge nli-small
python checker.py examples/policy.txt examples/mixed_answer.txt --judge nli-base
```

The first run downloads the pinned model into the Hugging Face cache. The
small checkpoint is approximately 283 MB and the base checkpoint 369 MB;
actual cache use can be larger. Loading and inference take additional time.
The default remains `--judge lexical`.

The CLI takes two file paths, prints a JSON array with one object per claim,
and exits `0` even when claims are unsupported. A missing or unreadable file
exits `2` with the error on stderr. Tested with Python 3.11.

## Verdicts: what `supported` means

**No verdict is proof of entailment.** In the default lexical mode,
`supported` means the claim passed lexical checks against one passage; a
claim that drops a non-numeric condition can still pass. The table below
describes lexical mode.

| Verdict | Meaning |
|---|---|
| `supported` | Every content word and number in the claim appears in the cited passage, negation polarity matches, and the passage has no number the claim leaves out. |
| `unclear` | The wording matches, but the passage contains a number the claim omits. The claim may have dropped a condition, threshold, or range bound; a human should check. |
| `unsupported` | A check failed: changed or missing number, polarity mismatch, content word absent from the passage, no shared wording with any reference sentence, or no checkable words. |

Each result has four fields:

| Field | Meaning |
|---|---|
| `claim` | One sentence from the answer. |
| `verdict` | `"supported"`, `"unclear"`, or `"unsupported"`. |
| `evidence` | The single reference sentence the verdict was based on, or `null` when no reference sentence shares a content word with the claim. |
| `explanation` | Why that sentence did or did not pass. |

First two records from the mixed example:

```json
[
  {
    "claim": "Returns are accepted within 30 days of delivery.",
    "verdict": "supported",
    "evidence": "Returns are accepted within 30 days of delivery.",
    "explanation": "Passed lexical checks: every claim word, number, and negation matches this passage (not a proof of entailment)."
  },
  {
    "claim": "Sale items are eligible for return.",
    "verdict": "unsupported",
    "evidence": "Sale items are final sale and are not eligible for return.",
    "explanation": "Not supported: the passage is negated but the claim is not."
  }
]
```

From Python, `checker.check_answer(reference_text, answer_text)` returns the same
list of dictionaries. To choose a model from Python, pass
`judge=nli_judge.make_judge("nli-small")` after importing `nli_judge`.

In NLI mode, the number and negation checks run first. Otherwise, the model
compares the retrieved sentence (premise) with the claim (hypothesis):
confident top-label entailment is `supported`, neutral or weak entailment is
`unclear`, and top-label contradiction is `unsupported`. Model scores are
included in the explanation; they are not guarantees of correctness.

## Example cases

All three answers are checked against `examples/policy.txt`, an invented Acme
Outlet customer policy with sections for returns, refunds, exceptions, shipping,
and repairs.

| File | What it shows | Expected result |
|---|---|---|
| `examples/supported_answer.txt` | Quotes the policy faithfully, including one shortened but still complete claim. | 6 of 6 supported |
| `examples/unsupported_answer.txt` | Four confident errors: `after` instead of `within`, 10 days instead of 5, dropped `not`, and gift cards turned from "never expire" into "expire one year after purchase". | 0 of 4 supported |
| `examples/mixed_answer.txt` | Ten claims: faithful statements, a paraphrase, invented detail, missing conditions, a changed threshold, and an exception. | 5 supported, 5 unsupported by the baseline |

For example, "Orders qualify for free standard shipping." against "Orders over
$75 qualify for free standard shipping." now returns `unclear` instead of
`supported`, because the passage's 75 is missing from the claim.

## Challenge evaluation

The existing three answer examples contain the 10 distinct challenge claims
below. I labelled each from the reference before running the checker.
`tests/test_checker.py` records the baseline's actual verdicts, including
mistakes. Expected labels are binary:
`unsupported` means the reference does not justify the claim.

| Case | Expected | Baseline | NLI small | NLI base |
|---|---|---|---|---|
| Exact support | supported | supported | supported | supported |
| Paraphrase | supported | unsupported | supported | supported |
| Added detail | unsupported | unsupported | unclear | unclear |
| Changed number | unsupported | unsupported | unsupported | unsupported |
| Negation | unsupported | unsupported | unsupported | unsupported |
| Missing condition | unsupported | supported | supported | unclear |
| Mixed answer, claim 1 | supported | supported | supported | supported |
| Mixed answer, claim 2 | unsupported | unsupported | unsupported | unsupported |
| Rule and exception | unsupported | unsupported | unclear | unclear |
| Dropped nonnumeric condition | unsupported | supported | supported | unclear |

On these ten entries the baseline and small model each falsely approve two
of seven unsupported entries; the base model abstains on both. These examples
are not an independent benchmark: some entries repeat a claim.

## Experiments: lexical vs NLI

The separate `eval/cases.json` contains 65 hand-written cases, split into 34
`tune` and 31 `heldout` cases. Binary expected labels mean that the full
reference does or does not justify the claim. `unclear` is an abstention, not
a correct approval. The sets are small and contain related templates, so the
following results are illustrative, not benchmark claims.

| Heldout result | Lexical | NLI small | NLI base |
|---|---:|---:|---:|
| Supported claims approved | 2/8 | 6/8 | 6/8 |
| Unsupported claims wrongly approved | 8/23 | 5/23 | 4/23 |
| Unsupported claims unclear | 2/23 | 4/23 | 4/23 |
| Unsupported claims rejected | 13/23 | 14/23 | 15/23 |

Both NLI models approved all three heldout paraphrases; lexical approved none.
All three heldout negation-scope traps were wrongly approved by lexical and
rejected by both NLI judges. Conversely, the small model wrongly approved all
four heldout dropped-condition cases; the base model approved three and
abstained on one. Both wrongly approved a heldout role reversal. Number
guards reject the valid inference that an $80 order qualifies under an over
$75 rule, and single-sentence retrieval can prevent multi-sentence support.

Thresholds of 0.80 (small) and 0.85 (base) were chosen using the tune split:
they reduce wrong approvals compared with 0.50 without reducing supported
approvals on that split. The heldout results above were not used to select
them. High model confidence still failed on several dropped conditions.
On this Windows CPU, earlier full 65-case runs took about 26 seconds for
small and 65 seconds for base including model loading; timings vary.

```bash
python evaluate.py --judge lexical --split heldout --misses
python evaluate.py --judge nli-small --split heldout --misses
python evaluate.py --judge nli-base --split heldout --misses
```

The pinned models are `cross-encoder/nli-deberta-v3-xsmall` (Apache-2.0)
and `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT). Revisions and
thresholds are in `nli_judge.py`. Scores are mapped using each model's own
label configuration.

## How a verdict is made

```mermaid
flowchart LR
    IN["policy.txt + answer.txt"] --> SPLIT["split_sentences()"]
    SPLIT --> REF["reference sentences"]
    SPLIT --> CLAIMS["claim sentences"]
    CLAIMS --> RET["retrieve_passage(claim, reference)"]
    REF --> RET
    RET --> SUP["check_support(claim, evidence)"]
    SUP --> OUT["JSON records"]
```

1. **Split** both documents at `.`, `!`, and `?`, without breaking decimals
   (`$12.99`), times (`9 a.m.`), a short list of abbreviations (`e.g.`, `Dr.`,
   `etc.`), or bullet markers. Lines are split independently.
2. **Retrieve the passage.** Pick the single reference sentence with the most
   content words in common with the claim (ties prefer the shorter, then the
   earlier sentence). Content words are all tokens except a short list of
   function words; relation words (`within`, `after`, `over`, `and`, `or`),
   numbers, and negation words are kept. No shared word means `evidence: null`
   and `unsupported`.
3. **Check the claim** against that sentence. In lexical mode:
   - every number in the claim must appear in the sentence;
   - the claim and the sentence must both be negated or both affirmative
     (contractions such as `can't` are expanded first);
   - every remaining content word in the claim must appear in the sentence,
     tolerating plurals and `-ed` / `-ing` endings;
   - if anything above fails → `unsupported`;
   - if the sentence has a number the claim leaves out → `unclear`;
   - otherwise → `supported`.

That is the whole rule. A claim with no checkable words left (`"Not."`,
`"30"`, `"It is what it is."`) is `unsupported`.

## Design decision: retrieval and checking are separate

`retrieve_passage` answers "which passage is this claim about?";
`check_support` answers "does that passage pass this claim?". The optional NLI
judge plugs into `check_answer` without changing retrieval, splitting, or the
output format.

## Where it gets wrong

**False positives (unsupported claims that pass, reported `supported`):**

- **Non-numeric dropped conditions.** "Contact customer support between 9 a.m.
  and 5 p.m." passes against the policy sentence that adds "on weekdays". The
  `unclear` rule only looks for omitted numbers.
- **Negation scope.** Only the presence of a negation cue is compared, not what
  it negates. "Items in their original packaging cannot be returned." passes
  against "Items **not** in their original packaging cannot be returned.", and
  "Gift cards are not refundable, so they expire." passes against "Gift cards
  are not refundable, but they never expire."
- **Word order and relations.** Content words are compared as a bag, so a
  claim that swaps who does what to whom can pass.

**False negatives (true claims reported `unsupported`):**

- **Synonyms and paraphrase.** "Standard delivery takes 3 to 5 business days."
  is rejected because the policy says "Standard shipping…".
- **Multi-part claims.** A sentence joining facts from two reference sentences
  is rejected because only one evidence sentence is retrieved.
- **Morphology and number words** beyond the simple suffix rules, spelled-out
  numbers where the policy uses digits, and implied facts.

**`unclear` is deliberately conservative.** It also fires when the claim drops
an unrelated numeric clause, such as "Express shipping is available for
$12.99." omitting the 1–2 day duration. Treat it as "a human should look".

**Evidence can be the wrong sentence even when the verdict is right.**
Retrieval picks one sentence by word overlap, so a claim that conflicts with an
exception may retrieve the general rule and explain a missing word from it.

## If I had more time

Split compound claims so each clause can cite its own evidence sentence, and
improve retrieval for rules with exceptions.

## Repository layout

```
checker.py                 # splitter, retrieval, support rules, CLI
nli_judge.py               # optional model-based judge
evaluate.py                # evaluation harness
eval/cases.json            # hand-labelled tune and heldout cases
requirements-nli.txt       # optional dependencies
examples/policy.txt        # reference document
examples/supported_answer.txt
examples/unsupported_answer.txt
examples/mixed_answer.txt
tests/test_checker.py      # unittest suite (python -m unittest)
```

All example text is invented for this exercise. The repository contains no
secrets, credentials, or employer code.
