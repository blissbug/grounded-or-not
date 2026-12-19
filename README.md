# Grounded or not

A small deterministic checker for the "Grounded or not" take-home. Give it a
reference document and an AI answer; it splits the answer into claims and
reports, for each claim, whether one reference passage passes its lexical
checks, looks unclear, or does not support it.

Standard library only. No API keys, model downloads, or network access.

## Run it

```bash
python checker.py examples/policy.txt examples/mixed_answer.txt
python -m unittest
```

The CLI takes two file paths, prints a JSON array with one object per claim,
and exits `0` even when claims are unsupported. A missing or unreadable file
exits `2` with the error on stderr. Tested with Python 3.11.

## Verdicts: what `supported` means

**`supported` means the claim passed the lexical checks against one passage.
It is not a proof of entailment.** The passage is not checked by a model, and
a claim that drops a non-numeric condition can still pass.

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
list of dictionaries.

## Example cases

All three answers are checked against `examples/policy.txt`, an invented Acme
Outlet return policy (eleven sentences plus a heading).

| File | What it shows | Expected result |
|---|---|---|
| `examples/supported_answer.txt` | Quotes the policy faithfully, including one shortened but still complete claim. | 6 of 6 supported |
| `examples/unsupported_answer.txt` | Four confident errors: `after` instead of `within`, 10 days instead of 5, dropped `not`, and gift cards turned from "never expire" into "expire one year after purchase". | 0 of 4 supported |
| `examples/mixed_answer.txt` | Three faithful claims plus a negation flip ("Sale items are eligible for return") and a changed threshold (over $50 instead of over $75). | 3 supported, 2 unsupported |

For example, "Orders qualify for free standard shipping." against "Orders over
$75 qualify for free standard shipping." now returns `unclear` instead of
`supported`, because the passage's 75 is missing from the claim.

## Challenge evaluation

`eval_cases.json` has 10 claims across nine cases. I labelled each claim from
the reference before running the checker. `tests/test_evaluation.py` records
the baseline's actual verdicts, including mistakes. Expected labels are binary:
`unsupported` means the reference does not justify the claim.

| Case | Expected | Baseline | NLI | Note |
|---|---|---|---|---|
| Exact support | supported | supported | not run | Exact policy sentence. |
| Paraphrase | supported | unsupported | not run | `delivery` differs from `shipping`; false rejection. |
| Added detail | unsupported | unsupported | not run | Free pickup is absent. |
| Changed number | unsupported | unsupported | not run | 60 differs from 30 days. |
| Negation | unsupported | unsupported | not run | `can` reverses `cannot`. |
| Missing condition | unsupported | supported | not run | Dropped `after one year`; **false support**. |
| Mixed answer, claim 1 | supported | supported | not run | Checked separately. |
| Mixed answer, claim 2 | unsupported | unsupported | not run | Negation reversal. |
| Rule and exception | unsupported | unsupported | not run | Sale-item exception to the return rule. |
| Dropped nonnumeric condition | unsupported | supported | not run | Dropped `when items are unused`; **false support**. |

The baseline has **2 false supports out of 7 unsupported claims**. There is no
NLI checker in the repository yet; its column is unrun. A later NLI checker
should run these same cases before being chosen as the final checker.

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
3. **Check the claim** against that sentence, in order:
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
`check_support` answers "does that passage pass this claim?". The CLI and the
JSON shape only talk to `check_answer`, so an NLI judge can replace
`check_support` without touching retrieval, splitting, or the output format.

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

Add an optional NLI judge behind `check_support(claim, evidence)` with the
number and negation checks kept as deterministic guards, and split compound
claims so each clause can cite its own evidence sentence.

## Repository layout

```
checker.py                 # splitter, retrieval, support rules, CLI
examples/policy.txt        # reference document
examples/supported_answer.txt
examples/unsupported_answer.txt
examples/mixed_answer.txt
tests/test_checker.py      # unittest suite (python -m unittest)
eval_cases.json            # human-labelled challenge cases
tests/test_evaluation.py   # baseline results and false-support count
```

All example text is invented for this exercise. The repository contains no
secrets, credentials, or employer code.
