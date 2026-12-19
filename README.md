# Grounded or not

A small, deterministic checker for the "Grounded or not" take-home: give it a
reference policy document and an AI answer, and it reports which parts of the
answer the reference supports and which it does not.

Standard library only. No API keys, model downloads, or network access.

## Run it

```bash
python checker.py examples/policy.txt examples/mixed_answer.txt
python -m unittest
```

The CLI takes two file paths, prints a JSON array with one object per claim in
the answer, and exits `0` even when claims are unsupported. A missing or
unreadable file exits `2` with the error on stderr. Tested with Python 3.11.

Each result has exactly four fields:

| Field | Meaning |
|---|---|
| `claim` | One sentence from the answer. |
| `verdict` | `"supported"` or `"unsupported"`. There is no third "uncertain" verdict: anything the rules cannot verify is `unsupported`. |
| `evidence` | The single reference sentence the verdict was based on, or `null` when no reference sentence shares a content word with the claim. |
| `explanation` | Why that sentence does or does not support the claim. |

First two records from the mixed example:

```json
[
  {
    "claim": "Returns are accepted within 30 days of delivery.",
    "verdict": "supported",
    "evidence": "Returns are accepted within 30 days of delivery.",
    "explanation": "The claim's content words, numbers, and negation all match this passage."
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

All three answers are checked against `examples/policy.txt` (an invented Acme
Outlet return policy, eleven sentences plus a heading).

| File | What it shows | Expected result |
|---|---|---|
| `examples/supported_answer.txt` | Quotes the policy faithfully, including one shortened but still true claim. | 6 of 6 supported |
| `examples/unsupported_answer.txt` | Four confident errors: `after` instead of `within`, 10 days instead of 5, dropped `not`, and gift cards turned from "never expire" into "expire one year after purchase". | 0 of 4 supported |
| `examples/mixed_answer.txt` | Three faithful claims plus a negation flip ("Sale items are eligible for return") and a changed threshold (over $50 instead of over $75). | 3 supported, 2 unsupported |

The tests assert every verdict in all three files, not just the counts.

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

1. **Split** both documents into sentences at `.`, `!`, and `?`, without
   breaking decimals (`$12.99`), times (`9 a.m.`, `5 p.m.`), common
   abbreviations (`e.g.`, `Dr.`, `etc.`), or bullet markers.
2. **Retrieve the passage.** For each claim, pick the single reference sentence
   with the most content words in common with it (ties prefer the shorter, then
   the earlier sentence). Content words are all tokens except a short list of
   function words. Relation words such as `within`, `after`, `over`, `before`,
   `and`, and `or` are deliberately kept, as are numbers and negation words.
   If no sentence shares any content word, `evidence` is `null` and the claim
   is `unsupported`.
3. **Check support.** The claim is `supported` only if all three rules pass
   against that one sentence:
   - **Content coverage:** every content word in the claim appears in the
     sentence. Matching is case-insensitive and tolerates plurals and common
     `-ed` / `-ing` endings (`returns`/`return`, `returned`/`return`,
     `delivery`/`deliveries`).
   - **Numbers:** every number in the claim appears unchanged in the sentence.
   - **Negation:** the claim and the sentence are either both negated or both
     affirmative. Contractions are expanded first (`can't` → `can not`,
     `cannot` → `can not`).

In one sentence: *a claim is supported only if the single closest reference
sentence contains all of its non-stopword wording, all of its numbers, and the
same negation polarity.* A claim with no checkable words left (for example
`"Not."` or `"30"`) is `unsupported`.

## Design decision: retrieval and checking are separate

Passage retrieval (`retrieve_passage`) and support checking (`check_support`)
are separate functions. Retrieval answers "which passage is this claim about?"
and support checking answers "does that passage entail this claim?". The CLI
and the JSON shape only talk to `check_answer`, so a trained NLI model could
replace `check_support` later without changing the interface, the output
format, or the tests for sentence splitting and example verdicts.

## Where it gets wrong

The checker is intentionally conservative, so its errors lean toward rejecting
true claims. Both directions are pinned down by tests in
`tests/test_checker.py::KnownLimitationTests`.

**False negatives (true claims reported `unsupported`):**

- **Paraphrase and synonyms.** `"Standard delivery takes 3 to 5 business
  days."` is rejected because the policy says "Standard shipping takes 3 to 5
  business days." (`delivery` is not in the passage).
- **Multi-part claims.** A sentence that joins facts from two reference
  sentences, such as "Returns are accepted within 30 days of delivery and
  shipping costs are not refunded.", is rejected because only one evidence
  sentence is retrieved and it cannot contain every content word. This is the
  sentence-splitting risk identified before the build: splitting by sentence
  keeps claims atomic, but a compound sentence is still one claim.
- **Morphology beyond the small suffix rules**, spelled-out numbers where the
  policy uses digits ("five business days" vs "5 business days"), implied or
  computed facts, and restructured wording.

**False positives (unsupported claims reported `supported`):**

- **Dropped conditions and qualifiers.** Some of these are caught by the word
  rules, but not the ones that only remove words. The policy says "Orders over
  $75 qualify for free standard shipping."; the claim "Orders qualify for free
  standard shipping." is approved because every one of its content words
  appears in the sentence. In the same way, "within 5 business days" is
  accepted for "within 3 to 5 business days", and "30 days" for "30 business
  days".
- **Negation scope.** Only the presence of a negation cue is compared, not
  what it applies to. A claim can land in the right polarity by matching a
  negation attached to something else.
- **Word order and relations.** Content words are compared as a bag, so a
  claim that swaps who does what to whom can still pass when every word is
  present.

**Evidence can be the wrong sentence even when the verdict is right.**
Retrieval picks one sentence by word overlap. For a claim that conflicts with
an exception stated in a different sentence, the closest sentence may be the
general rule, so `explanation` describes a missing word or number from that
rule rather than the real exception. The verdict is still `unsupported`, but
read `evidence` before trusting the explanation's wording.

**Sentence splitting.** Lines are processed independently, so hard-wrapped
prose is split at line breaks. `etc.` in the middle of a sentence never ends
the sentence, which also means a sentence genuinely ending in `etc.` is merged
with the next one. Headings without closing punctuation become one "sentence"
of their own.

## If I had more time

Replace the lexical support check with a small natural-language-inference
model (for example a cross-encoder fine-tuned on MNLI/SNLI) behind the existing
`check_support(claim, evidence)` boundary, keeping retrieval as the first stage.
That would fix synonym paraphrase and dropped-condition errors at once, at the
cost of a model dependency and a confidence threshold that needs calibrating
on a labelled set of paraphrase positives and near-miss negatives. The second
improvement would be splitting compound claims into clauses and letting each
clause cite its own evidence sentence, which addresses the multi-part false
negative without loosening the single-sentence support rule for atomic claims.
Optional extras such as flagging required facts the answer omitted would sit on
top of the same result list.

## Repository layout

```
checker.py                 # splitter, retrieval, support rules, CLI
examples/policy.txt        # reference document
examples/supported_answer.txt
examples/unsupported_answer.txt
examples/mixed_answer.txt
tests/test_checker.py      # unittest suite (python -m unittest)
```

All example text is invented for this exercise. The repository contains no
secrets, credentials, or employer code.
