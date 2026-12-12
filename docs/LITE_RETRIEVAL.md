# FAQ matching with the small encoder

The live lightweight runtime uses a **0.85 match threshold**. This is a practical
tradeoff for an educational demo: it accepts familiar shop questions while
rejecting most unrelated messages in the evaluation. It is not a guarantee that
an accepted FAQ answers the question correctly. Below the threshold, the reply
prompt receives no FAQ facts and should ask for clarification when necessary.
The original full runtime retains the bank's 0.82 threshold.

Retrieval remains the calculation shown on the website: tokenize the message,
select its static embedding rows, average the nonspecial rows, then compare that
384-dimensional vector with FAQ phrasing vectors by cosine similarity. It does
not use the encoder's contextual transformer output for retrieval. Word order,
negation, and the difference between related intents can therefore be missed.

## Pinned inputs and numerical verification

- Encoder: `minuva/MiniLMv2-goemotions-v2`, revision
  `3e59ad6fd4ae23daec0df463e2734d8ddf0039a8`.
- Stored weights: `symmetric-int8-per-output-row-v1`; selected embedding rows are
  dequantized to float32 before averaging. The displayed arithmetic uses these
  actual dequantized weights.
- Unmodified bank: **22,954 topics, 113,552 phrasings**; SHA-256
  `78255692973ba1a93c629f40698a5bb08ac34cbcaa46f3ac865cebdcc7fce6da`.
- The derived float16 unit-vector matrix is **87,208,064 bytes** including its
  NumPy header. Scoring uses bounded float32 chunks and recomputes near-winning
  candidates from exact float32 vectors.
- An independent implementation of this mean-and-cosine calculation was checked
  against the production encoder and `ReferenceBank`: **288/288 vectors were
  bit-identical; all nearest entry IDs and displayed cosines agreed**. Neither
  Torch nor Transformers was imported during that check.

## Threshold comparison

These counts are **accepted queries**, not claims of correct answers. The old
topic-ID labels predate the large bank expansion: a match to a new topic can be
correct, partly relevant, or wrong and requires answer-level review.

| Threshold | Legacy shop queries accepted (44) | Legacy held-out shop queries accepted (44) | Independent shop queries accepted (16) | Unrelated false matches (152) |
|---|---:|---:|---:|---:|
| 0.82 | 33 | 24 | 6 | 9 |
| 0.84 | 30 | 18 | 5 | 5 |
| **0.85** | **27** | **16** | **4** | **1** |
| 0.86 | 24 | 14 | 2 | 0 |

The 152 unrelated prompts comprise the existing held-out 20, the existing
calibration 112, and 20 independent prompts fixed before this evaluation ran.
At 0.85 the one false match is “Why can't I focus?” → “Why can't I return it?”
(0.8515). At 0.86 that is rejected, but useful paraphrases such as “I'd like an
update on the money from my return.” (refund, 0.8543) and “I typed the wrong
delivery address at checkout.” (address, 0.8539) are also rejected. The selected
0.85 keeps those practical examples, accepting that remaining limitation.

The old automatic rule would propose 0.91 because “Is my data safe with you?”
and “Why is shipping so expensive?” were labelled no-match before privacy and
shipping-cost topics were added. Those labels are now stale. A blind 0.91 cutoff
would also reject the frustrated refund example. The evaluator reports that
legacy rule separately; it does not modify the bank or deployment settings.

The threshold was reviewed after inspecting these results; none of these figures
is a blind final-test estimate. The independent set is a small smoke test, and
some legacy prompts also influenced historical corpus construction. No FAQ
phrasing, answer, or test label was changed for this evaluation.

## Six familiar demo inputs

| Input | Best cosine | Behavior at 0.85 |
|---|---:|---|
| Where is my refund? | 1.0000 | Uses refund facts (`refund-1`) |
| I'm frustrated, where is my refund? | 0.8859 | Uses the same refund facts (`refund-2`) |
| I'm really struggling with my calculus homework and the exam is tomorrow. | 0.7322 | No FAQ facts |
| I love ice cream | 0.4742 | No FAQ facts |
| I love dessert | 0.4261 | No FAQ facts |
| I am not afraid. | 0.6945 | No FAQ facts |

Wrong nearest topics still occur above the threshold. For example, “Where is my
order?” can retrieve instructions for finding the order number (0.9118), and
“What brands do you have?” can retrieve size/color stock information (0.8761).
Raising a single threshold cannot repair those rankings. The interface should
keep the retrieved phrasing, score, and selected facts inspectable.

## Reproduce

After preparing the pinned lightweight models, run from the repository root:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  backend/scripts/evaluate_lite_retrieval.py \
  --output /tmp/llm-demo-lite-retrieval
```

The script writes `results.json` with all 288 queries, top five matches, answers,
split counts, bank/model identity, and a threshold sweep. Its isolated vector
cache lives in the output directory; production caches are not read or changed.
Set `LLMDEMO_MATCH_THRESHOLD=0.85` for the lightweight deployment.
