# Post-run validation amendment v2 â€” source-PDF verification

Date: 2026-11-20

## Scope and preservation

This is an additive source-verification update to the validation-v2 primary candidate. It does not overwrite the frozen v1 dataset, the original TEST run (`20261114-112623`), either independent reviewer's original judgments, or the original adjudicated workbook. The supplied reviewer workbook is preserved; a copy has one additional worksheet, `Source PDF Verification`.

No TEST evaluation was run as part of this amendment.

## Dataset artifact

- Updated candidate: `questions_v2_adjudicated_primary_candidate.jsonl`
- Matching deployment candidate: `questions.jsonl`
- Rows: 115
- SHA-256: `11CC491FA9F772E829667453789256BB09055C9DB20304244A26949CA79AE114`

The question wording, split membership, primary eligibility, and answerability labels are unchanged in this amendment. The existing `run_matched_original_wording` and `current_run_retrieval_eligible` metadata are preserved. In particular, revised questions remain marked as requiring a new run before they can be included in a wording-matched primary analysis.

## Source-PDF decisions

- **q037:** Corrected the active 16 GB laptop-mode description. Dense FAISS IVF+PQ and sparse BM25 are fused with RRF (k=60). Summary pre-filtering and cross-encoder reranking are disabled in constrained laptop mode. Removed the optional pre-filter span from the positive gold evidence.
- **q038:** Confirmed Table 13 peak-RAM values: 28.6 GB (fp32 flat) and 19.2 GB (8-bit quantization), a 9.4 GB or 32.9% reduction.
- **q046:** Confirmed the named comparison systems: original PaperQA, Perplexity, and Elicit. Elicit's reported results cover only the first 147 of 248 LitQA2 questions; this qualification is recorded.
- **q082:** Retained as unanswerable. The two papers do not provide a matched experiment demonstrating transfer of larger-model reranking gains to sub-7B models. This is an evidence gap, not proof that reranking cannot help small models.
- **q095:** Retained as unanswerable. SPECTER reports about 26.7M tokens in the subset of approximately 146K query papers, not total tokens consumed across all citation-objective training inputs/epochs.
- **q096:** Retained as unanswerable. PaperQA2 reports aggregate precision, accuracy, and insufficient-information rates, but not an exact count of incorrect non-abstaining answers.
- **q097:** Retained as unanswerable. The paper does not report per-document energy cost. The supplied reviewer search log records a corpus-wide search across 40 papers / 1,250 chunks without finding that metric.
- **q123:** Confirmed Table 6 text-only gold-evidence-conditioned absolute accuracy gains: +11 percentage points (table), +9 (chart), and +14 (multi-panel).

## What was not changed

- Frozen v1 dataset and its hash.
- Original TEST run outputs and original run-level metrics.
- Original reviewer sheets and reviewer judgments.
- TEST cohort membership and split allocation.
- Retrieval eligibility and answerability labels.
- Runtime code, configuration, and model settings.

## Human-review caveat

The PDF checks and proposed dataset annotations in this amendment were prepared by AI-assisted source re-verification. They are not an independent human co-signature and must not be represented as such. Preserve the independent reviewers' original sheets and obtain human confirmation before describing these corrections as independently adjudicated.

## Files

- `questions_v2_adjudicated_primary_candidate.jsonl`
- `questions.jsonl`
- `applied_adjudication_decisions_patch.csv`
- `source_pdf_verification_addendum.csv`
- `Consolidated_TEST_Reviewer_Validation_and_Adjudication_ADJUDICATED_with_Source_Verification.xlsx`

## Additional retrieval-eligibility exclusions

The validation checker identified three answerable TEST questions whose reference evidence is absent from the indexed chunk set:

- **q060 (SPECTER):** One relevant passage matches an indexed chunk, but the second does not. Retrieval metrics are disabled because the complete gold evidence is unavailable. The question remains eligible for generation/claim analysis.
- **q063 (SciFact-Open):** Neither of the two relevant evidence passages matches an indexed chunk. Retrieval metrics are disabled; the question remains eligible for generation/claim analysis.
- **q119 (RerrFact):** The reference passage reporting the NOINFO detector's F1 score is absent from the indexed chunk set. Retrieval metrics are disabled; the question remains eligible for generation/claim analysis.

These exclusions do not change answerability or primary generation-analysis eligibility. The questions must not contribute to retrieval recall or AllGold metrics in this candidate dataset. Their source passages and answer keys still require independent human confirmation.

## Validation-v2 cohort clarification

The validation-v2 candidate contains 115 questions: 73 dev and 42 test. Frozen v1 contained 123 questions: 73 dev and 50 test. The validation-v2 test cohort is therefore not identical in size or composition to the historical v1 TEST cohort. Results from a future v2 evaluation must be reported separately and must not be presented as a direct continuation or like-for-like comparison with the original 50-question TEST run (`20261114-112623`).

## Independent computational reproduction of retrieval metrics

Date: 2026-11-23

The archived retrieval metrics for validation-v2 were independently recomputed using `reproduce_v2_retrieval_only.py`.

- Run: `runs/20261120-173310-validation-v2-test`
- Configuration: `config/config.win.topn.yaml`
- Retrieval-evaluable questions: 24
- Systems: S0, S1, S2, S3, S3R
- Compared system-question rows: 120

| Metric | Matched rows | Mismatches | Maximum absolute difference |
|---|---:|---:|---:|
| Recall@5 | 120 | 0 | 0.0 |
| Recall@10 | 120 | 0 | 0.0 |
| AllGold@5 | 120 | 0 | 0.0 |
| AllGold@10 | 120 | 0 | 0.0 |
| MRR | 120 | 0 | 0.0 |
| nDCG@10 | 120 | 0 | 0.0 |

All six metrics matched the archived `scores.csv` exactly across all 120 comparable rows. Preflight checks for the configuration hash, corpus hash, questions hash, and question count all passed. The cached embedding and reranking models loaded in offline mode.

The reproduction script did not load the NLI checker or call the answer generator. The original `scores.csv` was not modified. New outputs were written to `retrieval_reproduced_scores.csv` and `retrieval_reproduced_comparison.csv` in the run directory.

**Interpretation:** This establishes exact computational reproduction of the archived retrieval metrics under the checked configuration, corpus, and question inputs. It does not independently reproduce NLI citation metrics, human annotations, or the complete end-to-end experiment. It is a post-run validation, not a prospective evaluation.



### Reproduction script integrity

The retrieval-only reproduction script used for this check:

- File: `reproduce_v2_retrieval_only.py`
- SHA-256: `56D29604E16428C274D57F9C62669D3BC826E91F15543D8C1EF4AF2BF3FEDD0C`


### Reproduction output integrity

SHA-256 hashes of the generated reproduction outputs:

- `retrieval_reproduced_scores.csv`: `CB83D059E2646E46A497D103C51EFC375F578132B8218A7AD4103BBC8066100F`
- `retrieval_reproduced_comparison.csv`: `BE786F6AD50E7C013F5B9674D1A4C198742A0CEDC8D4E187EF35762ABEC939C3`


## Independent NLI Citation-Metric Reproduction

**Date:** 2026-11-23  
**Run:** `runs/20261120-173310-validation-v2-test`  
**Script:** `reproduce_v2_nli_only.py`

### Method

The three automatic citation metrics were independently recomputed from the five systems' archived raw JSONL outputs (S0, S1, S2, S3, S3R; 42 questions each).

The reproduction used:
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Independent NLI checker: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- Label order: entailment, neutral, contradiction
- Original premise construction and configuration.
- Only displayed claims (`shown`) and their saved cited evidence.

The script called `M.citation_scores()` directly. It did not call `score_one()`, `scoring_ranking()`, or `Pipeline.answer()`. It did not rerun retrieval or generator inference. FAISS, BM25, and the retrieval reranker were not loaded.

All four preflight checks passed: configuration hash, corpus hash, questions hash, and question count.

### Comparison with archived scores

| Metric | Compared rows | Mismatches | Maximum absolute difference |
|---|---:|---:|---:|
| citation_recall_auto | 210/210 | 0 | 0.0 |
| citation_precision_auto | 210/210 | 0 | 0.0 |
| fabrication_rate | 210/210 | 0 | 0.0 |

All three metrics matched the archived `scores.csv` exactly across 210 question-system records. The original `scores.csv` was not modified.

### Reproduction artifacts and SHA-256

| File | SHA-256 |
|---|---|
| `reproduce_v2_nli_only.py` | `7E24E9FD87CE8F3CBADE749D835E00E60F27354CC4B4432A3BCF199696D63315` |
| `nli_reproduced_scores.csv` | `7296D883FCA7F723D733C14637703A7DA9F99D4758644E74BC41FEB62665539E` |
| `nli_reproduced_comparison.csv` | `4EE1C6D4C9D652AC56144CFF0981DE1FC400F37CE8946D02F75084BF0946C7E1` |

### Reproducibility qualification

Both models were loaded from the local Hugging Face cache in offline mode. The installed library did not expose the loaded NLI model's commit revision; therefore, the exact NLI model revision could not be independently recorded. This reproduction establishes exact numerical agreement under the locally cached model and software environment, not independent verification of an immutable model revision.

This was a post-run computational reproduction of archived outputs, not a prospective evaluation or a new independent human audit.
