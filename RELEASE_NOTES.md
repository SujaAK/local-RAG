# Release Notes

## Repository finalisation — 26 December 2026

This document describes the repository's finalisation state and the scope, reproducibility information, and limitations of the accompanying research implementation.

The project accompanies the submitted paper:

**Local Retrieval Augmented Generation for Scholarly Literature on Low Resource Hardware**

Suja Akhter  
Computer Engineering, Jamia Millia Islamia, New Delhi, India  
INDIACom-2027

## 1. Release scope

This repository contains the implementation, evaluation code, configuration, documentation, and reproducibility records for a fully local scholarly Retrieval-Augmented Generation (RAG) system.

The documented research corpus contains:
- 40 academic papers
- 693 PDF pages
- 589 extracted sections
- 1,250 searchable text segments

The implementation uses local dense and sparse retrieval, reranking, Qwen2.5-1.5B-Instruct generation through llama.cpp, claim validation, NLI-based verification, and evidence-aware abstention.

This is a research implementation and reproducibility release, not a claim of production-grade reliability or a general-purpose scholarly search product.

## 2. Evaluation freeze and reproducibility

The active operational evaluation freeze is V2.

| Item | Frozen value |
|---|---:|
| Dataset | `data/eval/questions.jsonl` |
| Total questions | 112 |
| Development questions | 73 |
| TEST questions | 39 |
| Configuration | `config/config.win.topn.yaml` |
| Freeze manifest | `config/FROZEN_V2.json` |
| TEST run documentation | `docs/V2_TEST_RUN_NOTE.md` |

The freeze manifest records the dataset and configuration SHA-256 hashes, model identifier, context-token budget, evaluated systems, and relevant evaluation caveats.

The V2 freeze is an operational reproducibility freeze. It is **not a prospective confirmatory evaluation**: all 39 questions in its TEST partition had appeared in an earlier 42-question TEST cohort. Results must therefore be interpreted as revised, post-exposure evaluation results rather than evidence from an untouched held-out test set.

The repository also retains the earlier V1 freeze and historical validation-amendment records. These records are preserved for provenance and should not be confused with the active V2 dataset.

## 3. Evaluation interpretation

The paper and README document the reported retrieval, claim-presentation, human-audit, and statistical results.

Interpret those results within the following boundaries:

- The evaluation uses one compact generator and one fixed 40-paper corpus.
- The active V2 TEST set is post-exposure, not an untouched prospective test set.
- The retrieval analysis uses a small core cohort; the sensitivity cohort is reported separately.
- The evaluated systems are cumulative configurations, not a factorial experiment isolating every component.
- NLI thresholds and premise construction were not calibrated on an untouched independent dataset.
- Human claim-audit support labels do not establish the general factual truth of every generated claim.
- Latency measurements are descriptive and hardware-dependent.
- The results do not establish general reliability across scholarly domains, corpora, or hardware.

For detailed results and limitations, see the corresponding sections of `README.md` and `docs/PREREGISTRATION.md`.

## 4. Privacy and local execution

The application and inference workflow are designed for local execution. The repository does not establish formal privacy guarantees.

In particular, the study did not include packet-capture verification, a formal threat model, or encryption-at-rest verification. Local execution and offline configuration alone do not guarantee confidentiality. Local files, logs, backups, the host operating system, and configuration errors may still expose data.

Do not interpret the project title or local-execution design as proof of independently verified privacy or network isolation.

## 5. Data and model availability

The research corpus consists of academic-paper PDFs used in the study. The PDFs and model weights are not included in this repository.

Users must obtain any source documents and model files independently and ensure they have the necessary rights to use them. See `README.md` for setup requirements and execution instructions.

## 6. Repository contents and exclusions

The repository provides source code, configuration, tests, evaluation utilities, and research documentation.

Private annotation material, temporary working files, local preservation archives, and intermediate candidate artifacts are not intended to form part of the public release snapshot.

Some files may have existed in earlier Git commits. Removing a file from the current repository snapshot does not remove its earlier versions from Git history.

## 7. Setup, execution, and tests

Refer to `README.md` for the supported environment, local model-server preparation, corpus-index construction, application execution, and test commands.

The automated test suite was run during finalisation:

- **107 passed**
- **1 skipped**

This test result records the state tested during repository finalisation; it does not independently validate research claims, evaluation labels, or performance on other datasets and hardware.

## 8. Research and implementation limitations

This repository accompanies a bounded empirical study. It does not claim:
- A novel retrieval or NLI algorithm.
- Generalisation to arbitrary academic collections.
- Independently verified end-to-end privacy.
- Production-grade factual reliability.
- A prospective, untouched confirmatory TEST evaluation.

Future work should include evaluation on independently collected and untouched test data, broader corpora and domains, stronger privacy verification, and further robustness testing.

## 9. Primary documentation

- `README.md` — project overview, architecture, results, limitations, setup, and repository structure.
- `docs/PREREGISTRATION.md` — evaluation protocol and amendments.
- `config/FROZEN_V2.json` — active operational V2 freeze manifest.
- `docs/V2_TEST_RUN_NOTE.md` — V2 TEST freeze and exposure caveats.
- `docs/POST_RUN_VALIDATION_AMENDMENT.md` and `docs/POST_RUN_VALIDATION_AMENDMENT_v2.md` — historical validation and provenance records.

---

This document describes the repository state and evaluation records; it does not constitute a new experiment, a new evaluation, or an independent validation of the submitted paper.
