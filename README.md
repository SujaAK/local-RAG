# Privacy-Preserving Local RAG for Academic Literature Review

A fully local Retrieval-Augmented Generation (RAG) system for answering questions about a fixed collection of academic papers. The system retrieves scholarly evidence, generates structured claims with citations, applies deterministic validation and Natural Language Inference (NLI), and abstains when evidence support is insufficient.

This repository accompanies the submitted paper:

**Local Retrieval Augmented Generation for Scholarly Literature on Low Resource Hardware**

Suja Akhter  
Computer Engineering, Jamia Millia Islamia, New Delhi, India  
INDIACom-2027

---

## 1. Project overview

The project investigates whether a compact language model can support an evidence-constrained scholarly RAG workflow on CPU-only hardware.

The implementation uses:

- 40 academic papers.
- 693 PDF pages.
- 589 extracted sections.
- 1,250 searchable text segments.
- `all-MiniLM-L6-v2` for dense embeddings.
- FAISS for dense retrieval.
- BM25 and Reciprocal Rank Fusion (RRF) for hybrid retrieval.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.
- Qwen2.5-1.5B-Instruct in Q4_K_M GGUF format for generation.
- `nli-deberta-v3-base` for claim verification.
- `llama.cpp` for local language-model inference.

The system was developed and evaluated on Windows 11 using CPU-only hardware with approximately 7.6 GB RAM.

**Research scope:** This is an empirical investigation of an implemented local RAG system. It does not introduce a novel retrieval or NLI algorithm.

## 2. System architecture

The implementation consists of the following stages:

1. PDF ingestion, text extraction and metadata processing.
2. Text segmentation and overlapping chunk construction.
3. Dense embedding generation and FAISS indexing.
4. Hybrid retrieval using dense search and BM25.
5. Reciprocal Rank Fusion and neural reranking.
6. Evidence selection and context packing.
7. Structured claim generation.
8. Deterministic validation of citations, numerical values and verbatim text.
9. NLI-based claim verification.
10. Abstention and citation repair.
11. Local CLI and Streamlit interfaces.

The five investigated systems are cumulative.

| System | Functionality |
|---|---|
| S0 | Dense retrieval and free-text generation |
| S1 | S0 plus BM25, RRF and neural reranking |
| S2 | S1 plus structured claims and deterministic validation V1–V4 |
| S3 | S2 plus NLI verification and abstention |
| S3R | S3 plus citation repair |

Optional encryption-at-rest and hypergraph retrieval functionality is available in the implementation but was not activated in the five evaluated systems.

## 3. Research results

The submitted paper reports a 30-question core evaluation cohort and a separate nine-question sensitivity cohort.

The core cohort contains 15 expected-answerable and 15 expected-abstention questions. Thirteen answerable questions have indexable gold evidence and contribute to retrieval metrics.

### Retrieval performance

| System | Recall@5 | Recall@10 | AllGold@5 | AllGold@10 |
|---|---:|---:|---:|---:|
| S0 | 0.538 | 0.769 | 0.462 | 0.615 |
| S1 | 0.769 | 0.923 | 0.615 | 0.846 |

S1 improved observed Recall@5 by 0.231 compared with S0. However, the retrieval differences were not statistically significant following Holm correction.

S1–S3R use the same retrieval method, so their retrieval metrics are identical by design.

### Claim presentation and answering

| System | Claim presentation rate | Questions answered | Answer rate |
|---|---:|---:|---:|
| S0 | 1.000 | 30/30 | 1.000 |
| S1 | 1.000 | 29/30 | 0.967 |
| S2 | 0.738 | 23/30 | 0.767 |
| S3 | 0.138 | 6/30 | 0.200 |
| S3R | 0.245 | 10/30 | 0.333 |

NLI verification substantially reduced the number of claims presented and questions answered. Citation repair recovered some output, but the observed increases were not statistically significant after correction.

### Human claim audit

The human audit covered 224 distinct claim records across the five systems.

Exact inter-annotator agreement was 87.50%, with Cohen's kappa of 0.786790.

Among the structured systems:

| System | Strictly supported claims | Strict support proportion |
|---|---:|---:|
| S2 | 23/73 | 31.5% |
| S3 | 23/74 | 31.1% |
| S3R | 32/74 | 43.2% |

S3R achieved the highest strict-support proportion among the structured systems. However, 32 S3R claims remained Unsupported and one was Contradicted.

These figures measure claim-to-evidence support, not overall answer accuracy, completeness or usefulness.

### Statistical interpretation

The paper uses question-level bootstrap confidence intervals, paired comparisons and Holm correction across predefined comparison families.

The observed retrieval improvements and citation-repair improvements should not be presented as statistically established enhancements.

## 4. Important evaluation limitations

The evaluation must be interpreted within its actual design.

- The active V2 dataset contains 112 questions: 73 development and 39 TEST.
- All 39 TEST identifiers had already appeared in an earlier 42-question TEST cohort.
- Consequently, the reported TEST investigation is post-exposure, not a fresh prospective held-out evaluation.
- The retrieval analysis uses a relatively small core cohort of 13 questions.
- The nine-question sensitivity cohort is analysed separately.
- The five system configurations are cumulative rather than a full factorial experiment.
- One 1.5B generator and one 40-paper corpus were investigated.
- NLI thresholds and premise-construction rules were not calibrated on an untouched dataset.
- Human claim auditing measures support by cited evidence, not general factual truth.
- Latency figures are descriptive and do not establish controlled hardware-efficiency comparisons.

The results do not establish generalised scholarly RAG reliability or verified privacy.

## 5. Privacy and local execution

The application is designed for local processing.

The implementation includes an in-process offline guard and optional encryption-at-rest functionality.

However, local execution and offline configuration do not independently guarantee confidentiality.

The submitted investigation did not enable encryption-at-rest, conduct packet-capture testing or complete a formal threat-model assessment.

Potential exposure through local files, backups, logs, a compromised host, configuration errors and model-server processes remains relevant.

Do not describe this project as providing verified privacy or complete network isolation.

## 6. Requirements

- Python 3.11 or later.
- A local `llama.cpp` model server.
- Locally available embedding, reranking and verification models.
- Qwen2.5-1.5B-Instruct Q4_K_M GGUF model.
- Sufficient RAM and disk space for the model, corpus and indexes.

The reported experiments used Windows 11 and CPU-only inference.

## 7. Setup and execution

### Create the Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For CPU-only PyTorch installations, install the appropriate CPU build before installing the remaining dependencies.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For exact dependency reproduction, use the repository's `requirements.lock`.

### Prepare the local model server

Start `llama-server` with the required Qwen2.5-1.5B-Instruct Q4_K_M GGUF model.

```powershell
llama-server -m "C:\path\to\qwen2.5-1.5b-instruct-q4_k_m.gguf" --port 8080 -c 4096
```

### Build the local corpus index

```powershell
python -m src.cli build --force
```

### Run the application

```powershell
python -m src.cli ask "What chunk sizes do the papers compare?" --system S3R
streamlit run app/streamlit_app.py
```

### Run automated tests

```powershell
python -m pytest tests -q
```

## 8. Evaluation and reproducibility

The repository preserves the historical V1 evaluation freeze and the later operational V2 freeze.

The V2 freeze records:

- Dataset: `data/eval/questions.jsonl`
- Configuration: `config/config.win.topn.yaml`
- Freeze record: `config/FROZEN_V2.json`
- Dataset size: 112 questions.
- Development questions: 73.
- TEST questions: 39.
- Context budget: 1,800 tokens.

The TEST runner checks the recorded dataset and configuration SHA-256 hashes and expected dataset counts before allowing execution.

The V2 freeze is an operational reproducibility record. It must not be represented as an untouched prospective confirmatory test.

For the submitted paper's reported results, use the archived run records, manifests and outputs associated with the reported run rather than assuming a new execution will reproduce every environmental detail.

A new TEST execution, where permitted by the freeze gate, remains a post-exposure re-evaluation.

November 19–20, 2026: A 115-question V2 primary candidate (73 DEV, 42 TEST) was documented and source-verified. Its amendments include AI-assisted source re-verification and subsequent computational reproduction of archived retrieval and NLI metrics. These checks were not independent human approval or a new prospective evaluation.

November 24, 2026: The 115-question candidate was superseded by the operational V2 freeze: 112 questions (73 DEV, 39 TEST). The corresponding dataset and configuration hashes are recorded in config/FROZEN_V2.json.


## 9. Repository structure

| Directory | Purpose |
|---|---|
| `app/` | Streamlit application |
| `config/` | System and evaluation configurations, freeze records |
| `docs/` | Research protocol, methodology and documentation |
| `eval/` | Evaluation runner, metrics, reporting and audit utilities |
| `scripts/` | Setup, corpus and evaluation utilities |
| `src/` | Core RAG implementation |
| `tests/` | Automated tests |
| `data/` | Evaluation data and local corpus-related material |
| `runs/` | Local experiment outputs |
| `logs/` | Local application and experiment logs |
| `backups/` | Historical local recovery material |

The `runs/`, `logs/`, local indexes, backups and working artifacts should not automatically be treated as public release material.

## 10. Data and code availability

Source code is available at:

https://github.com/SujaAK/local-RAG

The 40 source PDFs are subject to their respective copyright and licence terms and are not redistributed in this repository.

Model weights are also excluded.

The accompanying research package and archived experimental evidence should be retained in accordance with the applicable source licences and privacy considerations.

## 11. Future work

Potential extensions identified by the research include:

- Prospective evaluation using a new question set frozen before system outputs are examined.
- Independent checking of gold evidence.
- Larger and more diverse scholarly corpora.
- Controlled experiments isolating individual retrieval components.
- Evaluation across different model sizes.
- Calibration of NLI thresholds on development data.
- More complete recording of execution commands, cache state, resource use and model-weight hashes.
- Explicit privacy threat modelling, network testing and measured storage protection.

## 12. Author

**Suja Akhter**  
Computer Engineering  
Jamia Millia Islamia  
New Delhi, India

This work was conducted independently at the individual student level. Institutional affiliation does not imply institutional endorsement.
