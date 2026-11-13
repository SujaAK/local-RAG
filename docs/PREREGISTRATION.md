# Test-Set Evaluation Protocol

**Protocol date:** 2026-11-09
**Protocol status:** Written after the development-set pilot and before any test-set evaluation. This is not a prospective preregistration of the development experiments.

## 1. Question set and gold labels

- Questions: `data/eval/questions.jsonl`
- SHA-256: `54B2EC88631830B55E300B37DC03BD0D961024A7D9C17F8A03673DFBE6AC5F58`
- Annotated claims: `data/eval/claims_annotated.jsonl`
- SHA-256: `3AD5A04A4E3241117B24869D57EAAA3A529E05ED1E9E01E63FBD0E5BB581E8C8`

The current dataset contains 23 development questions: 19 single-hop and 4 unanswerable. No held-out test questions are currently available in the reported dataset.

## 2. Final configuration and thresholds

- Primary configuration: `config/config.win.topn.yaml`
- SHA-256: `0E731E561D5181F105518E516E8CE2A051B769D9DD0516ECD4499F22807FE249`
- Audit configuration: `config/config.win.audit.yaml`
- SHA-256: `A02BD8F95F74E84C53D32A35DC67E354B7660F5F3853F490E59593CA9A8F4B6E`
- Dependency snapshot: `requirements.lock`
- SHA-256: `638D4B0826CC74C362628F0D24E2AEF7603A42200BF12059D96E0A1EDC484DEC`

Thresholds and settings:

- Entailment threshold (`tau_entail`): 0.70
- Contradiction threshold (`tau_contra`): 0.50
- Minimum supported fraction: 0.50
- Chunk size: 384 tokens
- Chunk overlap: 48 tokens
- Embedding model: `all-MiniLM-L6-v2`
- Verification model: `cross-encoder/nli-deberta-v3-base`
- Premise mode: `top_n`
- Generator: Qwen 2.5 1.5B Instruct, Q4_K_M
- Temperature: 0
- Random seed: 42

## 3. Minimum meaningful differences

The following are project-specific decision thresholds, not established scientific standards:

- Verification is considered potentially useful if it lowers the unsupported-claim rate by at least 10 percentage points while reducing claim coverage by no more than 20 percentage points.
- Hypergraph retrieval will only be considered for retention if it improves multi-hop recall by at least 5 percentage points at no more than twice the baseline latency.

These criteria will be interpreted cautiously given the small development dataset.

## 4. Hypergraph pilot

Hypergraph evaluation is deferred. No precision threshold is claimed because a qualifying pilot has not yet been conducted. No conclusion about hypergraph effectiveness will be drawn from the current experiments.

## 5. Statistical analysis

- Paired bootstrap by question.
- 10,000 resamples.
- Holm correction across ablation comparisons.
- Report effect sizes and 95% confidence intervals.
- Treat results from the 23-question development set as exploratory.
- Do not claim test-set generalization without a separate held-out evaluation.

## 6. Interpretation safeguards

- Raw validator failure rate is not equivalent to factual hallucination rate.
- Claim coverage is not equivalent to answer coverage.
- Automated NLI verification is not independent human factual assessment.
- The AI-assisted audit must not be presented as a completed independent human audit.
- Any deviation from this protocol must be documented and explained.

## 7. Dataset Expansion and Protocol Amendment

**Amendment date:** 2026-11-12
**Dataset version:** v1 (frozen)
**Status:** Expanded dataset created and structurally validated; held-out evaluation pending.

The original 23-question development dataset was expanded to 123 questions. The original protocol and its historical results are retained unchanged.

### 7.1 Frozen dataset

- Working dataset: `data/eval/questions.jsonl`
- Frozen evaluation dataset: `data/eval/questions_v1_frozen.jsonl`
- SHA-256: `90512DE28967FF1EEFEF0BE6AAE2ED2D77A386013BFD363EF2A2AD9E111B7025`
- Development questions: 73
- Held-out test questions: 50
- Total questions: 123

The frozen copy was verified to have the same SHA-256 as the working dataset.

### 7.2 Question-family distribution

| Question family | Count |
|---|---:|
| Single-hop | 44 |
| Multi-hop | 20 |
| Conflicting evidence | 15 |
| Insufficient evidence | 15 |
| Unanswerable | 19 |
| Numerical/methodological/comparative | 10 |
| **Total** | **123** |

The `category` field preserves these six distinctions. The existing checker uses broader `type` values for compatibility.

### 7.3 Evaluation safeguards

- The frozen dataset must not be modified.
- Development questions may be used for experimentation and configuration selection.
- Test questions must not be used for prompt tuning, threshold selection, retrieval tuning, or model selection.
- Final test evaluation must take place only after configurations and evaluation procedures are fixed.
- Results must report development and test performance separately.
- Any deviations from these safeguards must be disclosed.

### 7.4 Validation and annotation status

The repository question checker reported 123 questions, zero errors, and zero warnings.

A semantic review was reported as completed. This review does not constitute independent two-annotator validation or establish inter-annotator agreement.

The expanded dataset is a subsequent amendment to the original protocol, not a prospective preregistration of the expanded development experiments.

## 8. Single-Annotator Human Citation Audit

**Amendment date:** 2026-11-13
**Status:** Audit design specified after completion of the expanded development evaluation and before human annotation.

### 8.1 Audit population and selection

The audit will examine claims generated in the completed expanded development run:

`runs/20261112-212827-expanded-dev-v1`

The audit population is restricted to questions for which all five systems generated at least one claim. These 24 matched questions are:

`q003, q005, q006, q010, q011, q012, q013, q014, q016, q017, q018, q022, q026, q027, q028, q033, q050, q054, q055, q057, q074, q085, q114, q118`

All generated claims from these questions will be included. No random claim sampling will be performed.

| System | Claims |
|---|---:|
| S0 | 43 |
| S1 | 42 |
| S2 | 42 |
| S3 | 33 |
| S3R | 34 |
| **Total** | **194** |

Each system contributes claims from the same 24 questions. The audit therefore supports matched comparisons on this subset. It does not estimate citation quality over the complete 500-claim pool or over all 73 development questions.

### 8.2 Annotation procedure

One human annotator will independently inspect each claim and its cited evidence and assign exactly one label:

- **Supported:** The cited evidence adequately supports the claim.
- **Partly:** The evidence supports only part of the claim, or the claim overstates what the evidence establishes.
- **Unsupported:** The cited evidence does not adequately support the claim, but does not directly contradict it.
- **Contradicted:** The cited evidence directly conflicts with the claim.

The annotation sheet will conceal system identity, model identity, question ID, and automatic evaluation labels. These identifiers will be retained in a separate private audit key.

The annotator will complete all 194 claims. No second annotator or independent adjudication is part of this audit.

### 8.3 Outcomes and statistical analysis

The primary outcome is the unsupported/contradicted claim rate, counting `Unsupported` and `Contradicted` as failures.

The audit will also report the proportions of all four annotation categories separately. A secondary partial-or-worse rate will count Partly, Unsupported, and Contradicted as failures.

For each system, claim-level outcomes will first be aggregated within each question. The primary system-level estimate will then be the unweighted mean of the question-level rates across the 24 matched questions.

Uncertainty intervals will be calculated using bootstrap resampling of questions, with 10,000 resamples. System comparisons will use the same question resamples to preserve the matched-question structure. Any multiple-comparison correction and comparison details will be reported with the results.

### 8.4 Limitations and reporting

- This is a single-annotator human citation audit.
- Inter-annotator agreement, Cohen's kappa, and independent adjudication will not be reported.
- Human labels are judgments about the supplied cited evidence, not proof of the overall truth or falsity of a claim.
- Results are limited to the 24 matched development questions and must not be generalized automatically to the full claim pool or held-out test set.
- The audit design was specified after the development run; it is a documented protocol amendment, not a prospective preregistration.
- No test-set results will be used to select or modify the audit procedure.

## 9. Correction: Actual Two-Annotator Audit Procedure

**Amendment date:** 2026-11-13
**Status:** Correction recorded after completion of independent annotation and consensus resolution.

### 9.1 Correction to the planned procedure

Section 8 described a single-annotator procedure. The actual audit was conducted with two annotators who independently labelled all 194 claims using the four predefined categories: Supported, Partly, Unsupported, and Contradicted.

Accordingly, the single-annotator statements in Sections 8.2 and 8.4 do not describe the procedure that was actually completed. This correction documents the actual procedure and does not change the audit population, labels, outcomes, or statistical analysis specified in Sections 8.1 and 8.3.

### 9.2 Independent annotation and agreement

Both annotators independently labelled the same 194 claims. Their sheets were matched by audit ID and checked for identical claim text and cited evidence before agreement was calculated.

- Exact agreement: 191 of 194 claims (98.45%).
- Cohen's kappa: 0.969476.
- Disagreements: 3 claims, identified as audit IDs `a0038`, `a0072`, and `a0185`.

All three disagreements concerned the same claim text:

> As the difficulty increases, the performance of existing LLMs and RAG-based methods exhibited significant declines.

Annotator 1 assigned Partly to all three claims; Annotator 2 assigned Supported to all three.

### 9.3 Consensus resolution and analysis labels

The annotators discussed all three disagreements and deliberately resolved each as Partly. The final annotated sheet records Annotator 1's original labels, with the three disagreements retained as Partly following consensus discussion.

The final consensus labels, rather than either annotator's unreconciled labels, were used for the primary system-level citation audit and paired comparisons. Inter-annotator agreement was calculated from the two independent annotation sheets before consensus resolution.

Annotator 2's independent original sheet is retained separately as audit_sheet_annotator2.csv. The final sheet, audit_sheet_annotated.csv, contains Annotator 1's submitted labels and the final consensus labels; these are identical because all three disagreements were resolved to Annotator 1's Partly labels.

### 9.4 Reporting clarification

The audit is reported as a two-annotator independent annotation process followed by discussion-based consensus resolution. Raw agreement and Cohen's kappa are reported as measures of inter-annotator agreement.

The audit remains limited to the 194 claims from the 24 matched development questions. It remains a post-run protocol amendment and does not constitute a prospective two-annotator preregistration.

## 10. Post-Run Statistical Analysis Correction

**Amendment date:** 2026-11-13
**Status:** Post-run correction, recorded after the initial audit scoring and review of the statistical procedure.

### 10.1 Reason for correction

The initial implementation derived comparison p-values from the proportion of paired-bootstrap means falling on either side of zero. This is not an appropriately calibrated null-hypothesis test. The inferential p-value calculation was therefore replaced with a paired sign-flip permutation test.

This was a methodological correction made after the initial results had been examined. It was not part of the original prospective analysis specification. The resulting p-values must therefore be interpreted as exploratory, not as prospectively preregistered confirmatory evidence.

### 10.2 Final statistical procedure

The final analysis uses:

- **Analysis unit:** The question, with the same 24 matched questions used for every system.
- **Effect estimate:** The mean paired difference in question-level primary outcome rates, calculated as the second system minus the first.
- **95% confidence intervals:** Percentile bootstrap intervals using 10,000 resamples of questions, preserving the paired-question structure.
- **Comparison p-values:** Two-sided paired sign-flip permutation tests using 100,000 Monte Carlo sign flips per comparison.
- **Monte Carlo calculation:** The p-value uses the plus-one correction: (extreme permutations + 1) / (100,000 + 1).
- **Multiple comparisons:** Holm-Bonferroni correction across all 10 pairwise system comparisons.

The sign-flip test relies on the null assumption that the paired differences are exchangeable under sign reversal (equivalently, a symmetric null distribution of paired differences). The permutation p-values are Monte Carlo estimates, not exact enumeration of all possible sign assignments.

### 10.3 Reporting and limitations

The bootstrap confidence intervals and permutation p-values answer different statistical questions and must be reported as such. Holm-adjusted p-values are reported alongside the unadjusted permutation p-values.

Because this correction was made after the initial results were examined, the inferential results are exploratory. The correction does not remove the limitations arising from the post-run audit design, the 24-question sample, or the assumptions of the permutation test.

This section supersedes the earlier description of the paired-comparison p-value procedure in Section 8.3 and the statement in Section 9.1 that the statistical analysis remained unchanged. The annotation labels, consensus procedure, audit population, primary outcome, and bootstrap confidence-interval procedure were not changed by this correction.


## 11. Final Held-Out TEST Evaluation Freeze

**Freeze date:** To be recorded upon approval  
**Status:** Proposed; TEST evaluation has not been authorized or performed.

### 11.1 Frozen evaluation artifacts

The following artifacts define the held-out evaluation:

- **Dataset:** `data/eval/questions_v1_frozen.jsonl`
- **Dataset SHA-256:** `90512DE28967FF1EEFEF0BE6AAE2ED2D77A386013BFD363EF2A2AD9E111B7025`
- **Development questions:** 73
- **Held-out TEST questions:** 50
- **Primary configuration:** `config/config.win.topn.yaml`
- **Configuration file SHA-256:** `0E731E561D5181F105518E516E8CE2A051B769D9DD0516ECD4499F22807FE249`
- **Resolved configuration hash:** `a7a72e0b7a71f2deeac246658f7c446e281f77b9907844e1dab3d651961f08ae`
- **Corpus SHA-256:** `41b34c23393be550bbfa36bc60d47ca94b1647eb01beb0b1b078f927bdc91cc3`
- **Dependency snapshot:** `requirements.lock`
- **Dependency snapshot SHA-256:** `638D4B0826CC74C362628F0D24E2AEF7603A42200BF12059D96E0A1EDC484DEC`

The primary configuration reproduces the configuration hash recorded in the expanded DEV run. The corpus hash also matches that run.

### 11.2 Evaluation implementation

The expanded DEV evaluation used commit 2641711. The finalized TEST evaluation implementation is committed at 819ff3c — Harden evaluation checkpoints and citation audit. The latter includes evaluation checkpoint/resume and citation-audit/statistical-analysis hardening. This implementation change is disclosed rather than treated as an identical-code replication.

The TEST evaluation will use the five systems evaluated during DEV:

`S0, S1, S2, S3, S3R`

The generator, retrieval, verification settings, and thresholds will remain those defined by the frozen primary configuration. The later `config.win.v2.yaml` configuration will not be substituted for the primary configuration.

### 11.3 TEST safeguards

- The 50 held-out TEST questions must not be used for configuration selection, prompt modification, threshold tuning, retrieval tuning, or model selection.
- The frozen dataset and primary configuration must not be modified during TEST evaluation.
- The evaluation must use the recorded corpus, dependency snapshot, and model identity.
- Any environmental or implementation deviation must be recorded and explained.
- TEST results must be reported separately from DEV results.
- No TEST result may be used to revise the evaluation protocol and then reported as confirmatory evidence from the same TEST set.

### 11.4 Historical record

This amendment supplements the original protocol and subsequent amendments. It does not retrospectively change the original protocol date, historical configuration hashes, development results, annotation procedures, or post-run statistical corrections.

The TEST evaluation remains pending until the formal freeze is approved and the repository freeze gate is activated.