# V2 TEST Run Note

This record freezes the operational V2 dataset and configuration for reproducibility. It does not retroactively constitute a prospective preregistration or independent human approval.

- Dataset: `data/eval/questions.jsonl` (112 rows; 73 DEV, 39 TEST)
- Dataset SHA-256: `d987a92380a37fe95bf5bf66a04a9647448964e11198e0006928c89f5b08c1fd`
- Configuration SHA-256: `04b057c01efc607debc6b14a09e0734e04acbe6e223c15646431ef79b1373c27`
- Git commit at freeze: `0f3226701da2650a7f5e630de1d43a5b4e06abef`; working tree contained uncommitted changes.
- Systems: S0, S1, S2, S3, S3R.
- Sensitivity-only TEST questions: q037, q039, q043, q044, q046, q060, q064, q065.

## Prior TEST exposure

The 39 current TEST question IDs were all present in a previously executed 42-question TEST cohort. Accordingly, this V2 run must be reported as a revised post-run evaluation, not as a fresh untouched confirmatory test. The V1 freeze marker and V1 artifacts remain unchanged.
