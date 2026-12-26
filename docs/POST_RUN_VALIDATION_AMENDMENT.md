# Post-run validation amendment — candidate v2

Date: 2026-11-19

This is a **post-run validation amendment**, not a prospective preregistration. The original frozen v1 dataset (SHA-256 `90512DE28967FF1EEFEF0BE6AAE2ED2D77A386013BFD363EF2A2AD9E111B7025`) and original run `20261114-112623` remain unchanged.

## Primary-cohort rule

A TEST question is excluded from the primary cohort when its complete reference-answer proposition is already represented in one or more development questions. Reuse of a source sentence alone is not sufficient for exclusion; partial evidence overlap is flagged and disclosed. Applying this rule excludes q040, q047, q059, q061, q077 and q078. The false-premise probes q041 and q098 remain documented in the all-item adjudication record but are excluded from the active primary dataset and valid-question denominators. This leaves **42 primary-candidate TEST questions** (73 development + 42 TEST = 115 rows).

## Question wording alignment

Eighteen TEST items were reworded after the original model run. Two (q040, q077) are also excluded from the primary cohort as development duplicates; the remaining **16 primary-candidate items require new outputs**. The current-run matched analysis therefore uses only the **26 primary questions whose wording is unchanged**. The revised questions must not be scored against the old outputs.

## Retrieval eligibility

q060, q063 and q119 remain eligible for generation/claim analysis but are excluded from retrieval metrics because one or more gold spans are not present in the indexed chunk set. The primary-candidate retrieval cohort is therefore limited to answerable questions with indexable gold evidence. q062's duplicate gold entries were removed. q067, q077 and q083 have corrected chunk references and evidence additions.

## Dependence and task taxonomy

q077-q078 are one development-overlap cluster and excluded from the primary cohort. q079-q083 are a related reranking/small-model comparison cluster; q082 is insufficient evidence, not conflict. No genuine conflicting-evidence items remain. q065 is multi-part single-document, not multi-hop. q062 is the only weak same-document chain; no cross-document multi-hop claim is supported.

## Human and AI review provenance

The nine-item AI-assisted source re-verification was completed by an AI adjudicator (identified in the workbook as Claude). It re-verified source material but cannot be described as an independent human review or co-signature. The original claim-level audit by A1/A2 remains separate.

## Dataset hashes

- Primary candidate dataset (73 dev + 42 TEST): `BE901A1DB9DE02087190F7DE075B5B3FAFA6CE7F5A82E9575CE4F96AE3A89D62`
- All-item adjudicated candidate (73 dev + 50 TEST): `39051E0B2996EF75C1A64FDBEE83E7B62D0C45432D6DA1318214D67F94D3DD6D`
- Original-run matched primary subset (26 TEST): `071A74B2E777EECAA55D06D03E740D070FBD4DADD06084B49CBCB746D61EA668`

These are candidate artifacts. Do not overwrite v1 or call this amendment a new prospective preregistration.
