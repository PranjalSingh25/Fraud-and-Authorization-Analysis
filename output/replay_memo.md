# Replaying the decision policy

Phase 4 chose a policy and scored the test file once. This page freezes that policy
into a record, replays every test decision from the stored scores, and checks the
result against the Phase 4 summary. The same record is replayed twice and the
decision hashes must match.

A policy record holds the model name, the threshold, the amount floor, the four cost
assumptions and a hash of the feature list. The registry is append-only: a changed
threshold, floor or cost gets a new version and the older record is marked
superseded, while a rollback to an old fingerprint reactivates its record.

## Current versions

| Version | Policy | Threshold | Floor | Declines | False | Net USD | Decision hash |
|---|---|---|---|---|---|---|---|
| v1 | combined | 0.009806 | $500 | 8,230 | 6,250 | $997,685 | `c07e83916a5f` |
| v1 | model_cost_optimal | 0.008982 | $0 | 3,539 | 1,693 | $976,445 | `30260c7c3cbd` |
| v1 | model_fixed_fdr | 0.001180 | $0 | 7,024 | 5,124 | $955,350 | `acd7f6bb99b6` |

Every replay matched the Phase 4 summary: the largest gap is $0.00 on net savings, and the count gaps are zero.

## What versioning buys

A decision is auditable when the policy that made it can be named and rebuilt. The
fingerprint covers the inputs a reviewer would change, and the decision hash covers
the output, so a discrepancy is visible as a different hash rather than a quiet
drift in a report. The registry keeps the metrics from the first run of each record,
so a later run does not rewrite what an earlier policy did.

## Limits

- The replay reads stored scores. It checks the decision layer, and it does not prove
  that a refit would recreate the scores; the Phase 3 tests and the explanation page
  cover that part.
- The registry is a CSV in the repository, not an immutable store. It is append-only
  by convention, and a real audit trail would live somewhere that rejects edits.
- This is a simulated book with one held-out period. Replay shows the method, not the
  behaviour of a live authorization system.
