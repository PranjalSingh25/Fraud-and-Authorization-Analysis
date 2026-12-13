# Drift check

The model is frozen at the Phase 3 fit. Each month of the test file is compared
with the validation block on the score and on the features the model uses.

- Months checked: 2020-07 to 2020-12
- Reference: validation block, 198,982 transactions
- Metric: PSI over decile bins, warning at 0.10, drift at 0.25
- Highest score PSI: 0.014 in 2020-12
- Highest feature PSI: spend_last_24h at 0.427 in 2020-12

| Month | Rows | Score PSI | KS | Highest feature PSI | Status | Recall | False declines | Net |
|---|---|---|---|---|---|---|---|---|
| 2020-07 | 85,848 | 0.002 | 0.019 | spend_last_24h 0.017 | stable | 85.7% | 0.89% | $132,387 |
| 2020-08 | 88,759 | 0.001 | 0.015 | spend_last_24h 0.021 | stable | 90.1% | 0.93% | $177,716 |
| 2020-09 | 69,533 | 0.001 | 0.014 | age 0.003 | stable | 89.7% | 0.98% | $176,991 |
| 2020-10 | 69,348 | 0.001 | 0.014 | spend_last_24h 0.011 | stable | 88.8% | 1.02% | $169,458 |
| 2020-11 | 72,635 | 0.003 | 0.024 | age 0.003 | stable | 90.1% | 0.91% | $128,690 |
| 2020-12 | 139,538 | 0.014 | 0.031 | spend_last_24h 0.427 | drift | 84.9% | 0.86% | $106,684 |

PSI is a monitoring convention, not a hypothesis test. A value under 0.10 means
the bins still hold roughly the share they held on validation. The test file is
synthetic and drawn from one generator, so a stable month here is weaker evidence
than the same chart would be on real traffic.

The operating point uses the Phase 3 threshold, frozen at a 1% false-decline rate
on validation. It is shown so that a score shift becomes a change in declines and
recall rather than a number on its own.
