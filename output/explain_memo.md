# Why the model declines

The Phase 3 gradient-boosting model is loaded from `data\models\hist_gradient_boosting.joblib` (scikit-learn
1.6.1) and checked against the stored test scores before any explanation is
produced. Each split along a row's path credits the split feature with the change in
the raw score between the parent and child node. The credits plus the baseline add
up to the model's raw score.

TreeSHAP was tried first and rejected. On this scikit-learn version its base value for
a HistGradientBoostingClassifier disagreed with the model's own baseline by a wide
margin, so its attributions could not be trusted.

- Validation sample for the global view: 5,000 rows
- Declines explained: 8,230, at the combined policy threshold 0.00981
- Additivity check: baseline -5.15, largest gap 2.6e-11

## Global view

On a validation sample, each reason family is shuffled as a block and average precision
is recomputed. The drop is in points. Shuffling a family removes any information it
carried while keeping its own columns together.

| Reason family | Features | Mean AP drop | Std | Share |
|---|---|---|---|---|
| amount | amt, log_amt, amt_ratio | 0.7049 | 0.0030 | 31.2% |
| merchant category | category | 0.5869 | 0.0075 | 26.0% |
| cardholder age | age | 0.2685 | 0.0461 | 11.9% |
| geography | city_pop, city_size_band | 0.2311 | 0.0721 | 10.2% |
| recent spend | spend_last_24h | 0.1785 | 0.0160 | 7.9% |
| time of day | hour, dow, is_night | 0.1623 | 0.0256 | 7.2% |
| transaction velocity | txn_last_1h, txn_last_24h, n_prior, secs_since_last | 0.1273 | 0.0072 | 5.6% |
| distance from home | merch_km_from_home | -0.0591 | 0.0250 | 0.0% |

Amount carries the largest share at 31.2%.
The next families are merchant category 26.0%, cardholder age 11.9%, geography 10.2%, recent spend 7.9%. The share divides each drop by the sum of the
positive drops, so it reads as relative importance on this sample. A family whose
shuffled drop is negative adds no share, which happened to distance from home.

## Local view

Every declined transaction gets its three strongest positive contributions as a short
reason string. The first reason across the declines is: amount 5,723, recent spend 904, time of day 492, transaction velocity 312, cardholder age 284, geography 231, merchant category 222, distance from home 60.

Three of the highest-scoring declines:

- eedef2cebc9e8d25f6f4bfeac0138728, $859, score 1.0000: 4 transactions in the prior 24h; $2,655 spent in the prior 24h; age 47
- fbd68d7484cff5dd94ff62e987cf7c1b, $39, score 1.0000: age 26; city population 5,341; 3 transactions in the prior 24h
- a9605942c1c72383eae209d343b2ca5b, $986, score 1.0000: $1,669 spent in the prior 24h; age 47; hour 23:00

The most common first reason is amount, on 69.5% of the
declines. When it is amount, that is the same fact the Phase 4 $500 override acts
on, and a reason code that says so is honest even when it is unsurprising.

## Limits

- The path method explains this model's score. It is not a causal statement about
  fraud, and correlated features can split or share a movement.
- The explanation runs on the serialized artifact, pinned to scikit-learn 1.6.1.
  The path method reads private tree fields, so a different version can change the
  attribution code or the model format. The script refuses a version mismatch instead
  of guessing.
- The raw scores are extremely confident, so probability differences saturate near 0
  and 1. The shares remain readable where the probabilities do not.
- The reason strings are review aids. They are not adverse-action notices and have not
  been checked against any regulatory wording.
