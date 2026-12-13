# Segment benchmark

Simulated card transactions, Sparkov dataset. The benchmark compares each segment
with the whole portfolio, not with a competitor.

- Book: 1,852,394 transactions, $5,121,413 of fraud.
- Portfolio fraud-value rate: 3.946% of spend.
- Size floor for ranking: 1,852 transactions.
- Annual figures divide two-year totals by two.

## Where the dollars sit above the portfolio rate

| Dimension | Above rate | Top segments | Excess per year | Lift | Share of gap | Corr |
|---|---|---|---|---|---|---|
| Cardholder age | 3 of 6 | 65+, 55-64, <25 | $365,768 | 1.4x, 1.5x, 1.3x | 100% | 0.94 |
| Amount band | 2 of 6 | $500+, $250-500 | $1,879,745 | 5.1x, 1.8x | 100% | 1.00 |
| Merchant category | 3 of 14 | shopping_net, misc_net, shopping_pos | $1,401,929 | 4.6x, 3.3x, 1.8x | 100% | 0.99 |
| City size | 3 of 5 | 10-50k, 200-500k, 500k+ | $31,825 | 1.1x, 1.1x, 1.0x | 100% | -0.30 |
| Hour of day | 6 of 24 | 22, 23, 01 | $1,346,952 | 5.5x, 5.3x, 1.5x | 90% | 0.67 |
| State | 27 of 49 | NY, OR, NE | $59,397 | 1.2x, 1.4x, 1.3x | 32% | 0.18 |
| Time of day | 1 of 2 | night 22-05 | $1,330,566 | 2.6x | 100% | n/a |

Lift is the segment's fraud-value rate divided by the portfolio's. Excess is
observed fraud dollars minus what the segment would carry at the portfolio rate.
The two columns need each other: a high lift on a small segment is not a priority.
Corr is the Spearman correlation of the segment ranking between the training and
test periods. A low value means the order would not hold next period.

## Reading the table

Closing a segment to the portfolio rate is a ceiling, not a forecast. The
generator created the concentration, so the gap shows where the data is unusual
and where a real issuer would look first, not what a programme would save.

Amount is the largest gap, and it is already an authorization lever: the $500+
band runs at 21.6% fraud, which is what the Phase 4 $500 override responds to.
Merchant category is the segmentable finding.

Dimensions overlap. A late-night online purchase appears in the category, hour and
time-band tables. Do not add the per-dimension totals together.

## Review order

1. Amount band. $500+, $250-500 carry $1,879,745 of excess value a year, 100% of the
   positive gap in that dimension.
2. Merchant category. shopping_net, misc_net, shopping_pos carry $1,401,929 of excess
   value a year, 100% of the positive gap in that dimension.
3. Hour of day. 22, 23, 01 carry $1,346,952 of excess value a year, 90% of the positive
   gap in that dimension.
4. State. The top three carry $59,397 a year, but the train/test rank correlation is
   0.18, so treat geography as a weak lever.

## Limits

- The data is synthetic and generated, so segment gaps are a property of the
  generator as much as of fraud behaviour.
- The train/test rank correlation is in the table above and in
  `output/tables/benchmark_summary.csv`. A low value means the ranking is not stable.
- A segment can be small and still pass the size floor. Check the transaction count
  before acting on a dollar figure.
