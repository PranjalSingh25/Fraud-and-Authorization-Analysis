# fraud-authorization-analysis

This project analyses the Sparkov simulated credit-card fraud dataset: 1.85M transactions from
2019 to 2020, published on Kaggle. The data is synthetic. It contains no real cardholders,
merchants or issuer decisions, and nothing here comes from Mastercard. The source has no
approve/decline field, so every authorization decision is one this project simulates by applying a
rule or a model score. A legitimate transaction that gets declined is a false decline; a fraud that
gets approved is a missed fraud.

Phase 2 is complete: 1,852,394 transactions loaded and checked, five segment findings, a four-rule
baseline scored on the held-out period, a one-page memo in [`output/memo.md`](output/memo.md), and
one command that rebuilds everything. Phase 3, the leakage-safe model, is next.

## The question

Where is fraud concentrated, by count and by dollars, and what should a card issuer look at first?
Phase 2 turns the answer into a rule baseline, Phase 3 into a model, Phase 4 into a decline
threshold with a cost attached, and Phase 5 into a segment benchmark.

## Why this dataset

The Sparkov file has a card id, merchant, category, amount, customer and merchant coordinates, a
timestamp and `is_fraud`. Those columns support segmentation by merchant, hour and geography. The
older ULB dataset (`creditcard.csv`) is not used because its features are anonymised PCA
components.

The fraud process behind the data was generated, so a model may find it easier than real fraud.
There is also one book and no peer data, which means the competitor question becomes segment
versus portfolio benchmarking. That is the only comparison this data supports.

## Data

| File | Rows | Fraud | Period |
|---|---|---|---|
| `fraudTrain.csv` | 1,296,675 | 7,506 | 2019-01-01 to 2020-06-21 12:13 |
| `fraudTest.csv` | 555,719 | 2,145 | 2020-06-21 12:14 to 2020-12-31 |
| **Total** | **1,852,394** | **9,651 (0.521%)** | |

Fraud value totals $5.12M on an average fraudulent ticket of $531, against $70 for the book as a
whole.

Three problems turned up on load:

- The source `unix_time` sits 2,556 to 2,557 days behind the calendar timestamp and drifts by a
  day, so it disagrees with the timestamp on 421 cards. The loader rebuilds `unix_time` from the
  timestamp and records the observed offset in `load_audit`.
- The files split at 2020-06-21 12:14, not in July as the dataset description says. The split
  dates in `config/params.yaml` follow the data, and the overlap check reads the boundary from the
  table.
- 1.18% of rows (21,837) belong to cardholders under 18 at transaction time. That is a generator
  artifact. They stay in the data and fall in the `<25` band; only impossible ages fail the gate.

### Download

The raw files are not committed. They are large, and the source file carries PII. To reproduce:

1. Create a Kaggle account and open
   [kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2. Download the dataset and place `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`.
3. Run `python run_all.py`. The loader stops with an error if the columns are not the expected
   Sparkov schema.

## What the data shows

### 1. Ticket size is the strongest single signal

Transactions of $250 or more are 2.9% of the book and 98% of fraud value. The $500+ band alone is
1.2% of transactions, carries 83% of fraud dollars, and runs at a 21.6% fraud rate.

![Fraud rate by transaction amount band](output/figures/fig3_amount_band.png)

The $50 to $100 band is almost clean: 0.011%, or 63 frauds in 556,349 transactions. The bands on
either side are not. That pattern comes from the generator rather than from real spending, and it
is the clearest sign that this dataset will flatter a model.

### 2. Fraud is concentrated overnight

The six hours from 22:00 to 03:59 hold 23% of transactions and 84% of fraud value. The 22:00 hour
runs at 2.60%, 5.0x the portfolio rate, and 23:00 at 2.55%. The rate falls at 04:00 and stays near
0.1% through the working day.

![Fraud rate by hour of day](output/figures/fig2_hour.png)

### 3. Three categories hold three-quarters of fraud value

`shopping_net` (1.59%, 3.1x the portfolio), `misc_net` (1.30%) and `grocery_pos` (1.26%) hold 75% of
fraud dollars. `shopping_net` alone holds 43%, on an average ticket of $87. `shopping_pos` has a
different shape: a 0.63% fraud rate but 18% of fraud value, because of volume.

![Fraud rate by merchant category](output/figures/fig1_category.png)

### 4. Geography, age and city size barely separate

NY, TX and PA hold 20% of fraud value, but their fraud rates (0.61%, 0.44%, 0.50%) are close to the
0.52% portfolio rate. Alaska's 1.69% is real and worth 0.6% of fraud value; Delaware's 100% is nine
transactions, which the size floor excludes. Age and city size are flatter: the 55-64 band leads at
0.68% (1.3x the portfolio), and city-size bands run from 0.49% to 0.55%.

![Top states by fraud dollars](output/figures/fig4_state.png)

### 5. The ranking holds between periods; the level does not

Category fraud rates correlate at 1.00 between the training file and the test file, and the largest
category shift is 0.54 percentage points. The overall rate falls from 0.579% to 0.386%, a 33%
relative drop.

![Category fraud rate: training versus test period](output/figures/fig5_period_stability.png)

Phase 4 chooses a threshold on validation and reports on test for that reason. A threshold tuned to
the training rate would decline more of the test book than intended.

## Phase 2: what a simple rule costs

The baseline is four rules a risk analyst could explain in a meeting. Each one is scored on its
own, and the policy declines when R1, R2 or R3 fires. Thresholds were checked on the validation
block (2020-04-01 to 2020-06-21) and frozen before the test file was scored.

| Rule | Declines | Fraud caught, count | Fraud caught, value | False declines | Good per fraud | Net savings |
|---|---|---|---|---|---|---|
| R1 amount >= $500 | 6,078 (1.09%) | 48.3% | 82.8% | 5,042 (0.91%) | 4.87 | $826,781 |
| R2 night & amount >= $250 | 5,253 (0.94%) | 63.8% | 84.0% | 3,885 (0.70%) | 2.84 | $898,238 |
| R3 category & amount >= $250 | 5,951 (1.07%) | 58.5% | 76.7% | 4,696 (0.85%) | 3.74 | $801,759 |
| Policy: R1 or R2 or R3 | 10,936 (1.97%) | 73.2% | 97.7% | 9,366 (1.69%) | 5.97 | $951,931 |

![Rule tradeoff and net savings](output/figures/fig6_rule_tradeoff.png)

The fourth rule (high-risk category and night, with no amount floor) is stored in the decisions
table and left out of the policy. It declines 9.28% of the book for 65.8% of fraud value and
$459,588 of net benefit, which is not worth 51,552 declined transactions.

The confusion matrix in dollars for the policy on the test period:

| Actual | Declined | Approved |
|---|---|---|
| Fraud | 1,570 transactions, $1,107,525 caught | 575 transactions, $25,800 missed |
| Legitimate | 9,366 transactions, $6,562,762; false-decline cost $155,594 | 544,208 transactions, $30,866,817 |

The cost assumptions behind that table:

| Term | Value | Note |
|---|---|---|
| Fraud loss | 100% of the amount | the issuer bears the whole ticket; no chargeback recovery |
| False decline | 1.8% of the amount plus $4.00 | lost margin plus support and goodwill cost |

Phase 4 varies both terms and shows how far the answer moves. Under these values the policy is
worth $951,931 on the test period against doing nothing, which is a projection rather than money
saved. On validation the same policy declined 2.12% of transactions, caught 74.8% of frauds by
count and 97.9% by value, and cost $550,763 net, so the test result is not a lucky cut.

The policy still declines 9,366 legitimate transactions and lets 575 frauds through. Phase 3 has
to catch those frauds without adding to the false declines.

## Method notes

- The Kaggle files are split by date. The training file is cut again into fit (to 2020-03-31) and
  validation (2020-04-01 to 2020-06-21), and the test file is held out.
- Rule thresholds and the choice of rules were settled on validation. The test file was scored
  once, after the policy was fixed.
- Only segments with at least 1,852 transactions (0.1% of the book) are ranked, so a
  nine-transaction state cannot top a table.
- Every segment carries its fraud rate, its share of fraud count and its share of fraud value. A
  segment can look small by count and hold most of the dollars.
- Accuracy is not reported. At a 0.5% base rate it mostly measures the majority class. Later phases
  use PR AUC, recall at a fixed false-decline rate, and dollars.
- Fraud loss and false-decline cost are configurable. Phase 4 varies them in a sensitivity table
  before any threshold is recommended.

## Repository

| Path | Contents |
|---|---|
| `config/params.yaml` | Costs, thresholds, split dates and model settings |
| `sql/01_schema.sql` | Table and index definitions |
| `sql/02_segments.sql` | Segment views and the `segments` / `portfolio` tables |
| `sql/04_decisions.sql` | Rule-decision table, one row per transaction |
| `sql/05_checks.sql` | Data-quality checks; every query must return zero rows |
| `scripts/load_data.py` | Raw CSVs to SQLite: hashing, PII removal, clock repair, distance |
| `scripts/checks.py` | Runs the SQL gate and stops on any defect |
| `scripts/rules.py` | Applies the rule decisions and scores them in dollars |
| `scripts/report.py` | Applies the segment SQL, draws figures, writes the memo |
| `tests/` | 29 pytest cases: schema, hashing, split dates, gate failures, segment and rule arithmetic |
| `output/` | Generated tables, six figures, memo and `headline_findings.csv` |
| `run_all.py` | One command: load, check, report |

## Reproduce

```bash
python -m pip install -r requirements.txt
python run_all.py          # needs data/raw/fraudTrain.csv and fraudTest.csv
python -m pytest -q
```

`python run_all.py --report-only` redraws figures from an existing `data/fraud.db` without
reloading. If a check returns rows, `run_all.py` stops before drawing a figure.

## Limitations

- Synthetic fraud is easier than real fraud. Amount bands are especially clean here; the $50 to
  $100 band is almost fraud-free, which no real portfolio would show.
- No issuer decisions were available, so false-decline cost is modelled, not measured. The Phase 4
  sensitivity table shows how much the answer depends on it.
- Under-18 cardholders make up 1.18% of transactions, and small states and rare categories carry
  few rows. Both are flagged rather than removed.
- The data covers two years. Claims about seasonality beyond that window are unsupported.

## Roadmap

Phase 0 setup. Phase 1 segments (done). Phase 2 rule baseline (done). Phase 3 model. Phase 4
threshold and cost. Phase 5 segment benchmark and dashboard. Phase 6 star upgrades.
