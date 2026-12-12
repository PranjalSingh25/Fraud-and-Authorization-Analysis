# fraud-authorization-analysis

**Synthetic data.** This project uses the Sparkov *Credit Card Transactions Fraud Detection*
dataset — 1.85M simulated card transactions from 2019–2020, published on Kaggle. There is no
real cardholder, merchant, issuer or Mastercard data in this repository, and no real
approve/decline record was available. Every "authorization decision" below is a decision this
project simulates by applying a rule or a model score. A declined legitimate transaction is a
**false decline**; an approved fraud is a **missed fraud**.

**Status: Phase 1 complete (v1).** 1,852,394 transactions loaded and gated, five findings below,
a generated one-page memo in [`output/memo.md`](output/memo.md), and one command that rebuilds
everything. Phase 2 (rule baseline) is next.

## The question

Where is fraud concentrated — by count and by dollars — and what should a card issuer look at
first? Later phases turn that into a rule baseline, a leakage-safe model, a cost-based decline
threshold, and a segment benchmark.

## Why this dataset

The Sparkov file carries a card id, merchant, category, amount, customer and merchant
coordinates, a timestamp and `is_fraud`. That is what makes segmentation possible. The older ULB
dataset (`creditcard.csv`) is deliberately not used: its features are anonymised PCA components,
so there is nothing to segment by merchant, hour or geography.

Two limits are stated up front rather than buried:

- **It is synthetic.** The fraud process was generated, not observed. A model may find it easier
  than real fraud, and no conclusion here is a claim about a live portfolio.
- **No competitor benchmarking is possible.** There is one synthetic book and no peer data, so
  "how do we compare with competitors" becomes *segment versus portfolio* benchmarking. That is
  the only comparison the data supports.

## Data

| File | Rows | Fraud | Period |
|---|---|---|---|
| `fraudTrain.csv` | 1,296,675 | 7,506 | 2019-01-01 to 2020-06-21 12:13 |
| `fraudTest.csv` | 555,719 | 2,145 | 2020-06-21 12:14 to 2020-12-31 |
| **Total** | **1,852,394** | **9,651 (0.521%)** | |

Fraud value totals $5.12M on an average fraudulent ticket of $531, against $70 for the book as a
whole.

Three quirks found on load, all recorded or fixed rather than worked around:

- **The source `unix_time` is wrong.** It sits 2,556–2,557 days (seven years) behind the calendar
  timestamp, and drifts by a day, so it disagrees with the timestamp on 421 cards. The loader
  rebuilds `unix_time` from the timestamp and writes the observed offset to `load_audit`.
- **The files split at 2020-06-21 12:14**, not in July as the dataset description suggests. The
  split dates in `config/params.yaml` follow the data, and the overlap check reads the boundary
  from the table rather than hardcoding it.
- **1.18% of rows (21,837) belong to cardholders under 18** at transaction time — a generator
  artifact. They are kept and fall in the `<25` age band; only impossible ages fail the gate.

### Download

The raw files are not committed (size, and the source file carries PII). To reproduce:

1. Create a Kaggle account and open
   [kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2. Download the dataset and place `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`.
3. Run `python run_all.py`. The loader fails loudly if the columns are not the expected Sparkov
   schema.

## What the data shows

### 1. Ticket size is the strongest single signal

Transactions of $250 or more are **2.9% of the book and 98% of fraud value**. The $500+ band alone
is 1.2% of transactions, carries 83% of fraud dollars, and runs at a 21.6% fraud rate.

![Fraud rate by transaction amount band](output/figures/fig3_amount_band.png)

The $50–100 band is almost clean (0.011%, 63 frauds in 556,349 transactions) while the bands just
below and above it are not. That is a generator artifact, not a finding about real spending, and it
is the clearest sign that this dataset will flatter a model.

### 2. Fraud is an overnight phenomenon

The six hours from 22:00 to 03:59 hold **23% of transactions and 84% of fraud value**. The 22:00
hour runs at 2.60% — 5.0x the portfolio rate — and 23:00 at 2.55%. The rate collapses at 04:00 and
stays near 0.1% through the working day.

![Fraud rate by hour of day](output/figures/fig2_hour.png)

### 3. Three categories hold three-quarters of fraud value

`shopping_net` (1.59%, 3.1x the portfolio), `misc_net` (1.30%) and `grocery_pos` (1.26%) together
hold **75% of fraud dollars**. `shopping_net` alone holds 43% on an $87 average ticket.
`shopping_pos` is a different shape: only 0.63% fraud rate, but 18% of fraud value because of
volume.

![Fraud rate by merchant category](output/figures/fig1_category.png)

### 4. Geography, age and city size barely separate

The three largest states by fraud dollars (NY, TX, PA) hold 20% of fraud value, but their fraud
rates — 0.61%, 0.44%, 0.50% — sit close to the 0.52% portfolio rate. Alaska's 1.69% is real but
worth 0.6% of fraud value; Delaware's 100% is nine transactions and is excluded by the size floor.
Age and city size are flatter still: the 55–64 band leads at 0.68% (1.3x the portfolio) and
city-size bands span 0.49–0.55%.

![Top states by fraud dollars](output/figures/fig4_state.png)

### 5. The ranking transfers; the level does not

Category fraud rates correlate at 1.00 between the training file and the test file, and the largest
category shift is 0.54 percentage points. But the overall rate falls from **0.579% to 0.386%**, a
33% relative drop between the periods.

![Category fraud rate: training versus test period](output/figures/fig5_period_stability.png)

That is the whole argument for the time-based split. Rankings can be carried across periods; a
threshold tuned on the training rate cannot. Phase 4 selects on validation and reports on test.

## Method notes

- **Time-based evaluation.** The Kaggle files are split by date. The training file is cut again
  into fit (to 2020-03-31) and validation (2020-04-01 to 2020-06-21); the test file is held out.
- **Segment floor.** Rankings only include segments with at least 1,852 transactions (0.1% of the
  book), so a nine-transaction state cannot top a table.
- **Count and value together.** Every segment carries its fraud rate, its share of fraud count and
  its share of fraud value. A segment that looks small by count can hold most of the dollars.
- **No accuracy.** At a 0.5% base rate accuracy is noise. Later phases use PR AUC, recall at a fixed
  false-decline rate, and dollars.
- **Costs are assumptions.** Fraud loss and false-decline cost are configurable and will be varied
  in a sensitivity table before any threshold is recommended.

## Repository

| Path | Contents |
|---|---|
| `config/params.yaml` | Costs, thresholds, split dates, model settings. Assumptions live here, not in code |
| `sql/01_schema.sql` | Table and index definitions |
| `sql/02_segments.sql` | Segment views and the `segments` / `portfolio` tables |
| `sql/05_checks.sql` | Data-quality checks; every query must return zero rows |
| `scripts/load_data.py` | Raw CSVs → SQLite: hashing, PII removal, clock repair, distance |
| `scripts/checks.py` | Runs the SQL gate; stops the pipeline on any defect |
| `scripts/report.py` | Applies segment SQL, draws figures, writes the memo |
| `tests/` | 22 pytest cases: schema, hashing, split dates, gate failure modes, segment arithmetic |
| `output/` | Generated tables, five figures, memo and `headline_findings.csv` |
| `output/memo.md` | The one-page memo, generated from the database |
| `run_all.py` | One command: load → gate → report |

## Reproduce

```bash
python -m pip install -r requirements.txt
python run_all.py          # needs data/raw/fraudTrain.csv and fraudTest.csv
python -m pytest -q
```

`python run_all.py --report-only` re-draws figures from an existing `data/fraud.db` without
reloading. The gate is not optional: if a check returns rows, no figure is drawn.

## Limitations

- **Synthetic fraud is easier than real fraud.** Amount bands are especially clean here (the
  $50–100 band is almost fraud-free), which no real portfolio would show.
- **No issuer decisions were available.** False-decline cost is modelled, not measured; the
  sensitivity table in Phase 4 is the honest answer to that.
- **Minors and thin cells.** 1.18% of transactions belong to under-18 cardholders, and small
  states/rare categories carry few rows. Both are flagged rather than removed.
- **Two years of data.** Anything said about seasonality beyond this window is unsupported.

## Roadmap

Phase 0 setup · **Phase 1 segments (done)** · Phase 2 rule baseline · Phase 3 model ·
Phase 4 threshold and cost · Phase 5 segment benchmark and dashboard · Phase 6 star upgrades.
