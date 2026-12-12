# fraud-authorization-analysis

**Synthetic data.** This project uses the Sparkov *Credit Card Transactions Fraud Detection*
dataset — 1.85M simulated card transactions from 2019–2020, published on Kaggle. There is no
real cardholder, merchant, issuer or Mastercard data in this repository, and no real
approve/decline record was available. Every "authorization decision" below is a decision this
project simulates by applying a rule or a model score. A declined legitimate transaction is a
**false decline**; an approved fraud is a **missed fraud**.

**Status: Phase 0 (setup).** The schema, loader, data-quality gate and config are in place. The
segment analysis, charts and memo are written but have not been run against the dataset yet;
Phase 1 findings land here once the raw files are loaded.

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

| File | Rows | Period |
|---|---|---|
| `fraudTrain.csv` | 1,296,675 | 2019-01-01 to 2020-06-30 |
| `fraudTest.csv` | 555,719 | 2020-07-01 to 2020-12-31 |
| **Total** | **1,852,394** | |

Fraud is about 0.5% of rows. Row counts are checked on load against
`data.expected_rows` in [`config/params.yaml`](config/params.yaml); a large mismatch warns rather
than silently passing.

### Download

The raw files are not committed (size, and the source file carries PII). To reproduce:

1. Create a Kaggle account and open
   [kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2. Download the dataset and place `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`.
3. Confirm the columns before loading — the loader fails loudly if they are not the expected
   Sparkov schema:

```bash
python -c "import pandas as pd; print(pd.read_csv('data/raw/fraudTrain.csv', nrows=5).columns.tolist())"
```

## Privacy

The loader drops names, street, city, zip, job, date of birth, gender and the card number, and
replaces the card number with a salted SHA-256 hash truncated to 16 hex characters. Precision
home coordinates never reach the database: the home-to-merchant distance is computed at load time
and the coordinates are discarded. Only `state` and `city_pop` survive as geography.

## Repository

| Path | Contents |
|---|---|
| `config/params.yaml` | Costs, thresholds, split dates, model settings. Assumptions live here, not in code |
| `sql/01_schema.sql` | Table and index definitions |
| `sql/02_segments.sql` | Phase 1 segment views and the `segments` / `portfolio` tables |
| `sql/05_checks.sql` | Data-quality checks; every query must return zero rows |
| `scripts/load_data.py` | Raw CSVs → SQLite, with hashing and PII removal |
| `scripts/checks.py` | Runs the SQL gate; stops the pipeline on any defect |
| `scripts/report.py` | Applies segment SQL, draws figures, writes the memo |
| `tests/` | pytest suite: schema, hashing, split dates, checks, segment arithmetic |
| `output/` | Generated tables, figures and `memo.md` |
| `run_all.py` | One command: load → gate → report |

## Reproduce

```bash
python -m pip install -r requirements.txt
python run_all.py          # needs data/raw/fraudTrain.csv and fraudTest.csv
python -m pytest -q
```

`python run_all.py --report-only` re-draws figures from an existing `data/fraud.db` without
reloading.

## Findings

To be written at the end of Phase 1, from `output/tables/headline_findings.csv`. Each finding
gets one chart. The tested patterns are online categories, overnight hours, ticket size, state
concentration and a check that the ranking holds between the two periods — but only what the
numbers show will be written.

## Method notes

- **Time-based evaluation.** The Kaggle files are already split by date. Within Phase 3 the
  training file will be cut again into fit (to 2020-03-31) and validation (2020-04-01 to
  2020-06-30); the test file (from 2020-07-01) is held out and touched once.
- **Past-only features.** Velocity and spend features are window functions ending at
  `1 PRECEDING`, so a transaction never sees itself or the future.
- **No accuracy.** With a 0.5% base rate, accuracy is noise. The metrics are PR AUC, recall at a
  fixed false-decline rate, and dollars.
- **Costs are assumptions.** Fraud loss and false-decline cost are configurable and will be
  varied in a sensitivity table before any threshold is recommended.

## Limitations

- Synthetic fraud is not a substitute for production fraud; patterns may be cleaner here.
- No real issuer decisions were available, so false-decline cost is modelled, not measured.
- Small segments are thin; rankings are restricted to segments with enough transactions to
  support them, and the threshold is stated in the memo.
- The dataset covers two years. Any claim about seasonality beyond that window is unsupported.

## Roadmap

Phase 0 setup · Phase 1 segments (current) · Phase 2 rule baseline · Phase 3 model ·
Phase 4 threshold and cost · Phase 5 segment benchmark and dashboard · Phase 6 star upgrades.
