# Power BI over the generated tables

No `.pbix` is committed. A `.pbix` is a binary file that only Power BI Desktop can
write, and a file built here could not be checked before publishing. What is
committed is the data model below, plus one command that regenerates it.

## Load

1. Run `python run_all.py --report-only`. That writes `output/tables/*.csv`.
2. In Power BI Desktop, `Get data` -> `Text/CSV` for each file you need.
3. Set the types: money columns to Decimal Number, `_pct` columns to Decimal
   Number with two decimals, `ts` to Date/Time.

The files are comma-separated, UTF-8, one header row, no index column.

## Tables

| File | Grain | Use |
|---|---|---|
| `portfolio.csv` | one row | KPI card totals |
| `segments.csv` | dimension + segment | Phase 1 rate and share charts |
| `benchmark_segments.csv` | dimension + segment | excess dollars, lift, train/test split |
| `benchmark_summary.csv` | one row per dimension | benchmark headline table and rank correlation |
| `benchmark_priority.csv` | dimension + rank | top-five review list |
| `rule_performance.csv` | policy | rule baseline |
| `model_performance.csv` | model | PR AUC, recall, false declines |
| `phase4_summary.csv` | policy | net savings with bootstrap interval |
| `cost_sensitivity.csv` | scenario + policy | sensitivity matrix |
| `threshold_curve.csv` | policy + threshold | threshold curve line chart |

`segments.csv`, `benchmark_*` and `threshold_curve.csv` are long tables, so one
slicer on `dimension`, `policy` or `scenario` drives every visual without
reshaping.

## Suggested page

- KPI row: transactions, fraud rate, fraud value, combined-policy net savings.
- Matrix: `benchmark_segments`, rows on `segment`, columns on `dimension`,
  values as `excess_fraud_value_usd`, filtered to `size_ok = TRUE`.
- Bar chart: `benchmark_priority`, top five per dimension by
  `annual_excess_usd`.
- Line chart: `threshold_curve`, x on `threshold`, y on validation net, one
  line per policy.
- Table: `phase4_summary` with the bootstrap interval as a range.
- Matrix: `cost_sensitivity`, rows on `scenario`, columns on `policy`.

## Rules that keep the numbers honest

- Annual excess divides two-year totals by two. Do not divide again.
- Excess within one dimension nets to about zero. A positive segment is funded
  by negative ones, so never add dimensions together.
- The bootstrap interval resamples cards. Show it next to every net-savings
  figure; the four policy intervals overlap.
- The cost parameters are assumptions in `config/params.yaml`, not measurements.
- The data is the Sparkov simulated set. Label every page as synthetic.

## Refreshing

`python run_all.py --report-only` rebuilds every CSV from `data/fraud.db`.
The database itself is gitignored; build it with `python run_all.py` from the
raw Kaggle files described in the top-level README.
