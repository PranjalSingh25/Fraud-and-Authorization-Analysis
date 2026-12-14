# fraud-authorization-analysis

[![CI](https://github.com/PranjalSingh25/Fraud-and-Authorization-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/PranjalSingh25/Fraud-and-Authorization-Analysis/actions/workflows/ci.yml)

This project analyses the Sparkov simulated credit-card fraud dataset: 1.85M transactions from
2019 to 2020, published on Kaggle. The data is synthetic. It contains no real cardholders,
merchants or issuer decisions, and nothing here comes from Mastercard. The source has no
approve/decline field, so every authorization decision is one this project simulates by applying a
rule or a model score. A legitimate transaction that gets declined is a false decline; a fraud that
gets approved is a missed fraud.

Phase 6 is complete: drift monitoring, a false-decline burden review, reason codes, decision replay,
an interactive offline dashboard and a merchant-encoding test now sit beside the earlier study. The
full pipeline still loads and checks 1,852,394 transactions, fits two leakage-safe models, chooses a
cost-based threshold, benchmarks segments and rebuilds every table, figure and memo from one command.

## The question

The question is where fraud concentrates, by count and by dollars, and what a card issuer should
look at first. Phase 2 turns the answer into a rule baseline, Phase 3 into a model, Phase 4 into a
decline threshold with a cost attached, and Phase 5 into a benchmark against the portfolio.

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

The policy still declines 9,366 legitimate transactions and lets 575 frauds through. Phase 3 asks
whether a model can improve on that trade.

## Phase 3: a model, and where it does not win

The model sees the transaction itself plus the card's recent past. The past-only features are
built in SQL: count and spend in the previous hour and previous 24 hours, seconds since the card's
last transaction, the current amount divided by the card's earlier average, and the number of
earlier transactions. Static inputs are log amount, category, hour, day of week, a night flag, city
size, age and distance from home. A window that ended at the current row would leak; every window
ends at `1 PRECEDING`, and a test changes a later transaction and asserts the earlier features do
not move.

Both models fit on transactions through 2020-03-31. Each threshold is set on validation at a 1%
false-decline rate, then applied once to the test file. Each fitted pipeline is also written to a
joblib artifact next to the database, under `data/models/`, with its feature list, categorical
columns, fit row count and scikit-learn version. The artifacts are derived binaries and stay out of
git, like `model_scores`; `python -m scripts.model` rebuilds them.

| Model, test period | PR AUC | Fraud caught, count | Fraud caught, value | False-decline rate | Good per fraud | Net savings |
|---|---|---|---|---|---|---|
| Rule policy (Phase 2) | n/a | 73.2% | 97.7% | 1.69% | 5.97 | $951,931 |
| Logistic regression | 0.513 | 69.6% | 87.0% | 0.66% | 2.43 | $936,153 |
| Histogram gradient boosting | 0.650 | 88.6% | 89.9% | 0.93% | 2.70 | $955,350 |

![Precision-recall and net savings on the test period](output/figures/fig7_model_comparison.png)

The gradient-boosted model catches 15.4 points more frauds by count than the rules, at roughly half
the false-decline rate, and good customers declined per fraud caught falls from 5.97 to 2.70. That
is a real gain in the operational trade a review queue faces.

On dollars the picture is flatter. The rules catch 97.7% of fraud value and miss $25,800. The
gradient-boosted model catches 89.9% and misses $114,288. The model's net advantage is $3,419 on
the test period, which is small next to the assumptions behind the cost model. Amount is close to a
sufficient statistic in this generator: a $500 floor sweeps up almost every large fraud, and a
model that ranks by fraud likelihood spends its 1% false-decline budget on many small likely
frauds. The rule baseline is hard to beat on dollars because it targets ticket size directly.

The model's validation scores are better than its test scores, and the gap is worth stating. PR AUC
falls from 0.744 to 0.650 and recall by count from 90.7% to 88.6%, in line with the fraud rate
falling from 0.579% to 0.386%. The threshold was not re-tuned on test.

Feature importance on validation puts amount first, then category, amount relative to the card's
past average, age, city population, 24-hour spend and hour. The one-hour transaction count adds
little. On this dataset the sequence features are not where the signal sits, which is a useful
negative result rather than a reason to add more of them.

## Phase 4: what a decline is worth

Phase 3 picked thresholds at a fixed false-decline rate, which is an operational rule rather than
a business one. Phase 4 picks the threshold that maximises net dollars on validation and scores the
test file once. Net savings are fraud value caught times the issuer's loss share, minus the
modelled false-decline cost. The bootstrap resamples cards rather than transactions, because a
card's transactions are correlated.

| Policy, test period | Declines | Fraud caught, count | Fraud caught, value | False declines | Net savings | 95% interval |
|---|---|---|---|---|---|---|
| Rule policy | 1.97% | 73.2% | 97.7% | 1.69% | $951,931 | $814k to $1,088k |
| Model, fixed 1% false declines | 1.26% | 88.6% | 89.9% | 0.93% | $955,350 | $832k to $1,082k |
| Model, cost-optimal | 0.64% | 86.1% | 87.8% | 0.31% | $976,445 | $855k to $1,101k |
| Combined: score or amount >= $500 | 1.48% | 92.3% | 98.4% | 1.13% | $997,685 | $859k to $1,136k |

![Threshold choice and held-out result](output/figures/fig8_threshold_cost.png)

The combined policy has the best point estimate. It catches 92.3% of frauds and 98.4% of fraud
value, produces 1.13% false declines against 1.69% for the rules, and projects $997,685 net. The
cost-optimal model is the quieter option: it declines 0.64% of the book, false declines fall to
0.31%, and it still projects $976,445. It gives up about $121k of caught fraud value against the
combined policy but spends $18,290 on false-decline cost against $117,810.

The intervals are wide enough that the ranking is directional. Differences between the four
policies are a few percent of a projection whose cost terms are assumptions. What the data supports
is that the model and the combined policy are at least as good as the rules, and that the combined
policy catches almost all fraud value while declining fewer good transactions.

The threshold also transfers. Against a threshold chosen with hindsight on the test file, the
validation-chosen model loses $2,503 and the combined policy loses $526. That is the check that
matters for overfitting, and it comes out clean.

The sensitivity table re-chooses the threshold on validation under each cost set, then scores test.
Figures are net savings on the test period.

| Cost scenario | Rules | Model, 1% false declines | Model, cost-optimal | Combined |
|---|---|---|---|---|
| Base | $951,931 | $955,350 | $976,445 | $997,685 |
| Low friction | $1,065,345 | $1,001,915 | $1,000,083 | $1,084,863 |
| High friction | $638,897 | $822,204 | $948,420 | $771,540 |
| Recovery 25% | $675,050 | $700,591 | $727,761 | $718,811 |
| Recovery 50% | $398,169 | $445,832 | $479,785 | $441,186 |

The ranking moves with the assumptions, which is the point of the table. When a false decline is
expensive, the model's cheaper operating point wins and the combined policy falls behind because
its $500 override declines too many good tickets. When false declines are cheap, the combined
policy wins. Recovery lowers the value of each caught fraud, so the cost-optimal model declines
less (0.50% against 0.64%) and edges ahead. The rules are never the best policy here, and they fall
furthest behind when false declines are expensive ($638,897 against $948,420).

One caveat on the combined policy: the $500 override treats a large legitimate purchase as suspect
whatever the model score says. On a real book that is a candidate for step-up authentication rather
than an outright decline, and this dataset has no fairness attributes with which to test disparate
impact.

## Phase 5: segment benchmark and dashboard

Phase 1 compared segments by fraud rate and share. That mixes two things: a rate says how unusual a
segment is, and a share says how much of the book it holds. Phase 5 benchmarks each segment against
the portfolio in dollars. Expected fraud value is segment spend times the portfolio's fraud-value
rate of 3.946%. Excess is observed fraud dollars minus expected. A segment above the rate is paid
for by segments below it, so excess nets to about zero inside each dimension and dimensions are
never added together. Annual figures divide the two-year totals by two.

| Dimension | Segments above rate | Top three | Excess per year | Train/test rank correlation |
|---|---|---|---|---|
| Amount band | 2 of 6 | $500+, $250-500 | $1,879,745 | 1.00 |
| Merchant category | 3 of 14 | shopping_net, misc_net, shopping_pos | $1,401,929 | 0.99 |
| Hour of day | 6 of 24 | 22:00, 23:00, 01:00 | $1,346,952 | 0.67 |
| Cardholder age | 3 of 6 | 65+, 55-64, under 25 | $365,768 | 0.94 |
| State | 27 of 49 | NY, OR, NE | $59,397 | 0.18 |
| City size | 3 of 5 | 10-50k, 200-500k, 500k+ | $31,825 | -0.30 |

![Excess fraud value by category and state](output/figures/fig9_benchmark_gap.png)

Amount dominates, and it is an authorization lever rather than a customer segment: the $500+ band
runs at 21.6% fraud and holds 90% of the excess in that dimension, which is the same fact the Phase
4 $500 override uses. Merchant category is the actionable finding. `shopping_net` carries
$868,432 of excess a year at 4.6x the portfolio rate, and the top three categories hold 100% of the
positive gap in that dimension. Hour survives the period check at 0.67 and the top three hours hold
90% of that gap. Age is stable but not something an issuer acts on directly.

Geography does not survive. The state ranking correlates at 0.18 between periods, so NY and OR at
the top of this book would not be at the top of the next one. The city-size ranking is negative.
Those two rows are why the rank correlation sits next to the dollars: a ranking with a stable order
can drive a rule, and one without it cannot.

The gaps are a ceiling, not a forecast. Closing a segment to the portfolio rate would need every
fraud in it to stop, and here the generator decided the concentration in the first place. The
benchmark shows where the data is unusual and where a risk team would review first.

The dashboard renders all of this from the generated tables into one HTML file,
[`dashboard/fraud_dashboard.html`](dashboard/fraud_dashboard.html). It embeds its figures as base64
and has no network references, so it opens by double-click and works offline. The same tables load
into Power BI; [`dashboard/powerbi/README.md`](dashboard/powerbi/README.md) gives the model, the
suggested page and the rules that keep the numbers honest. No `.pbix` is committed, because a binary
that only Power BI Desktop can write could not be checked before publishing. The benchmark also
writes a short memo, [`output/benchmark_memo.md`](output/benchmark_memo.md).

The dashboard pages carry live filters, all in the same file. The segment explorer searches by name,
sets a minimum excess, sorts by excess, fraud rate, lift or name, and hides thin segments until the
size box is unchecked. The fairness page switches policy and dimension, and its line control hides
groups below a chosen index. The drift page switches month. A short script reads row attributes, so
nothing is fetched and the tables still render when scripting is off.

## Phase 6: monitoring and controls

Phases 1 to 5 are a one-time study. Phase 6 adds the checks that keep a policy honest once it is
running: are the scores and inputs still like the data the model was fitted on, and do the declines
fall evenly across the book.

### Drift monitoring

The model is frozen at the Phase 3 fit. Each full month of the test file is compared with the
validation block on the score and on the features the model uses. The score uses the population
stability index over decile bins taken from the reference, with the usual convention: under 0.10 is
stable, 0.10 to 0.25 is a warning, and above 0.25 is drift. Kolmogorov-Smirnov gives a second view of
the score. Each month also carries its operating point at the frozen Phase 3 threshold, so a score
shift shows up as a change in declines, recall and net dollars.

![Score and feature drift by month](output/figures/fig10_drift.png)

| Month | Rows | Score PSI | KS | Highest feature PSI | Recall | False declines |
|---|---|---|---|---|---|---|
| 2020-07 | 85,848 | 0.002 | 0.019 | spend_last_24h 0.017 | 85.7% | 0.89% |
| 2020-08 | 88,759 | 0.001 | 0.015 | spend_last_24h 0.021 | 90.1% | 0.93% |
| 2020-09 | 69,533 | 0.001 | 0.014 | age 0.003 | 89.7% | 0.98% |
| 2020-10 | 69,348 | 0.001 | 0.014 | spend_last_24h 0.011 | 88.8% | 1.02% |
| 2020-11 | 72,635 | 0.003 | 0.024 | age 0.003 | 90.1% | 0.91% |
| 2020-12 | 139,538 | 0.014 | 0.031 | spend_last_24h 0.427 | 84.9% | 0.86% |

The score stays stable all year, with a maximum PSI of 0.014. December is the one flagged month, and
the flag comes from a feature while the score stays put: spend_last_24h moves to 0.427 and the score
moves to 0.014. December carries 139,538 test rows against 69k to 89k in the other months, and a
24-hour spend window rises with transaction volume, so the feature is picking up the calendar. The
score barely moves because the model leans on amount, category and hour, and the velocity feature
sits in interactions that do not reorder December.

That gap is the useful part of the page. A feature monitor alone would open a ticket on the spend
window every December. A score monitor alone would have shown nothing. Reading both is what says the
model is fine and the input shift is a volume effect. The operating point confirms it: recall in
December is 84.9% against 85.7% in July, and net dollars fall because the month's fraud rate and mix
differ while the threshold did not move.

The memo and tables are [`output/drift_memo.md`](output/drift_memo.md), `drift_monthly.csv`,
`drift_features.csv` and `drift_summary.csv`. This is a monitoring convention on synthetic data, so
the exercise shows the method and the reading order. A real book would need a longer reference
window and an alert tied to a decision rather than a line on a chart.

### False-decline burden

A model that catches fraud still sends legitimate customers away. This page asks who those customers
are. For the combined policy on the test file, the measure is the false-decline rate: the share of a
group's legitimate transactions that are declined. The index divides that rate by the book's own
false-decline rate of 1.129%, so 1.00 is average. A group is flagged when the index passes 1.25, and
a Wilson interval is shown beside every rate so a small group cannot raise a flag on its own. The
1.25 line is a screening convention borrowed from disparate-impact practice. It is not a legal test,
and this dataset has no protected attribute.

| Dimension | Groups ranked | Index range | Most burdened | Above 1.25 |
|---|---|---|---|---|
| Cardholder age | 6 | 0.62 to 1.15 | 35-44 | 0 |
| City size | 5 | 0.97 to 1.22 | 500k+ | 0 |
| State | 49 | 0.41 to 1.47 | NH | 4 |

![False-decline rate by age and the highest state indices](output/figures/fig11_fairness.png)

Age stays inside the line, and the youngest band carries the lightest burden: under-25s are declined
at 0.70% of their legitimate transactions against 1.29% for the 35-44 band. City size runs from 0.97
to 1.22. Four states cross the line on the point estimate, NH at 1.47, WY at 1.42, CO at 1.40 and ID
at 1.29. Every one of their intervals reaches below 1.25, and all four are small enough that the
interval is wide, so this is a watch list rather than a finding.

The under-18 rows are a generator artifact, so the under-25 band is also reported with them removed.
That raises the band from 0.698% to 0.712%, still well below the book. The check exists because age
is the only person-level attribute left after the PII strip.

The memo and tables are [`output/fairness_memo.md`](output/fairness_memo.md),
`fairness_segments.csv`, `fairness_summary.csv` and `fairness_age_sensitivity.csv`. The policy is
simulated and the cost of a false decline is modelled, so read the counts as the number of people
affected and the dollars as an assumption. A real review needs the protected attributes this file
does not have.

### Reason codes

A decline needs a reason a reviewer can read. This page asks which parts of a transaction move the
score, and writes three short reasons for every decline.

The global view shuffles one reason family at a time on a 5,000-row validation sample and measures
the drop in average precision. A family is one idea: `amt`, `log_amt` and `amt_ratio` are amount,
and the `hour`, `dow` and `is_night` columns are time of day. The local view walks each transaction's
path through the trees, credits every split to its feature, and keeps the three largest positive
credits.

| Reason family | Mean AP drop | Share |
|---|---|---|
| Amount | 0.7049 | 31.2% |
| Merchant category | 0.5869 | 26.0% |
| Cardholder age | 0.2685 | 11.9% |
| Geography | 0.2311 | 10.2% |
| Recent spend | 0.1785 | 7.9% |
| Time of day | 0.1623 | 7.2% |
| Transaction velocity | 0.1273 | 5.6% |
| Distance from home | -0.0591 | 0.0% |

![What moves the score, and the top reason across declines](output/figures/fig12_explain.png)

Amount is the largest family. That is the same fact the Phase 4 $500 override acts on, so the top
reason on a decline is often the ticket size itself. Across the 8,230 declines the first reason is
amount on 5,723 of them, 69.5%, then recent spend 904 and time of day 492. Distance from home has a
negative mean drop, which says shuffling it helped the sample slightly, so it gets no share.

The global and local views use different questions. Permutation asks how much the model depends on a
family for ranking, while the path credit asks what moved one row's score. Both are reported because
a model can depend on a family on average and still not use it on a particular transaction.

The page runs on the serialized pipeline at `data/models/hist_gradient_boosting.joblib`, not on a
fresh fit. Explain checks the artifact's feature list and scikit-learn version, scores the test block
and reconciles to `model_scores` before explaining anything. A mismatch stops the run.

The memo and tables are [`output/explain_memo.md`](output/explain_memo.md), `explain_global.csv` and
`decline_reasons.csv`. TreeSHAP was tried first and rejected: on this scikit-learn version its base
value for the gradient-boosting model disagreed with the model's own baseline, so the path method is
built from the tree structure and its credits are checked to add up to the raw score before any
reason is written. A reason code explains this model on this file. It is not a causal claim and not
an adverse-action notice.

### Merchant identity

Phase 1 left one question open: does the `merchant` field carry anything once `category` is in the
model? Merchant has 693 values, and every name begins with `fraud_`, which is a generator
artifact rather than a useful business attribute. A raw merchant identifier would also let the model
memorize the test merchants, so the field was tested as a smoothed target encoding and never as a
category.

The encoding is time-aware in three places. A fit row sees only earlier fit rows. A validation row
sees the whole fit block. A test row sees fit plus validation. No row sees its own label, and no test
label enters a feature. A merchant with no history gets the book rate, and a merchant is pulled
toward the book rate by 100 pseudo-rows, which matters for the thinnest names.

The Phase 3 model was refit with and without the encoding, both scored on the validation block, and
a bootstrap over cards puts an interval on the average-precision change.

| Model | Validation AP | Test AP | ROC AUC, validation | ROC AUC, test |
|---|---|---|---|---|
| Phase 3 features | 0.7439 | 0.6504 | 0.9387 | 0.9282 |
| Plus merchant rate | 0.6966 | 0.6699 | 0.9412 | 0.9392 |

![Merchant encoded rate and average precision](output/figures/fig14_merchant.png)

Validation average precision falls from 0.7439 to 0.6966. The bootstrap mean change is -0.0465 with
an interval of -0.0927 to +0.0033, so the encoding does not clear the bar for adoption. Test average precision rises by 0.0195, which is
the awkward part: the two blocks disagree. The choice is made on validation, so the feature stays
out. A test gain cannot rescue a feature that lost on the block used to decide, and reading it as
support would invert the protocol the rest of the project follows.

The scatter shows why the feature is unreliable here. The encoded fit rate and the observed test rate
have a correlation of 0.79, and the highest encoded merchant, fraud_Herman, Treutel and Dickens, falls
from 2.41% on fit to 0.88% on test. A merchant effect that strong in one period and absent in the next
is closer to the generator's assignment than to a stable merchant risk. A real book would need a
merchant master, a longer history and a backfill check before this encoding earned a place.

The memo and tables are [`output/merchant_memo.md`](output/merchant_memo.md),
`merchant_summary.csv`, `merchant_bootstrap.csv`, `merchant_encoding.csv` and `merchant_decision.csv`.
The negative result is reported as the result. It closes the Phase 1 question for this file: the
category already carries the merchant signal the model can use.

## Method notes

- The Kaggle files are split by date. The training file is cut again into fit (to 2020-03-31) and
  validation (2020-04-01 to 2020-06-21), and the test file is held out.
- Rule thresholds and the choice of rules were settled on validation. The test file was scored
  once, after the policy was fixed.
- Velocity features are past-only by construction and the property is tested. The test mutates a
  later transaction and checks that no earlier row's features move.
- Model thresholds are chosen on validation at a fixed false-decline rate in Phase 3, then by net
  dollars in Phase 4. The test file is scored once under each fixed policy.
- The Phase 4 interval resamples cards with replacement, not transactions. Transactions on one
  card are correlated, and a transaction-level bootstrap would report an interval that is too
  narrow.
- The cost sensitivity re-chooses the threshold under each assumption set. Changing the costs and
  keeping the base threshold would understate how much the answer depends on them.
- The benchmark's train and test columns use each period's own fraud-value rate, so they do not add
  up to the pooled excess. The split columns answer whether a gap is stable between periods, and
  the pooled column answers how large it is over the whole book.
- The benchmark ranks only segments above the size floor: 0.1% of the book, or 1,852 transactions.
  Segments below it stay in `benchmark_segments.csv` with `size_ok = FALSE` and never enter a
  priority list or the dashboard tabs.
- Only segments with at least 1,852 transactions (0.1% of the book) are ranked, so a
  nine-transaction state cannot top a table.
- Every segment carries its fraud rate, its share of fraud count and its share of fraud value. A
  segment can look small by count and hold most of the dollars.
- Accuracy is not reported. At a 0.5% base rate it mostly measures the majority class. Later phases
  use PR AUC, recall at a fixed false-decline rate, and dollars.
- Fraud loss and false-decline cost are configurable. Phase 4 varies them in a sensitivity table
  before any threshold is recommended.
- Drift is measured with PSI over bins taken from the validation block, so the reference side sets
  the deciles. A constant feature returns zero rather than an error. Feature drift is reported beside
  score drift because an input can move without moving the decision.
- The fairness page measures the false-decline rate, not the decline rate. A decline rate includes
  true fraud, so a group with more fraud looks worse even when its legitimate customers are treated
  the same. The index compares each group with the whole book, and the 1.25 line is a screening
  convention.
- Wilson intervals are used for group rates because several states hold a few thousand rows. The
  interval keeps a point estimate from carrying a flag on its own.
- The under-18 sensitivity recomputes the book rate on the filtered rows, so the <25 index is still
  a like-for-like comparison after those rows are removed.
- The explanation page reports average precision for the global view rather than a per-row credit.
  The dataset has 0.5% fraud, so ranking matters more than calibration, and AP is the metric the
  Phase 3 comparison already uses.
- Path credits are used for the local reasons because they add up to the model's raw score and the
  script checks that before writing. TreeSHAP was rejected on this scikit-learn version because its
  base value did not match the model's own baseline.
- A policy fingerprint covers the threshold, amount floor, costs, model name and feature hash, which
  are the inputs a reviewer would change. The decision hash covers the output. Both are short
  digests, so the record is small enough to read in a diff.
- Replay reads `model_scores` and applies the policy in pandas. It does not rescore the model, so a
  score change would show up as a different decision hash without the replay explaining why.
- The dashboard filters read attributes on the rendered rows (`data-dimension`, `data-excess`,
  `data-index`, `data-month`) and only change visibility and order. The tables are complete in the
  HTML before any script runs, so a reader without scripting still gets every number.

## Repository

| Path | Contents |
|---|---|
| `pyproject.toml` | Package metadata, dependencies and pytest import path |
| `config/params.yaml` | Costs, thresholds, split dates and model settings |
| `sql/01_schema.sql` | Table and index definitions |
| `sql/02_segments.sql` | Segment views and the `segments` / `portfolio` tables |
| `sql/03_features.sql` | Past-only velocity features and the model view |
| `sql/04_decisions.sql` | Rule-decision table, one row per transaction |
| `sql/05_checks.sql` | Data-quality checks; every query must return zero rows |
| `sql/06_benchmark.sql` | Segment benchmark: expected, excess and lift per segment |
| `scripts/load_data.py` | Raw CSVs to SQLite: hashing, PII removal, clock repair, distance |
| `scripts/checks.py` | Runs the SQL gate and stops on any defect |
| `scripts/rules.py` | Applies the rule decisions and scores them in dollars |
| `scripts/features.py` | Builds the feature table and writes a feature summary |
| `scripts/model.py` | Fits both models, saves joblib artifacts, sets thresholds, scores test once |
| `scripts/threshold.py` | Cost-based threshold, combined policy, bootstrap and sensitivity |
| `scripts/report.py` | Applies the segment SQL, draws figures, writes the memo |
| `scripts/benchmark.py` | Excess fraud dollars per segment, priority list, benchmark memo |
| `scripts/drift.py` | Monthly score and feature PSI, operating point and drift memo |
| `scripts/fairness.py` | False-decline burden by age, city size and state, with intervals |
| `scripts/explain.py` | Explains the saved model: reason-family importance and decline reason codes |
| `scripts/replay.py` | Frozen policy records, decision replay and an append-only registry |
| `scripts/merchant.py` | Time-aware merchant target encoding, block comparison and memo |
| `scripts/dashboard.py` | Builds the self-contained HTML dashboard with live filters |
| `dashboard/` | Generated dashboard and the Power BI data model notes |
| `tests/` | 95 pytest cases: schema, hashing, split dates, leakage, decision, model, artifacts, threshold, benchmark, drift, fairness, explanation, replay, dashboard and merchant tests |
| `output/` | Generated tables, fourteen figures, seven memos and `headline_findings.csv` |
| `run_all.py` | One command: load, check, rules, features, models, threshold, report, benchmark, drift, fairness, explain, replay, merchant, dashboard |
| `.github/workflows/ci.yml` | Runs the test suite on every push and pull request |
| `LICENSE` | MIT licence |

## Reproduce

```bash
python -m pip install -e ".[dev]"
python run_all.py          # needs data/raw/fraudTrain.csv and fraudTest.csv
pytest -q
```

`pip install -r requirements.txt` installs the same runtime set without the editable package. The
scripts are a package, so a single step runs as `python -m scripts.explain`; `run_all.py` already
does that. CI installs the package and runs `pytest -q` on every push and pull request.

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
- The model's PR AUC falls from 0.744 on validation to 0.650 on test, so the validation number
  should not be quoted as the result.
- Velocity features contribute little here. The generator decides most of the outcome from amount,
  category and hour, and a real portfolio would not have that shortcut.
- The 95% intervals in Phase 4 overlap across policies. The dollar ranking is a point estimate, not
  a statistically separated result.
- The combined policy's $500 override is a hard rule. It declines large legitimate purchases and
  would need a challenge step in production.
- The benchmark measures this book against itself. Segment gaps are partly a property of the
  generator, and closing a gap to the portfolio rate is a ceiling rather than a savings forecast.
- State and city-size rankings do not transfer between periods. The benchmark reports them and the
  dashboard flags them, and neither belongs in a priority list.
- The drift reference is one validation block of three months. A longer window would make the PSI
  less sensitive to a single busy month, and the synthetic file has no real concept drift to find.
- The fairness page has no protected attribute to test. Age is a person-level proxy, state and city
  size are geography proxies, and small states carry wide intervals. The result describes this book
  and does not support a fair-lending claim.
- The reason codes describe this fitted model on this file. A refit would move the path credits, the
  global ranking would shift with the sample, and none of it is a causal account of fraud.
- The explanation reads private tree fields in scikit-learn, so the project pins 1.6.1 and records
  the version in the artifact. A version change needs a refit and a recheck, not only a package
  upgrade.
- The path credit can be extreme because the model's raw scores are extreme, so a local reason
  reports its share of the row's movement and the percentage is more useful than the raw value.
- The merchant list is synthetic and nearly every name starts with `fraud_`. The generator decides
  which merchants see fraud, so the tested encoding partly measures the generator, not merchant
  risk. Its rejection is a result on this file and would need a real merchant master to revisit.
- The policy registry is a CSV committed with the output. It is append-only by convention, not by
  storage, and nothing prevents a hand edit. A real audit trail needs a write-once store.
- Replay proves the decision layer is reproducible from the stored scores. Explain proves the saved
  model reproduces the stored scores, but neither proves a refit would land on the same model.
- The model artifacts stay out of git and CI does not need real data. A fresh clone reproduces them
  only by rerunning the pipeline on the Kaggle files.
- The dashboard filters are a reading aid. They do not recompute a metric, and the fairness selector
  changes the table while the chart below stays on the combined policy.
- The merchant rate is a target encoding built from earlier rows only, with a 100-row smoothing
  prior. It is chosen on validation, where it loses, so it stays out of the model even though the
  test block shows a gain. Switching blocks to keep a positive result is the failure the split
  protocol exists to prevent.

## Roadmap

Phase 0 setup. Phase 1 segments (done). Phase 2 rule baseline (done). Phase 3 model (done).
Phase 4 threshold and cost (done). Phase 5 segment benchmark and dashboard (done). Phase 6
monitoring and controls (done): drift monitoring (done), fairness (done), reason codes
(done), decision replay and versioning (done), interactive dashboard filters (done), merchant
encoding (done). Repository hardening is done: CI on push and pull request, packaging with a pinned
scikit-learn, an MIT licence and a saved model artifact that explain loads instead of refitting.
