# Decisions and open questions

A running log, in the spirit of a QA log: what was decided, why, and what is still open. Anything
that changes a published number belongs here.

| # | Decision | Why | Status |
|---|---|---|---|
| 1 | Use the Sparkov dataset, not ULB `creditcard.csv` | ULB features are anonymised PCA components; there is nothing to segment by merchant, hour or geography | Closed |
| 2 | Define "authorization" as this project's own rule or model decision | The source has no approve/decline field. Calling it anything else would misrepresent the data | Closed |
| 3 | Salted SHA-256 card id, 16 hex chars; drop name, street, city, zip, job, DOB, gender, coordinates | The raw file carries PII; a stable pseudonym keeps velocity features without keeping identity | Closed |
| 4 | Compute home-to-merchant distance at load time, then discard coordinates | Distance is useful; precise home coordinates are a re-identification risk | Closed |
| 5 | Keep the Kaggle date split: train file to 2020-06-21 12:13, test file from 2020-06-21 12:14 | It is already a time split, and random splits leak card behaviour across time. The exact boundary comes from the data, not the dataset description | Closed |
| 6 | Carve validation (2020-04-01 to 2020-06-30) out of the training file | Thresholds and model choices must be made without touching the test file | Closed |
| 7 | Segment rankings restricted to segments with at least max(30, 0.1% of rows) transactions | A 2-transaction segment with one fraud is a 50% rate and says nothing | Closed |
| 8 | Report PR AUC, recall at a fixed false-decline rate, and dollars; never accuracy | At a 0.5% base rate accuracy is dominated by the majority class | Closed |
| 9 | Cost assumptions live in `config/params.yaml` and are labelled assumptions | The false-decline cost is not observable in this dataset; the reader must be able to change it | Open until Phase 4 sensitivity table |
| 10 | Fraud loss = full amount, no recovery | Conservative and simple; real issuers recover some chargebacks | Open; revisit if a recovery assumption becomes defensible |
| 11 | Benchmark segments against this portfolio, never against competitors | No competitor or peer data exists here | Closed |
| 12 | Report both count and value shares per segment | A segment can hold few frauds but most of the dollars | Closed |
| 13 | Rebuild `unix_time` from the calendar timestamp | The source epoch is 2,556?2,557 days off and drifts by a day; it disagrees with the timestamp on 421 cards, so window ordering built on it would interleave transactions wrongly. The offset is recorded in `load_audit` | Closed |
| 14 | Split dates follow the data (2020-06-21 12:14), not the dataset description (July) | The training file ends at 12:13:37 and the test file starts at 12:14:25 on 2020-06-21; using July would mislabel three weeks of test rows | Closed |
| 16 | Score each rule separately, then form the policy from the rules that pay for themselves | A combined policy that includes every rule hides which one is losing money. R4 was dropped on this basis | Closed |
| 17 | Reject R4 (category AND night, no amount floor) | On validation it declined 18,698 transactions (9.4% of the block) for 0.3pp of extra fraud value, and its net benefit was lower than R2 alone | Closed |
| 18 | Fix rule thresholds on validation before scoring the test file | Choosing thresholds on test would make the reported baseline optimistic; validation and test are compared in `rule_performance.csv` | Closed |
| 15 | Keep under-18 cardholders (1.18%) and fail only on impossible ages | They are a generator artifact, not a corrupt row; removing them would change the population and hide the quirk. They are documented and sit in the `<25` band | Closed |
| 19 | Build velocity features in SQL with every window ending at `1 PRECEDING` | A window that includes the current or a later row leaks the outcome. The property is tested by mutating a future transaction and comparing earlier features | Closed |
| 20 | Fit logistic regression and histogram gradient boosting; set each threshold on validation at a 1% false-decline rate | Two models show whether the result depends on model class. The fixed false-decline rate makes the rule and model comparison operational, and keeps the choice off test | Closed |
| 21 | Report the model where it wins and where it does not | The model halves false declines per fraud caught but only matches the rules on dollars ($3.4k apart). Suppressing the dollar parity would make the headline look better and the analysis wrong | Closed |
| 22 | Phase 4 chooses the threshold by net dollars on validation, not by a fixed false-decline rate | A fixed rate is an operational convenience, not the business objective. The dollar optimum is 0.0090 and declines 0.64% of test | Closed |
| 23 | Test a combined policy: model score OR amount >= $500 | The rules caught more fraud value and the model more frauds, so the combination was the obvious test. It catches 98.4% of value at 1.13% false declines, but the override is a hard rule that treats large good tickets as suspect | Closed |
| 24 | Bootstrap over cards, not transactions | Transactions on one card are correlated; a transaction bootstrap would understate the interval. The test interval is $859k to $1.14M for the combined policy | Closed |
| 25 | Report the overlapping intervals as a directional ranking | The point estimates differ by 2% to 5% while the intervals span roughly $280k. Claiming a statistically separated winner would overstate what 555,719 transactions can show | Closed |
| 26 | Benchmark in dollars against the portfolio rate: excess = observed minus segment spend times the portfolio fraud-value rate | A rate alone says a segment is unusual; a share alone says it is big. Excess dollars say how much of the book's fraud it carries beyond its size, and sums to about zero per dimension | Closed |
| 27 | Report the train/test rank correlation beside every dimension ranking | It is the cheapest stability check available and it changes the recommendation: category 0.99 is usable, state 0.18 is not | Closed |
| 28 | Rank and tab only segments above the size floor | The largest state gap is $29k a year, and without a floor a handful of transactions would dominate a top-five list | Closed |
| 29 | Dashboard is one self-contained HTML file; no `.pbix` committed | A single file opens offline from the repository and can be checked. A binary only Power BI Desktop can write could not be verified before publishing, so the Power BI model is documented instead | Closed |
| 30 | Measure drift with PSI over decile bins taken from the validation block, with warning at 0.10 and drift at 0.25 | The bands are the monitoring convention a risk team already reads. Reference-side bins keep the comparison fixed, and a constant feature returns zero instead of an error | Closed |
| 31 | Report feature PSI beside score PSI and take the month status from the worse of the two | December shows why: spend_last_24h reaches 0.427 while the score stays at 0.014. A score-only page would have said stable and hidden a real input shift; a feature-only page would have raised a ticket every December | Closed |
| 32 | Drift reference is the validation block; full test months only, June excluded | The validation block is the data the threshold was chosen on. June is a partial month on both sides of the split and would understate or overstate a monthly comparison | Closed |
| 33 | Fairness is measured on the false-decline rate, indexed to the book, not on the decline rate | The decline rate includes true fraud, so a group with a higher fraud rate would look unfairly burdened when its legitimate customers are treated the same. The false-decline rate separates the cost borne by good customers | Closed |
| 34 | Flag groups above 1.25 on the index only when they clear a size floor and show a Wilson interval | State rates range from 0.51% to 2.07%, and the small states carry most of that spread. Without a floor and an interval the page would turn noise into a finding | Closed |
| 35 | Report the <25 band with and without under-18 rows | Under-18s are a generator artifact and sit only in that band. Removing them raises the band's rate, so the sensitivity shows the artifact is not flattering the youngest group | Closed |
| 36 | Explain the model with permutation over reason families for the global view and path credits for the local reasons | The two answer different questions. Permutation says how much average precision depends on a family; a path credit says what moved one decline. A single SHAP table would blur the difference and, on this scikit-learn version, its base value did not match the model's own baseline | Closed |
| 37 | Report local reasons as a share of the row's absolute path movement, not as raw log-odds | The raw scores run to the thousands on this book, so the credits are unreadable on their own. The share is scale-free and keeps the ordering, and a 100% family means it was the only one that moved on the path | Closed |
| 38 | Check that path credits add up to the raw score before writing any reason | A reason table is only as good as the attribution behind it. The check caught the missing-value branch when it was first run, and it now runs on every decline set | Closed |
| 39 | Freeze each policy as a record with threshold, floor, costs, model name and feature hash, and give it a version label | A decision is only auditable if the policy can be named. The fingerprint covers the inputs a reviewer would change, so a different threshold or cost is visibly a different record rather than an unmarked rerun | Closed |
| 40 | Keep the policy registry append-only and let a rollback reactivate the old record | Overwriting the record would erase what the earlier policy did. Reactivating a known fingerprint keeps one row per real policy and still lets the team go back | Closed |
| 41 | Replay from stored scores and reconcile to the Phase 4 summary before writing the audit | Recomputing every decision is the check that matters for a decision layer. Rescoring the model would turn the page into a second model run and blur what failed when a number moves | Closed |
| 42 | Filter the dashboard in the page with plain scripts instead of shipping a server or a second data file | The project already insists on one offline file. Rendering every row and letting the script hide and sort keeps the tables readable without JavaScript and avoids a fetch that would break the offline rule | Closed |
| 43 | Put drift, fairness and replay on the dashboard as sections with their own controls | Phase 6 findings were only in memos. The same tables are now visible beside the benchmark, and the reader can change policy, dimension, line and month without rerunning a script | Closed |
| 44 | Keep the fairness chart on the combined policy when the table selector changes | The chart is a single generated image of the headline policy. Making it follow the selector would need a second image for no new information, and the caption says which policy the image shows | Closed |
| 45 | Test merchant identity as a smoothed target encoding built from earlier rows only, never as a raw category | Merchant has 693 values and a raw identifier would memorize test merchants. Expanding history on fit, fit on validation and fit plus validation on test keeps the label rule the split protocol expects, and a 100-row prior stops a thin merchant from carrying a zero or a hundred percent | Closed |
| 46 | Keep the encoding out of the model when validation loses, even though test gains | Validation average precision falls 0.0473 on the point estimate (bootstrap mean -0.0465) with an interval of -0.0927 to +0.0033, while test rises 0.0195. The choice is made on validation. Switching blocks to keep a positive number would invert the rule every earlier phase followed, and the test gain would then be reported on a feature chosen after seeing it | Closed |
| 47 | Report the merchant result as a negative finding and close the Phase 1 question | The encoded rate correlates 0.79 with the observed test rate and the top merchant falls from 2.41% to 0.88%, so the signal is not stable across periods. The generator assigns the merchant names and their fraud, which is a property of the file, so the negative result is the honest one | Closed |
| 48 | Make `scripts` a package and run each step with `python -m scripts.<name>` | Sibling imports were held together by a `sys.path.insert` in every test and four scripts. A package with `pyproject.toml` gives one import rule for tests, CI and installed use, and the module invocation keeps the direct command short | Closed |
| 49 | Pin scikit-learn to 1.6.1 in requirements and the project metadata | The local explanation reads `_predictors` and `_baseline_prediction`, which are private and can change in a minor release. The tested version is recorded in the saved artifact, and explain stops on a mismatch rather than producing credits from a different tree layout | Closed |
| 50 | Save each fitted pipeline as a compressed joblib artifact next to the database and explain that artifact | Explaining a refit was one step away from explaining a different model. The artifact stores the feature list, categorical columns, fit row count and scikit-learn version. Explain reconciles its scores to `model_scores` before writing any reason. The files stay out of git like the database | Closed |
| 51 | Add a CI job for tests, a licence and package metadata, and keep lint out of the gate | The suite already uses a synthetic fixture, so CI needs no Kaggle files. The code has long lines and test-only helpers that a default linter would flag, so the gate is the test suite. Lint can be added later with an agreed rule set | Closed |

## Open questions

- ~~Does the fraud rate level shift between the training file and the test file?~~ **Answered:**
  0.579% in training, 0.386% in test (33% relative fall), while category rankings hold (r=1.00).
  Phase 4 now has to show whether a validation-chosen threshold still transfers.
- ~~How much does the false-decline friction term move the optimal threshold?~~ **Answered:** at
  high friction the model's optimal decline rate falls from 0.64% to 0.50%, and the combined
  policy loses its edge ($771,540 against $948,420 for the model).
- ~~Does a combined policy (model score OR amount >= $500) beat either alone on dollars?~~
  **Answered at base costs:** yes by point estimate, $997,685 against $976,445, but not by a
  separated interval. The answer flips under high friction.
- ~~Phase 5 has to decide whether the segment benchmark and dashboard use the combined policy or
  the cheaper model-only point.~~ **Answered:** the dashboard shows both, with the combined policy
  in the KPI row and the full policy table underneath, because the sensitivity table is what decides
  which one an issuer would run.
- ~~Does a threshold fixed on validation stay calibrated on each later month?~~ **Answered:** the
  score PSI against validation is at most 0.014 across six test months. The one flagged month,
  December 2020, comes from spend_last_24h at 0.427 while the score stays at 0.014, so the flag is a
  volume effect in a feature the model uses in interactions. Recall at the frozen threshold ranges
  from 84.9% to 90.1%.
- ~~Does the combined policy spread its false declines evenly across age, city size and state?~~
  **Answered:** age stays between 0.62 and 1.15 on the false-decline index, city size between 0.97
  and 1.22. Four states pass 1.25 on the point estimate (NH, WY, CO, ID), and every one of their
  intervals reaches below it. The under-25 band carries the lightest burden, and removing the
  under-18 rows does not change that.
- ~~Should the dashboard become interactive, and where do the Phase 6 checks appear?~~ **Answered:** the
  segment, fairness and drift pages filter in the page with no fetch, the Phase 6 checks have their
  own dashboard sections, and the fairness chart stays on the headline policy while the table follows
  the selector.
- ~~Can a past decline be replayed from a named policy version?~~ **Answered:** three policy records
  replay byte-for-byte from `model_scores`, and each matches the Phase 4 summary (largest gap $0.00
  on net savings, count gaps zero). A changed threshold or cost gets a new version; a rollback
  reactivates the earlier record.
- ~~What does the model react to, and can a decline carry a readable reason?~~ **Answered:** amount
  is the largest family on permutation (0.70 point AP drop, 31.2% of the positive drops), then
  merchant category at 26.0%. Amount is the first reason on 5,723 of the 8,230 declines. The path
  credits add up to the model's raw score, which is checked before any reason is written.
- ~~Is the `merchant` field informative beyond `category`?~~ **Answered:** no on this file. A
  time-aware smoothed encoding lowers validation average precision by 0.0473 (bootstrap mean
  -0.0465, interval -0.0927 to +0.0033) and is left out. Test average precision rises, and the
  disagreement is reported rather than used to reverse the choice.
- ~~Should the fitted model be persisted, or is a checked refit enough?~~ **Answered:** model.py
  writes joblib artifacts next to the database, explain loads the gradient-boosting one and checks
  its version, features and scores before writing a reason. The artifacts are gitignored.
- Small states and rare categories: keep them in the benchmark with a minimum-size flag, or
  suppress them? Current choice is to keep and flag, so the dashboard does not hide thin cells.
- ~~Phase 6 has to decide how much of the dashboard becomes interactive filtering rather than static
  tabs, and whether the drift and fairness checks get their own page.~~ **Answered:** segment,
  fairness and drift all filter in the page, and the checks have their own dashboard sections.
