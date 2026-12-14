# Case study: fraud analytics and simulated authorization decisions

## 1. Context

A card issuer sees about 5 frauds in every 1,000 transactions. The cost of missing one is the
whole ticket; the cost of declining a good one is a lost margin plus customer friction. The
business question here is where fraud is concentrated and what a decline policy costs at the
margin, which is narrower than asking whether fraud can be detected.

**Data.** Sparkov simulated credit-card transactions, 1.85M rows, January 2019 to December 2020,
distributed on Kaggle. Synthetic. No real cardholder or issuer data.

**What this is not.** No real approve/decline field exists in the source. Authorization decisions
here are computed by the project. There is no competitor dataset, so the peer question becomes a
segment-versus-portfolio benchmark.

## 2. Approach

| Phase | Question | Output |
|---|---|---|
| 0 | Is the data clean and safe to use? | schema, hashed card id, SQL quality gate |
| 1 | Where is fraud concentrated? | segment table, five figures, one-page memo |
| 2 | What does a simple rule cost? | rule table, dollar confusion matrix |
| 3 | Does a model beat the rules? | time-split comparison, PR AUC, recall at fixed false declines |
| 4 | At what score should we decline? | threshold curve, sensitivity table, bootstrap CI |
| 5 | Which segments lag the portfolio? | gap analysis, Power BI dashboard, executive memo |
| 6 | What would production work need? | drift, fairness, explainability, replay |

## 3. Method decisions that matter

- **Segment, don't classify, first.** With a 0.5% base rate, a segment table says more in one page
  than a model does in a week. The model has to beat a baseline that a risk head can read.
- **Split by time.** Card behaviour drifts; a random split lets the same card appear on both sides
  and inflates every metric.
- **Past-only features.** Every velocity feature ends at `1 PRECEDING`. A pytest checks that
  changing a later transaction cannot change an earlier row's features.
- **Dollars, not counts.** A rule that catches many small frauds and misses the large ones looks
  good on a count-based confusion matrix and loses money.
- **Assumptions in config.** Costs live in `config/params.yaml` and are varied in Phase 4.

## 4. Findings

**Phase 1.** Transactions of $250 or more were 2.9% of the book and 98% of fraud value, and the
22:00 hour ran at 5.0x the 0.52% portfolio rate. `shopping_net`, `misc_net` and `grocery_pos` held
75% of fraud dollars, with `shopping_net` alone at 43%. Geography, age and city size separated
little: the top states sat close to the portfolio rate, and city-size bands ran from 0.49% to
0.55%. Category rates correlated at 1.00 between the two periods while the overall rate fell 33%,
so the ranking travels and the level does not.

**Phase 2.** Three rules (amount >= $500; night and amount >= $250; high-risk category and amount
>= $250) declined 1.97% of the test book, caught 73.2% of frauds and 97.7% of fraud value, and
produced 9,366 false declines (1.69% of legitimate transactions, 5.97 good customers per fraud
caught). Under stated cost assumptions the policy is worth $951,931 on the test period against
doing nothing. A fourth rule that skipped the amount floor was rejected on validation because it
declined 9.3% of the book for little extra capture.

**Phase 3.** Histogram gradient boosting reached a PR AUC of 0.650 on test and caught 88.6% of
frauds and 89.9% of fraud value at a 0.93% false-decline rate. The rule policy caught 73.2% and
97.7% at 1.69%. The model more than halved false declines per fraud caught (2.70 against 5.97) and
gained $3,419 of net savings, so it wins on the review-queue trade and only matches the rules on
dollars. Amount is close to a sufficient statistic in this generator, and a $500 floor already
captures almost every large fraud. The validation PR AUC of 0.744 is not quoted as the result.

**Phase 4.** Choosing the threshold by net dollars on validation produced a model that declines
0.64% of the test book and projects $976,445 net, with a 95% card-bootstrap interval of $855k to
$1.10M. Adding a $500 amount override raised the point estimate and caught 98.4% of fraud value at
1.13% false declines, for $997,685 net. The Phase 2 rules project $951,931. The intervals overlap,
so the ranking is directional. Against a threshold chosen with hindsight on test, the
validation-chosen model loses $2,503, which says the transfer is clean. Five cost scenarios show
the ranking moving: expensive false declines favour the cheaper model point, cheap ones favour the
combined policy, and recovery lowers the optimal decline rate.

**Phase 5.** The benchmark prices every segment against the portfolio's 3.946% fraud-value
rate. Amount dominates, which is the authorization lever the Phase 4 override already uses: the
$500+ band runs at 21.6% fraud and holds 90% of the $1.88M positive gap a year in that dimension.
Merchant category is the actionable result, with `shopping_net`, `misc_net` and `shopping_pos`
carrying $1.40M of excess a year and a train/test rank correlation of 0.99. Hour holds at 0.67.
Geography does not: the state ranking correlates at 0.18 between periods and the city-size ranking
is negative, so both are reported and flagged rather than recommended. The gaps are a ceiling, not
a savings forecast, because the generator created the concentration. The dashboard renders the
benchmark, the policy result and the sensitivity table into one offline HTML file.

**Phase 6, drift.** The frozen model was compared with the validation block month by month. The
score holds at a PSI of 0.014 or less across six months, so the Phase 3 threshold stays calibrated
on this book. December is the only flagged month, and the flag comes from spend_last_24h at 0.427
while the score moves to 0.014. December carries 139,538 rows against 69k to 89k elsewhere, and a
24-hour spend window grows with volume, so the feature is following the calendar. Reporting the
feature and the score side by side is what separates a real decision shift from a busy month.

**Phase 6, fairness.** At the combined policy the book false-decline rate is 1.129%, and the page
asks which groups carry more of it. Age stays inside the 1.25 screening line, from 0.62 for under-25s
to 1.15 for the 35-44 band, and city size runs from 0.97 to 1.22. Four states cross the line on the
point estimate, NH at 1.47, WY at 1.42, CO at 1.40 and ID at 1.29, but every one of their Wilson
intervals reaches below it. The finding is a short watch list, reported as a burden review on
proxies, because the data has no protected attribute.

**Phase 6, reason codes.** Shuffling one reason family at a time on a validation sample puts amount
first, with a 0.70 point drop in average precision and 31.2% of the positive drops, then merchant
category at 26.0%, age at 11.9% and geography at 10.2%. For the 8,230 declines the three strongest
positive path credits become a short reason string, and amount is the first reason on 5,723 of them.
That is the ticket size doing the same work the Phase 4 override does, which makes the explanation
useful precisely because it is not surprising. The page loads the joblib pipeline that produced
`model_scores` instead of refitting, checks its feature list and scikit-learn version, and confirms
it reproduces the stored scores. The path credits are checked to add up to the model's raw score,
and the page says plainly that they describe this model on this file.

**Phase 6, decision replay.** The three policy points are frozen into records with their threshold,
floor, costs and a feature hash, then replayed from the stored scores. Each replay matches the
Phase 4 summary to the cent: the combined policy stays at $997,685 net, 8,230 declines and 6,250
false declines, with a decision hash over the full test book. A changed record earns the next
version and the earlier one is marked superseded; a rollback reactivates the old record. That makes
a past decline answerable with a named version instead of a rerun of today's code.

**Phase 6, dashboard filters.** The single offline HTML file now carries the Phase 6 pages beside the
benchmark. A reader can search the segment table, set a minimum excess and a size floor, switch the
fairness view between the two policies and move its line, and step through drift by month. The rows
hold their data as attributes, so the filters only hide and sort them. Every table is in the file
before the script runs, and the file keeps its no-network rule.

**Phase 6, merchant identity.** Phase 1 left one question open: does the merchant field add anything
once category is in the model? Merchant is high-cardinality and the names look synthetic, so it was
tested as a smoothed target encoding built from earlier rows only. The Phase 3 model was refit with
and without it. Validation average precision falls from 0.7439 to 0.6966, with a bootstrap mean
change of -0.0465 and a card-bootstrap interval of -0.0927 to +0.0033, so the feature stays out.
Test average precision rises from 0.6504 to 0.6699, and that disagreement is the interesting part:
taking the block that flatters the feature would invert the protocol every earlier choice followed.
The encoded fit rate correlates 0.79 with the observed test rate, and the strongest merchant falls
from 2.41% on fit to 0.88% on test, which reads as the generator's assignment rather than a stable
merchant effect.

## 5. What I would do next

For a real issuer the first task is to join authorization outcomes and chargeback linkage to the
transaction stream, because both cost terms in this analysis are assumptions without them. The
second is monitoring: track score drift and the false-decline complaint rate weekly, with the
validation threshold as the reference point. The third is an experiment: run the combined policy as
a challenger against the rule baseline on a held-out population, send the $500 overrides to step-up
authentication rather than decline, and collect the attributes needed to test disparate impact.

## 6. Limitations

- Synthetic fraud is easier than real fraud, and the generator's patterns are learnable.
- False-decline cost is an assumption, not a measurement; the sensitivity table is the honest
  answer to that.
- No issuer decisions, no competitor data, no production deployment. All results are offline and
  on simulated transactions.
- The merchant encoding is a negative result on a synthetic merchant list. A real book would need a
  merchant master and a stable history before the question could be settled either way.
- The saved model is tied to scikit-learn 1.6.1 because the explanation reads private tree fields.
  The artifact records the version and the script refuses a mismatch, but a package upgrade still
  needs a refit and a rerun of the explanation.
