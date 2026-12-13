# False-decline burden

Simulated card transactions, Sparkov dataset. The policy is the Phase 4 combined
policy: the cost-optimal model score or any transaction of $500 and over.
The measure is the false-decline rate, the share of a group's legitimate transactions
that the policy declines. The index divides it by the book rate.

- Book: 555,719 test transactions, false-decline rate 1.129%
- Size floor for ranking: 556 transactions
- Screening line: index above 1.25

| Dimension | Groups ranked | Lowest index | Highest index | Most burdened | Above line |
|---|---|---|---|---|---|
| Cardholder age | 6 | 0.62 | 1.15 | 35-44 | 0 |
| City size | 5 | 0.97 | 1.22 | 500k+ | 0 |
| State | 49 | 0.41 | 1.47 | NH | 4 |

## What the table says

Cardholder age stays inside the line, with the index running from 0.62 to 1.15.
City size stays inside the line, with the index running from 0.97 to 1.22.

Four states cross the line on the point estimate: NH (1.47, n=3,449), WY (1.42, n=8,454), CO (1.40,
n=5,886), ID (1.29, n=2,490).
Every one of their intervals reaches below the line, so the group is worth watching and does not
support a claim that geography drives the decision.

## Under-18 sensitivity

Under-18 cardholders are a generator artifact. The <25 band is the only band they
touch, so it is reported with and without them.

| Variant | <25 transactions | Book rate | <25 rate | <25 index |
|---|---|---|---|---|
| all ages | 46,314 | 1.129% | 0.698% | 0.62 |
| 18 and over | 40,022 | 1.135% | 0.712% | 0.63 |

Under-18s are declined at a lower rate than the book, so removing them raises the
<25 band's rate rather than lowering it. The band still sits below average.

## Limits

- The dataset has no protected attribute. Age is a person-level proxy, and state
  and city size are geography proxies. This is a burden review, not a fair-lending
  or disparate-impact test.
- False-decline cost is modelled, not observed, and a declined legitimate purchase
  here costs $4 plus 1.8% of the ticket. The count of people affected is the same
  under any cost assumption, which is why the page counts transactions.
- The index compares each group with this book. It says nothing about another
  portfolio, and the synthetic generator decides much of the group mix.
- Small groups are noisy. The Wilson interval is shown for every rate, and the size
  floor keeps a few hundred rows out of the ranking.
