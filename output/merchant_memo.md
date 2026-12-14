# Merchant identity as a target encoding

Phase 1 left one question open: does the `merchant` field add anything once
`category` is in the model? It is high-cardinality, so it enters as a smoothed
target encoding and never as a raw identifier.

The encoding is time-aware. A fit row sees only earlier fit rows. A validation row
sees the fit block, and a test row sees fit plus validation. No row sees its own
label, and no test label is used to build a feature. A merchant without history
falls back to the book rate, and thinning pulls a merchant toward the book rate
with 100 pseudo-rows.

## Result

| Model | Split | Rows | Average precision | ROC AUC |
|---|---|---|---|---|
| base | validation | 198,982 | 0.7439 | 0.9387 |
| base | test | 555,719 | 0.6504 | 0.9282 |
| candidate | validation | 198,982 | 0.6966 | 0.9412 |
| candidate | test | 555,719 | 0.6699 | 0.9392 |

Validation average precision falls from 0.7439 to 0.6966, a
bootstrap mean change of -0.0465 with an interval of
-0.0927 to +0.0033 over 200 resamples.
Test goes from 0.6504 to 0.6699.

The validation and test answers point in different directions. The encoding is chosen on
validation, where it does not pay, and the test gain is not evidence for a feature that
lost on the block used to choose it. The disagreement is itself a reason to be cautious
about merchant identity on this file, and a second validation window would be needed
before adopting it.

Decision: keep it out of the model. The validation change is -0.0473 against a +0.0020 bar, and the bootstrap mean is -0.0465 with an interval that includes zero.

## Largest merchants by encoded rate

Among merchants with at least 200 test rows, the highest
smoothed rates are fraud_Herman, Treutel and Dickens 2.41%; fraud_Kozey-Boehm 2.35%; fraud_Schmeler, Bashirian and Price 2.10%; fraud_Jast Ltd 2.02%; fraud_Kuhic LLC 2.01%.

The scatter compares the fit rate with the observed test rate. Points near the
diagonal would mean the merchant rate carried forward; the spread above and below
it is the part a target encoding cannot know in advance.

## Limits

- The merchant list is synthetic. Sparkov assigns a fixed merchant pool and its
  generator decides which merchant sees fraud, so a merchant effect here is partly
  the generator's recipe. A real book needs a merchant master and a stable history.
- A target encoding leaks if it is built carelessly. This page builds it from earlier
  rows only, but a production feature store would need the same discipline and a
  backfill check.
- The comparison is one model class on one validation block. A different encoder or
  a different model could reach a different decision.
