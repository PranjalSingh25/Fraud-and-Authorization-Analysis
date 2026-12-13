-- 03_features.sql
-- Phase 3: past-only features. Applied by scripts/features.py.
--
-- Every window ends at 1 PRECEDING, so a transaction never sees itself, and
-- never sees anything later. That is the property tests/test_features.py checks:
-- change a future transaction and no earlier row's features may move.
--
--   txn_last_1h       count of the card's transactions in the previous hour
--   txn_last_24h      count in the previous 24 hours
--   spend_last_24h    sum of amounts in the previous 24 hours
--   avg_prior_amt     mean of all earlier amounts on the card
--   n_prior           number of earlier transactions on the card
--   secs_since_last   gap from the card's previous transaction
--   amt_ratio         this amount divided by avg_prior_amt

DROP VIEW IF EXISTS v_model;
DROP TABLE IF EXISTS features;

CREATE TABLE features AS
SELECT
    t.trans_num,
    COUNT(*)                        OVER w1h  AS txn_last_1h,
    COUNT(*)                        OVER w24h AS txn_last_24h,
    COALESCE(SUM(t.amt)             OVER w24h, 0) AS spend_last_24h,
    AVG(t.amt)                      OVER wprior AS avg_prior_amt,
    COUNT(*)                        OVER wprior AS n_prior,
    t.unix_time - LAG(t.unix_time)  OVER wcard AS secs_since_last,
    CASE WHEN AVG(t.amt) OVER wprior > 0
         THEN t.amt / (AVG(t.amt) OVER wprior) END AS amt_ratio
FROM transactions t
WINDOW
    wcard  AS (PARTITION BY t.card_id ORDER BY t.unix_time),
    w1h    AS (PARTITION BY t.card_id ORDER BY t.unix_time
               RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING),
    w24h   AS (PARTITION BY t.card_id ORDER BY t.unix_time
               RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
    wprior AS (PARTITION BY t.card_id ORDER BY t.unix_time
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);

CREATE UNIQUE INDEX idx_features_txn ON features (trans_num);

-- Model-ready view: features plus the static attributes the model is allowed to
-- see. Bands match sql/02_segments.sql so the model and the memo describe the
-- same segments.
CREATE VIEW v_model AS
SELECT
    t.trans_num,
    t.split,
    t.ts,
    t.unix_time,
    t.amt,
    t.is_fraud,
    t.category,
    CAST(strftime('%H', t.ts) AS INTEGER) AS hour,
    CAST(strftime('%w', t.ts) AS INTEGER) AS dow,
    CASE WHEN CAST(strftime('%H', t.ts) AS INTEGER) >= 22
          OR CAST(strftime('%H', t.ts) AS INTEGER) <= 5 THEN 1 ELSE 0
    END AS is_night,
    CASE
        WHEN t.city_pop <  10000 THEN '01 <10k'
        WHEN t.city_pop <  50000 THEN '02 10-50k'
        WHEN t.city_pop < 200000 THEN '03 50-200k'
        WHEN t.city_pop < 500000 THEN '04 200-500k'
        ELSE                          '05 500k+'
    END AS city_size_band,
    t.age,
    t.city_pop,
    t.merch_km_from_home,
    f.txn_last_1h,
    f.txn_last_24h,
    f.spend_last_24h,
    f.n_prior,
    f.avg_prior_amt,
    f.secs_since_last,
    f.amt_ratio
FROM transactions t
JOIN features f ON f.trans_num = t.trans_num;
