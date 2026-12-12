-- 02_segments.sql
-- Phase 1: where fraud concentrates, by count and by dollars.
-- Applied by scripts/report.py after 01_schema.sql. Produces:
--   v_txn      one row per transaction with derived bands
--   portfolio  whole-book fraud rate, split by period
--   segments   long table: (dimension, segment) -> counts, rate, value share, rank

DROP VIEW  IF EXISTS v_txn;
DROP TABLE IF EXISTS portfolio;
DROP TABLE IF EXISTS segments;

CREATE VIEW v_txn AS
SELECT
    t.*,
    CAST(strftime('%H', t.ts) AS INTEGER) AS hour,
    CAST(strftime('%w', t.ts) AS INTEGER) AS dow,
    CASE
        WHEN CAST(strftime('%H', t.ts) AS INTEGER) >= 22
          OR CAST(strftime('%H', t.ts) AS INTEGER) <= 5 THEN 1 ELSE 0
    END AS is_night,
    CASE
        WHEN amt <  10  THEN '01 <$10'
        WHEN amt <  50  THEN '02 $10-50'
        WHEN amt < 100  THEN '03 $50-100'
        WHEN amt < 250  THEN '04 $100-250'
        WHEN amt < 500  THEN '05 $250-500'
        ELSE                 '06 $500+'
    END AS amt_band,
    CASE
        WHEN age < 25 THEN '01 <25'
        WHEN age < 35 THEN '02 25-34'
        WHEN age < 45 THEN '03 35-44'
        WHEN age < 55 THEN '04 45-54'
        WHEN age < 65 THEN '05 55-64'
        ELSE               '06 65+'
    END AS age_band,
    CASE
        WHEN city_pop <  10000 THEN '01 <10k'
        WHEN city_pop <  50000 THEN '02 10-50k'
        WHEN city_pop < 200000 THEN '03 50-200k'
        WHEN city_pop < 500000 THEN '04 200-500k'
        ELSE                        '05 500k+'
    END AS city_size_band
FROM transactions t;

-- Whole-book rate, and the same rate computed separately in each period, so a
-- shift between the training and test windows is visible rather than assumed.
CREATE TABLE portfolio AS
SELECT
    COUNT(*)                                             AS n,
    SUM(is_fraud)                                        AS frauds,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3)           AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amt END), 2)   AS fraud_amt,
    ROUND(AVG(amt), 2)                                   AS avg_amt,
    ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN amt END)
                  / SUM(amt), 2)                         AS fraud_value_share_pct,
    ROUND(100.0 * SUM(CASE WHEN split = 'train' THEN is_fraud END)
                  / NULLIF(SUM(CASE WHEN split = 'train' THEN 1 END), 0), 3)
                                                         AS train_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN split = 'test'  THEN is_fraud END)
                  / NULLIF(SUM(CASE WHEN split = 'test'  THEN 1 END), 0), 3)
                                                         AS test_rate_pct,
    MIN(ts)                                              AS min_ts,
    MAX(ts)                                              AS max_ts
FROM transactions;

CREATE TABLE segments AS
WITH long AS (
    SELECT 'category'  AS dimension, category       AS segment, is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'state',                   state,                    is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'hour',                    printf('%02d', hour),     is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'amt_band',                amt_band,                 is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'age_band',                age_band,                 is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'city_size_band',          city_size_band,           is_fraud, amt, split, city_pop FROM v_txn
    UNION ALL
    SELECT 'period',                  CASE WHEN split = 'train' THEN 'train (2019-01 to 2020-06)'
                                           ELSE 'test (2020-06-21 to 2020-12)' END,
                                      is_fraud, amt, split, city_pop FROM v_txn
),
agg AS (
    SELECT
        dimension,
        segment,
        COUNT(*)                                                   AS n,
        SUM(is_fraud)                                              AS frauds,
        SUM(CASE WHEN is_fraud = 1 THEN amt ELSE 0 END)            AS fraud_amt,
        AVG(amt)                                                   AS avg_amt,
        SUM(CASE WHEN split = 'train' THEN 1 ELSE 0 END)           AS n_train,
        SUM(CASE WHEN split = 'train' THEN is_fraud ELSE 0 END)    AS frauds_train,
        SUM(CASE WHEN split = 'test'  THEN 1 ELSE 0 END)           AS n_test,
        SUM(CASE WHEN split = 'test'  THEN is_fraud ELSE 0 END)    AS frauds_test
    FROM long
    GROUP BY dimension, segment
)
SELECT
    dimension,
    segment,
    n,
    frauds,
    ROUND(100.0 * frauds / n, 3)                                        AS fraud_rate_pct,
    ROUND(100.0 * frauds / SUM(frauds) OVER (PARTITION BY dimension), 2) AS share_of_fraud_count_pct,
    ROUND(fraud_amt, 2)                                                 AS fraud_amt,
    ROUND(100.0 * fraud_amt / SUM(fraud_amt) OVER (PARTITION BY dimension), 2)
                                                                        AS share_of_fraud_value_pct,
    ROUND(avg_amt, 2)                                                   AS avg_amt,
    n_train,
    frauds_train,
    ROUND(100.0 * frauds_train / NULLIF(n_train, 0), 3)                 AS train_rate_pct,
    n_test,
    frauds_test,
    ROUND(100.0 * frauds_test / NULLIF(n_test, 0), 3)                   AS test_rate_pct,
    RANK() OVER (PARTITION BY dimension ORDER BY 1.0 * frauds / n DESC) AS rnk
FROM agg;
