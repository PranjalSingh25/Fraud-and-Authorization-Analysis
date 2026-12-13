-- 06_benchmark.sql
-- Phase 5: segment benchmark against the portfolio, in dollars.
--
-- For each segment:
--   expected fraud value = segment spend * (portfolio fraud value / portfolio spend)
--   excess fraud value   = observed fraud value - expected
--
-- Excess sums to roughly zero across the segments of one dimension, so a
-- positive segment is paid for by negative ones. Annual figures divide by two
-- because the book spans 2019 and 2020.
--
-- Applied by scripts/benchmark.py after sql/02_segments.sql (v_txn).

DROP TABLE IF EXISTS segment_benchmark;

CREATE TABLE segment_benchmark AS
WITH long AS (
    SELECT 'category'        AS dimension, category        AS segment, is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'state',                         state,                     is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'hour',                          printf('%02d', hour),      is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'amt_band',                      amt_band,                  is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'age_band',                      age_band,                  is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'city_size_band',                city_size_band,            is_fraud, amt, split FROM v_txn
    UNION ALL
    SELECT 'time_band',                     CASE WHEN is_night = 1 THEN 'night 22-05'
                                                  ELSE 'day 06-21' END,
                                            is_fraud, amt, split FROM v_txn
),
agg AS (
    SELECT
        dimension,
        segment,
        COUNT(*)                                                    AS n,
        SUM(amt)                                                    AS amount,
        SUM(is_fraud)                                               AS frauds,
        SUM(CASE WHEN is_fraud = 1 THEN amt ELSE 0 END)             AS fraud_amt,
        SUM(CASE WHEN split = 'train' THEN amt ELSE 0 END)          AS train_amt,
        SUM(CASE WHEN split = 'train' AND is_fraud = 1 THEN amt ELSE 0 END) AS train_fraud_amt,
        SUM(CASE WHEN split = 'test'  THEN amt ELSE 0 END)          AS test_amt,
        SUM(CASE WHEN split = 'test'  AND is_fraud = 1 THEN amt ELSE 0 END) AS test_fraud_amt
    FROM long
    GROUP BY dimension, segment
),
portfolio AS (
    SELECT
        SUM(amt)                                                    AS amount,
        SUM(CASE WHEN is_fraud = 1 THEN amt ELSE 0 END)             AS fraud_amt,
        SUM(CASE WHEN split = 'train' THEN amt ELSE 0 END)          AS train_amt,
        SUM(CASE WHEN split = 'train' AND is_fraud = 1 THEN amt ELSE 0 END) AS train_fraud_amt,
        SUM(CASE WHEN split = 'test'  THEN amt ELSE 0 END)          AS test_amt,
        SUM(CASE WHEN split = 'test'  AND is_fraud = 1 THEN amt ELSE 0 END) AS test_fraud_amt
    FROM transactions
)
SELECT
    a.dimension,
    a.segment,
    a.n,
    ROUND(a.amount, 2)                                              AS amount_usd,
    a.frauds,
    ROUND(a.fraud_amt, 2)                                           AS fraud_value_usd,
    ROUND(100.0 * a.frauds / a.n, 3)                                AS fraud_rate_pct,
    ROUND(100.0 * a.fraud_amt / a.amount, 3)                        AS fraud_value_rate_pct,
    ROUND((a.fraud_amt / a.amount) / (p.fraud_amt / p.amount), 3)   AS lift,
    ROUND(a.amount * (p.fraud_amt / p.amount), 2)                   AS expected_fraud_value_usd,
    ROUND(a.fraud_amt - a.amount * (p.fraud_amt / p.amount), 2)     AS excess_fraud_value_usd,
    CASE WHEN a.train_amt > 0
         THEN ROUND(a.train_fraud_amt - a.train_amt * (p.train_fraud_amt / p.train_amt), 2)
    END                                                             AS excess_train_usd,
    CASE WHEN a.test_amt > 0
         THEN ROUND(a.test_fraud_amt - a.test_amt * (p.test_fraud_amt / p.test_amt), 2)
    END                                                             AS excess_test_usd
FROM agg a
CROSS JOIN portfolio p;
