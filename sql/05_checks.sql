-- 05_checks.sql
-- Data-quality checks. Every query below must return ZERO rows for the table to
-- be considered healthy. scripts/checks.py parses the "-- check: name" headers,
-- runs the queries and fails the pipeline if any of them returns a row.

-- check: duplicate_trans_num
-- The source has one row per transaction; a duplicate id means the load doubled up.
SELECT trans_num, COUNT(*) AS rows_seen
FROM transactions
GROUP BY trans_num
HAVING COUNT(*) > 1;

-- check: amount_null
SELECT trans_num, amt
FROM transactions
WHERE amt IS NULL;

-- check: amount_not_positive
-- Refunds are not modelled in this dataset; any zero or negative amount is a defect.
SELECT trans_num, amt
FROM transactions
WHERE amt <= 0;

-- check: timestamp_out_of_range
SELECT trans_num, ts, unix_time
FROM transactions
WHERE unix_time < CAST(strftime('%s', '2019-01-01') AS INTEGER)
   OR unix_time >= CAST(strftime('%s', '2021-01-01') AS INTEGER);

-- check: fraud_flag_not_binary
SELECT trans_num, is_fraud
FROM transactions
WHERE is_fraud IS NULL OR is_fraud NOT IN (0, 1);

-- check: card_id_missing
SELECT trans_num
FROM transactions
WHERE card_id IS NULL OR LENGTH(card_id) <> 16;

-- check: age_out_of_range
SELECT trans_num, age
FROM transactions
WHERE age < 18 OR age > 100;

-- check: hour_out_of_range
SELECT trans_num, ts
FROM transactions
WHERE CAST(strftime('%H', ts) AS INTEGER) NOT BETWEEN 0 AND 23;

-- check: split_values
SELECT DISTINCT split
FROM transactions
WHERE split NOT IN ('train', 'test');

-- check: split_date_disagreement
-- The files are split by date; a train row after the test window starts means
-- the two files overlap and any time-based claim is unsafe.
SELECT trans_num, ts, split
FROM transactions
WHERE split = 'train'
  AND ts >= '2020-07-01'
LIMIT 100;
