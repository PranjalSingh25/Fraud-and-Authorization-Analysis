-- 01_schema.sql
-- Physical schema for the cleaned transaction table. Loaded by scripts/load_data.py.
-- PII is removed before insert: no name, street, card number, date of birth, job,
-- zip or precise home coordinates. The card number is replaced by a salted hash.
-- Home-to-merchant distance is computed at load time and the coordinates discarded.

DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS load_audit;

CREATE TABLE transactions (
    trans_num           TEXT PRIMARY KEY,   -- transaction id from the source file
    card_id             TEXT NOT NULL,      -- sha256(salt || cc_num), 16 hex chars
    ts                  TEXT NOT NULL,      -- local transaction timestamp, 'YYYY-MM-DD HH:MM:SS'
    unix_time           INTEGER NOT NULL,   -- epoch seconds, from the source file
    amt                 REAL NOT NULL,      -- transaction amount, USD
    category            TEXT NOT NULL,
    merchant            TEXT NOT NULL,
    state               TEXT NOT NULL,
    city_pop            INTEGER,
    age                 REAL,               -- cardholder age in years at transaction time
    merch_km_from_home  REAL,               -- haversine distance, km
    is_fraud            INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),
    split               TEXT NOT NULL CHECK (split IN ('train', 'test')),
    source_file         TEXT NOT NULL
);

CREATE INDEX idx_txn_card_time ON transactions (card_id, unix_time);
CREATE INDEX idx_txn_time      ON transactions (unix_time);
CREATE INDEX idx_txn_fraud     ON transactions (is_fraud);

-- What was loaded, when, from which files, and how much fraud it contained.
CREATE TABLE load_audit (
    loaded_at       TEXT NOT NULL,
    source_file     TEXT NOT NULL,
    rows_loaded     INTEGER NOT NULL,
    fraud_rows      INTEGER NOT NULL,
    min_ts          TEXT NOT NULL,
    max_ts          TEXT NOT NULL,
    hashed_cards    INTEGER NOT NULL,
    -- How far the source unix_time sat from the calendar timestamp. The loader
    -- rebuilds unix_time from ts, so this records what was changed, and why.
    unix_offset_min_s INTEGER NOT NULL,
    unix_offset_max_s INTEGER NOT NULL
);
