-- 04_decisions.sql
-- Phase 2: one row per transaction holding each rule's decision.
-- Applied by scripts/rules.py, which binds the thresholds from params.yaml.
--
-- Rules:
--   r_amount          R1: amount >= rules.amount_usd
--   r_night_amount    R2: night window AND amount >= rules.night_amount_usd
--   r_category_amount R3: high-risk category AND amount >= rules.category_amount_usd
--   r_category_night  R4: high-risk category AND night (evaluated, rejected)
--   declined          policy: R1 OR R2 OR R3
--
-- Decisions are stored rather than recomputed at report time so the exact
-- authorization applied to every transaction is auditable after the fact.

DROP TABLE IF EXISTS decisions;

CREATE TABLE decisions (
    trans_num       TEXT PRIMARY KEY,
    card_id         TEXT NOT NULL,
    split           TEXT NOT NULL,
    ts              TEXT NOT NULL,
    hour            INTEGER NOT NULL,
    category        TEXT NOT NULL,
    amt             REAL NOT NULL,
    is_fraud        INTEGER NOT NULL,
    r_amount        INTEGER NOT NULL CHECK (r_amount IN (0, 1)),
    r_night_amount  INTEGER NOT NULL CHECK (r_night_amount IN (0, 1)),
    r_category_amount INTEGER NOT NULL CHECK (r_category_amount IN (0, 1)),
    r_category_night  INTEGER NOT NULL CHECK (r_category_night IN (0, 1)),
    declined        INTEGER NOT NULL CHECK (declined IN (0, 1)),
    policy_version  TEXT NOT NULL
);

CREATE INDEX idx_decisions_split ON decisions (split);
CREATE INDEX idx_decisions_declined ON decisions (declined);
