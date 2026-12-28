/*
================================================================================
Payment Card Transaction Monitoring - SQL Server (T-SQL) Analytical Queries
================================================================================
Purpose:
  Production-grade T-SQL queries for rolling velocity surveillance, leak-free
  cardholder baseline anomaly scoring, ATM structuring detection, and dormant
  reactivation / impossible-travel forensic auditing.

Assumed Table Schema: dbo.card_transactions
  - transaction_id    VARCHAR(32)   PRIMARY KEY
  - card_token        VARCHAR(32)   NOT NULL
  - account_id        VARCHAR(32)   NOT NULL
  - customer_segment  VARCHAR(32)   NOT NULL
  - home_country      CHAR(2)       NOT NULL
  - tx_timestamp      DATETIME2(3)  NOT NULL
  - amount            DECIMAL(12,2) NOT NULL
  - currency          CHAR(3)       NOT NULL
  - mcc               CHAR(4)       NOT NULL
  - merchant_id       VARCHAR(32)   NOT NULL
  - merchant_country  CHAR(2)       NOT NULL
  - channel           VARCHAR(10)   NOT NULL  -- POS | CNP | ATM
  - card_present      BIT           NOT NULL
  - auth_status       VARCHAR(16)   NOT NULL  -- APPROVED | DECLINED
  - latitude          FLOAT         NULL
  - longitude         FLOAT         NULL
  - city              VARCHAR(64)   NULL

Recommended Index:
  CREATE NONCLUSTERED INDEX IX_card_tx_token_ts
  ON dbo.card_transactions (card_token, tx_timestamp)
  INCLUDE (amount, channel, card_present, auth_status, mcc, merchant_country, latitude, longitude);
================================================================================
*/

--------------------------------------------------------------------------------
-- 1. CARD TESTING / BIN ENUMERATION: 15-Minute Rolling Micro-Auth & Decline Burst
--------------------------------------------------------------------------------
WITH Velocity15Min AS (
    SELECT
        cur.transaction_id,
        cur.card_token,
        cur.tx_timestamp,
        cur.amount,
        cur.auth_status,
        cur.channel,
        cur.mcc,
        vel.tx_count_15m,
        vel.micro_or_decline_count_15m,
        vel.prior_micro_or_decline_15m
    FROM dbo.card_transactions AS cur
    CROSS APPLY (
        SELECT
            COUNT(*) AS tx_count_15m,
            SUM(CASE WHEN prev.amount <= 5.00 OR prev.auth_status = 'DECLINED' THEN 1 ELSE 0 END) AS micro_or_decline_count_15m,
            SUM(
                CASE
                    WHEN prev.transaction_id <> cur.transaction_id
                     AND (prev.amount <= 5.00 OR prev.auth_status = 'DECLINED')
                    THEN 1 ELSE 0
                END
            ) AS prior_micro_or_decline_15m
        FROM dbo.card_transactions AS prev
        WHERE prev.card_token = cur.card_token
          AND prev.tx_timestamp BETWEEN DATEADD(MINUTE, -15, cur.tx_timestamp) AND cur.tx_timestamp
    ) AS vel
)
SELECT
    transaction_id,
    card_token,
    tx_timestamp,
    amount,
    auth_status,
    tx_count_15m,
    micro_or_decline_count_15m,
    prior_micro_or_decline_15m,
    'RULE_CARD_TESTING' AS alert_code
FROM Velocity15Min
WHERE (prior_micro_or_decline_15m >= 3 AND amount >= 50.00)
   OR (micro_or_decline_count_15m >= 4)
ORDER BY tx_timestamp DESC;
GO

--------------------------------------------------------------------------------
-- 2. HIGH-RISK MCC + CARD-NOT-PRESENT (CNP) ANOMALY (Leak-Free Expanding Baseline)
--------------------------------------------------------------------------------
WITH CardholderBaseline AS (
    SELECT
        transaction_id,
        card_token,
        customer_segment,
        home_country,
        tx_timestamp,
        amount,
        mcc,
        merchant_id,
        merchant_country,
        channel,
        auth_status,
        COUNT(CASE WHEN auth_status = 'APPROVED' AND amount > 5.00 THEN 1 END) OVER (
            PARTITION BY card_token
            ORDER BY tx_timestamp, transaction_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_approved_tx_count,
        AVG(CASE WHEN auth_status = 'APPROVED' AND amount > 5.00 THEN CAST(amount AS FLOAT) END) OVER (
            PARTITION BY card_token
            ORDER BY tx_timestamp, transaction_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_amount_mean,
        STDEV(CASE WHEN auth_status = 'APPROVED' AND amount > 5.00 THEN CAST(amount AS FLOAT) END) OVER (
            PARTITION BY card_token
            ORDER BY tx_timestamp, transaction_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_amount_std
    FROM dbo.card_transactions
),
ScoredCNP AS (
    SELECT
        *,
        COALESCE(prior_amount_mean, CASE WHEN customer_segment = 'VIP_HIGH_SPEND' THEN 650.0 ELSE 60.0 END) AS effective_mean,
        CASE
            WHEN prior_approved_tx_count >= 3 AND prior_amount_std IS NOT NULL THEN
                CASE
                    WHEN prior_amount_std < 25.0 THEN 25.0
                    ELSE prior_amount_std
                END
            WHEN customer_segment = 'VIP_HIGH_SPEND' THEN 250.0
            ELSE 35.0
        END AS effective_std
    FROM CardholderBaseline
)
SELECT
    transaction_id,
    card_token,
    tx_timestamp,
    amount,
    mcc,
    merchant_country,
    ROUND(effective_mean, 2) AS baseline_mean,
    ROUND((amount - effective_mean) / effective_std, 2) AS amount_zscore,
    'RULE_HIGH_RISK_CNP_ANOMALY' AS alert_code
FROM ScoredCNP
WHERE channel = 'CNP'
  AND mcc IN ('4829', '5732', '5944', '5967', '6051', '7995')
  AND amount >= 250.00
  AND (
        ((amount - effective_mean) / effective_std) >= 2.5
        OR (merchant_country <> home_country AND (amount / NULLIF(effective_mean, 0)) >= 2.5)
      )
ORDER BY amount_zscore DESC;
GO

--------------------------------------------------------------------------------
-- 3. ATM / CASH-OUT STRUCTURING: 24-Hour Rolling Withdrawal Accumulation
--------------------------------------------------------------------------------
WITH AtmRolling24H AS (
    SELECT
        cur.transaction_id,
        cur.card_token,
        cur.tx_timestamp,
        cur.amount,
        cur.city,
        atm24.atm_count_24h,
        atm24.atm_total_24h,
        atm24.structuring_band_count_24h
    FROM dbo.card_transactions AS cur
    CROSS APPLY (
        SELECT
            COUNT(*) AS atm_count_24h,
            SUM(prev.amount) AS atm_total_24h,
            SUM(CASE WHEN prev.amount BETWEEN 300.00 AND 980.00 THEN 1 ELSE 0 END) AS structuring_band_count_24h
        FROM dbo.card_transactions AS prev
        WHERE prev.card_token = cur.card_token
          AND prev.channel = 'ATM'
          AND prev.auth_status = 'APPROVED'
          AND prev.tx_timestamp BETWEEN DATEADD(HOUR, -24, cur.tx_timestamp) AND cur.tx_timestamp
    ) AS atm24
    WHERE cur.channel = 'ATM'
      AND cur.auth_status = 'APPROVED'
)
SELECT
    transaction_id,
    card_token,
    tx_timestamp,
    amount,
    city,
    atm_count_24h,
    atm_total_24h,
    structuring_band_count_24h,
    'RULE_ATM_STRUCTURING' AS alert_code
FROM AtmRolling24H
WHERE atm_count_24h >= 3
  AND atm_total_24h >= 1500.00
  AND amount <= 980.00
  AND structuring_band_count_24h >= 2
ORDER BY atm_total_24h DESC;
GO

--------------------------------------------------------------------------------
-- 4. IMPOSSIBLE TRAVEL (CARD-PRESENT) & DORMANT REACTIVATION AUDIT
--------------------------------------------------------------------------------
WITH AllCardLag AS (
    SELECT
        transaction_id,
        card_token,
        tx_timestamp,
        amount,
        channel,
        card_present,
        auth_status,
        city,
        latitude,
        longitude,
        DATEDIFF(MINUTE,
            LAG(tx_timestamp) OVER (PARTITION BY card_token ORDER BY tx_timestamp, transaction_id),
            tx_timestamp
        ) / 1440.0 AS days_since_last_tx
    FROM dbo.card_transactions
),
CardPresentPairs AS (
    SELECT
        transaction_id,
        card_token,
        tx_timestamp,
        amount,
        city,
        latitude,
        longitude,
        LAG(tx_timestamp) OVER (PARTITION BY card_token ORDER BY tx_timestamp, transaction_id) AS prev_cp_ts,
        LAG(city) OVER (PARTITION BY card_token ORDER BY tx_timestamp, transaction_id) AS prev_cp_city,
        LAG(latitude) OVER (PARTITION BY card_token ORDER BY tx_timestamp, transaction_id) AS prev_cp_lat,
        LAG(longitude) OVER (PARTITION BY card_token ORDER BY tx_timestamp, transaction_id) AS prev_cp_lon
    FROM dbo.card_transactions
    WHERE card_present = 1
      AND latitude IS NOT NULL
      AND longitude IS NOT NULL
),
GeoVelocity AS (
    SELECT
        transaction_id,
        card_token,
        tx_timestamp,
        prev_cp_ts,
        prev_cp_city,
        city,
        DATEDIFF(SECOND, prev_cp_ts, tx_timestamp) / 3600.0 AS cp_hours_diff,
        6371.0 * ACOS(
            CASE
                WHEN (
                    SIN(RADIANS(prev_cp_lat)) * SIN(RADIANS(latitude)) +
                    COS(RADIANS(prev_cp_lat)) * COS(RADIANS(latitude)) * COS(RADIANS(longitude - prev_cp_lon))
                ) > 1.0 THEN 1.0
                WHEN (
                    SIN(RADIANS(prev_cp_lat)) * SIN(RADIANS(latitude)) +
                    COS(RADIANS(prev_cp_lat)) * COS(RADIANS(latitude)) * COS(RADIANS(longitude - prev_cp_lon))
                ) < -1.0 THEN -1.0
                ELSE (
                    SIN(RADIANS(prev_cp_lat)) * SIN(RADIANS(latitude)) +
                    COS(RADIANS(prev_cp_lat)) * COS(RADIANS(latitude)) * COS(RADIANS(longitude - prev_cp_lon))
                )
            END
        ) AS distance_km
    FROM CardPresentPairs
    WHERE prev_cp_ts IS NOT NULL
)
SELECT
    a.transaction_id,
    a.card_token,
    a.tx_timestamp,
    a.amount,
    a.channel,
    ROUND(a.days_since_last_tx, 1) AS days_since_last_tx,
    ROUND(g.distance_km, 1) AS cp_distance_km,
    ROUND(g.cp_hours_diff, 3) AS cp_hours_diff,
    CASE
        WHEN g.distance_km >= 100.0 AND (g.cp_hours_diff <= 0.001 OR (g.distance_km / NULLIF(g.cp_hours_diff, 0)) > 900.0)
            THEN 'RULE_IMPOSSIBLE_TRAVEL'
        WHEN a.days_since_last_tx >= 90.0 AND a.amount >= 500.00 AND a.auth_status = 'APPROVED'
            THEN 'RULE_DORMANT_REACTIVATION'
    END AS alert_code
FROM AllCardLag AS a
LEFT JOIN GeoVelocity AS g
  ON a.transaction_id = g.transaction_id
WHERE (g.distance_km >= 100.0 AND (g.cp_hours_diff <= 0.001 OR (g.distance_km / NULLIF(g.cp_hours_diff, 0)) > 900.0))
   OR (a.days_since_last_tx >= 90.0 AND a.amount >= 500.00 AND a.auth_status = 'APPROVED')
ORDER BY a.tx_timestamp DESC;
GO