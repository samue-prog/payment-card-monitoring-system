# Payment Card Transaction Monitoring & Behavioral Risk Scoring System

A production-grade, explainable payment card fraud surveillance pipeline combining **YAML-configured typology rules**, **leak-free behavioral anomaly scoring**, **trust-based false-positive mitigation**, and **SQL Server (T-SQL)** analytical queries.

Designed for Financial Crime Engineering, Fraud Operations (L1/L2 triage), and SAR/STR regulatory auditability using **100% synthetic, PCI-DSS compliant data**.

---

## Architecture Overview
---

## Covered Payment Card Fraud Typologies

| Typology | Rule ID | Detection Logic & False-Positive Controls |
| :--- | :--- | :--- |
| **Card Testing / BIN Enumeration** | `RULE_CARD_TESTING` | Detects >= 3 micro-auths (`<= $5`) or declines in 15 mins followed by a breakout purchase (`>= $50`), or >= 4 micro/declined probes in 15 mins. Single isolated declines do not fire. |
| **Impossible Travel / Geo-Velocity** | `RULE_IMPOSSIBLE_TRAVEL` | Flags consecutive **card-present** (`POS`/`ATM`) transactions >= 100 km apart exceeding 900 km/h implied travel speed. Explicitly excludes CNP transactions to prevent false positives during online overseas shopping. |
| **High-Risk MCC + CNP Anomaly** | `RULE_HIGH_RISK_CNP_ANOMALY` | Flags `CNP` spend at high-risk MCCs (`4829`, `5732`, `5944`, `5967`, `6051`, `7995`) exceeding `z >= 2.5` or `>= 2.5x` cross-border baseline. VIP high-spenders are benchmarked against their personal historical baseline. |
| **ATM / Cash-Out Structuring** | `RULE_ATM_STRUCTURING` | Detects >= 3 approved ATM withdrawals within 24 hours totaling `>= $1,500` where individual withdrawals sit below the `$980` single-transaction reporting/alert cap. |
| **Dormant Card Reactivation Burst** | `RULE_DORMANT_REACTIVATION` | Flags high-value approved purchases (`>= $500`) on cards inactive for `>= 90` days while suppressing low-value recurring/subscription reactivations. |

---

## False-Positive Reduction & Operational Explainability

Legacy threshold systems flood L1 fraud queues by treating VIP cardholders and regular customers identically or penalizing legitimate cross-channel behavior. This system reduces operational noise through three mechanisms:

1. **Card-Present Geo-Gating**: Geo-velocity is computed strictly across physical terminal (`POS`/`ATM`) pairs, eliminating false alerts when a cardholder shops locally and places an online order internationally minutes later.
2. **Causal Personal Baselines with Segment Shrinkage**: Spend z-scores are computed exclusively from prior approved non-micro transactions (`shift(1).expanding()`), preventing current anomalies from polluting baselines while protecting VIP cardholders whose normal spend exceeds retail averages.
3. **Conservative Trust Mitigation**: Established repeat-merchant history (`>= 2` prior approved purchases) and consistent VIP baseline behavior apply calibrated score discounts when no hard physical/velocity fraud rules fire.

Every alert outputs:
- `risk_score` (`0.00 - 100.00`) & `risk_tier` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
- `reason_codes_str` (exact quantitative triggers, e.g., distance, speed, z-score, rolling sum)
- `audit_trail` (chronological log formatted for L1/L2 case management and SAR/STR narratives)

---

## Repository Structure

```text
payment-card-monitoring-system/
├── data/
│   └── generate_synthetic_cards.py       # Synthetic transaction generator (~5,000 rows, ~2% fraud)
├── rules/
│   └── card_fraud_rules.yaml             # Configurable thresholds, MCC watchlists & weights
├── sql/
│   └── card_velocity_and_exceptions.sql  # SQL Server (T-SQL) CTE & window-function surveillance
├── src/
│   ├── __init__.py
│   ├── data_loader.py                    # Schema validation, UTC normalization & DQ audit
│   ├── feature_engineering.py            # Leak-free rolling velocity, z-scores & geo-velocity
│   ├── rule_engine.py                    # YAML rule evaluation & explainable reason codes
│   ├── risk_scorer.py                    # Calibrated [0-100] risk scoring & alert tiering
│   └── main.py                           # End-to-end CLI pipeline & metrics reporting
├── tests/
│   ├── test_rule_engine.py               # Unit tests for all 5 typologies, nulls & negatives
│   └── test_risk_scorer.py               # Unit tests for score bounds, tiers & determinism
├── requirements.txt
└── README.md
---

## Sample Pipeline Output (5,013 Synthetic Transactions)

Running `python -m src.main` on the generated dataset (`seed=42`, `1.99%` injected fraud across 5 typologies) produces:

```text
========================================================================
PAYMENT CARD TRANSACTION MONITORING - PIPELINE EXECUTION SUMMARY
========================================================================
Data Window         : 2025-01-01T17:34:00+00:00 -> 2025-04-28T04:00:00+00:00
Unique Cards        : 220
Transactions Scored : 5,013
Alerts Generated    : 77
Alert Rate          : 1.54%

Risk Tier Distribution (All Transactions):
  CRITICAL  :     25
  HIGH      :     48
  MEDIUM    :      4
  LOW       :  4,936

Synthetic Fraud Detection Performance:
  Fraud Capture (Recall) : 73.00% (73/100 fraud tx)
  Fraud Value Captured   : 86.15% ($61,010.28 / $70,820.75)
  Alert Precision        : 94.81% (TP=73, FP=4)
  False Positive Rate    : 0.081%

Capture Rate by Fraud Typology:
  ATM_STRUCTURING         :   6/18  (33.3%)  # 6/6 structuring episodes caught on 3rd withdrawal
  CARD_TESTING            :  10/25  (40.0%)  # 5/5 enumeration episodes + all breakout purchases caught
  DORMANT_REACTIVATION    :  17/17  (100.0%)
  HIGH_RISK_CNP           :  22/22  (100.0%)
  IMPOSSIBLE_TRAVEL       :  18/18  (100.0%)
========================================================================