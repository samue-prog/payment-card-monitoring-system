"""
Pytest Suite for Behavioral Risk Scoring & Alert Calibration.

Validates:
  - Strict [0.0, 100.0] score bounds under extreme positive and negative inputs
  - Accurate risk tier mapping (LOW, MEDIUM, HIGH, CRITICAL)
  - Deterministic reproducibility across repeated runs
  - Trust mitigation (repeat merchant & VIP baseline) reducing false-positive scores
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.data_loader import load_rules_config
from src.risk_scorer import map_score_to_tier, score_transactions

RULES_PATH = ROOT_DIR / "rules" / "card_fraud_rules.yaml"


def _base_scored_row(**overrides: object) -> dict:
    row = {
        "transaction_id": "TX_001",
        "card_token": "TOK_001",
        "timestamp": pd.Timestamp("2025-02-01T12:00:00Z"),
        "customer_segment": "STANDARD",
        "channel": "POS",
        "amount": 50.0,
        "auth_status": "APPROVED",
        "amount_zscore": 0.0,
        "tx_count_15m": 1,
        "is_cross_border": 0,
        "prior_merchant_tx_count": 0,
        "triggered_rules": [],
        "reason_codes": [],
        "reason_codes_str": "NONE",
        "rule_weight_sum": 0.0,
        "rule_hit_count": 0,
    }
    row.update(overrides)
    return row


def test_score_bounds_clamped_zero_to_hundred() -> None:
    config = load_rules_config(RULES_PATH)
    df = pd.DataFrame(
        [
            _base_scored_row(
                transaction_id="EXTREME_HIGH",
                amount_zscore=500.0,
                tx_count_15m=25,
                channel="CNP",
                is_cross_border=1,
                triggered_rules=["RULE_IMPOSSIBLE_TRAVEL", "RULE_CARD_TESTING", "RULE_HIGH_RISK_CNP_ANOMALY"],
                rule_weight_sum=185.0,
                rule_hit_count=3,
                reason_codes_str="MULTIPLE",
            ),
            _base_scored_row(
                transaction_id="EXTREME_LOW",
                customer_segment="VIP_HIGH_SPEND",
                amount_zscore=-5.0,
                prior_merchant_tx_count=20,
                rule_weight_sum=0.0,
                rule_hit_count=0,
            ),
        ]
    )
    scored = score_transactions(df, config)
    assert (scored["risk_score"] >= 0.0).all()
    assert (scored["risk_score"] <= 100.0).all()
    assert scored.loc[scored["transaction_id"] == "EXTREME_HIGH", "risk_score"].iloc[0] == 100.0
    assert scored.loc[scored["transaction_id"] == "EXTREME_LOW", "risk_score"].iloc[0] == 0.0


def test_risk_tier_mapping_boundaries() -> None:
    config = load_rules_config(RULES_PATH)
    tiers = config["scoring"]["tier_thresholds"]
    assert map_score_to_tier(0.0, tiers) == "LOW"
    assert map_score_to_tier(29.99, tiers) == "LOW"
    assert map_score_to_tier(30.0, tiers) == "MEDIUM"
    assert map_score_to_tier(59.99, tiers) == "MEDIUM"
    assert map_score_to_tier(60.0, tiers) == "HIGH"
    assert map_score_to_tier(79.99, tiers) == "HIGH"
    assert map_score_to_tier(80.0, tiers) == "CRITICAL"
    assert map_score_to_tier(100.0, tiers) == "CRITICAL"


def test_deterministic_outputs() -> None:
    config = load_rules_config(RULES_PATH)
    df = pd.DataFrame(
        [
            _base_scored_row(
                transaction_id="DET_1",
                amount=900.0,
                channel="CNP",
                is_cross_border=1,
                amount_zscore=4.2,
                triggered_rules=["RULE_HIGH_RISK_CNP_ANOMALY"],
                rule_weight_sum=55.0,
                rule_hit_count=1,
                reason_codes_str="HIGH_RISK_CNP_ANOMALY",
            ),
            _base_scored_row(transaction_id="DET_2", amount=25.0, amount_zscore=0.2),
        ]
    )
    run_one = score_transactions(df, config)
    run_two = score_transactions(df, config)
    pd.testing.assert_frame_equal(run_one, run_two)


def test_trust_mitigation_reduces_false_positive_risk() -> None:
    config = load_rules_config(RULES_PATH)
    df = pd.DataFrame(
        [
            _base_scored_row(transaction_id="NEW_MERCH", amount_zscore=3.0, prior_merchant_tx_count=0),
            _base_scored_row(transaction_id="REPEAT_MERCH", amount_zscore=3.0, prior_merchant_tx_count=5),
        ]
    )
    scored = score_transactions(df, config)
    s_new = scored.loc[scored["transaction_id"] == "NEW_MERCH", "risk_score"].iloc[0]
    s_rep = scored.loc[scored["transaction_id"] == "REPEAT_MERCH", "risk_score"].iloc[0]
    assert s_rep < s_new
    assert not scored.loc[scored["transaction_id"] == "REPEAT_MERCH", "alert_flag"].iloc[0]