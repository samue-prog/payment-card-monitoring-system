"""
Pytest Suite for Deterministic Fraud Typology Rule Engine & Feature Engineering.

Validates:
  - Positive triggers for all 5 fraud typologies with explainable reason_codes
  - Zero false positives on normal behavior and legitimate edge cases (VIP spend, CNP+POS mix, small dormant)
  - Graceful handling of null coordinates, single-transaction histories, and schema normalization
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.data_loader import load_rules_config, validate_and_normalize_transactions
from src.feature_engineering import engineer_features
from src.rule_engine import evaluate_rules

RULES_PATH = ROOT_DIR / "rules" / "card_fraud_rules.yaml"


def _make_tx(
    tx_id: str,
    ts: str,
    amount: float,
    channel: str = "POS",
    card_present: bool = True,
    auth_status: str = "APPROVED",
    mcc: str = "5411",
    merchant_id: str = "MERCH_001",
    merchant_country: str = "US",
    home_country: str = "US",
    customer_segment: str = "STANDARD",
    lat: float | None = 40.7128,
    lon: float | None = -74.0060,
    city: str = "New York",
    card_token: str = "TOK_TEST_01",
) -> dict:
    return {
        "transaction_id": tx_id,
        "card_token": card_token,
        "account_id": "ACCT_001",
        "customer_segment": customer_segment,
        "home_country": home_country,
        "timestamp": ts,
        "amount": amount,
        "currency": "USD",
        "mcc": mcc,
        "merchant_id": merchant_id,
        "merchant_country": merchant_country,
        "channel": channel,
        "card_present": card_present,
        "auth_status": auth_status,
        "latitude": lat,
        "longitude": lon,
        "city": city,
    }


def _run_engine(rows: list[dict]) -> pd.DataFrame:
    config = load_rules_config(RULES_PATH)
    clean_df, _ = validate_and_normalize_transactions(pd.DataFrame(rows))
    feat_df = engineer_features(clean_df, config)
    return evaluate_rules(feat_df, config)


def test_card_testing_breakout_triggers() -> None:
    rows = [
        _make_tx("T1", "2025-02-01T10:00:00Z", 1.00, "CNP", False, "DECLINED", lat=None, lon=None, city="ONLINE"),
        _make_tx("T2", "2025-02-01T10:02:00Z", 1.50, "CNP", False, "APPROVED", lat=None, lon=None, city="ONLINE"),
        _make_tx("T3", "2025-02-01T10:04:00Z", 2.00, "CNP", False, "DECLINED", lat=None, lon=None, city="ONLINE"),
        _make_tx("T4", "2025-02-01T10:06:00Z", 350.00, "CNP", False, "APPROVED", mcc="5732", lat=None, lon=None, city="ONLINE"),
    ]
    res = _run_engine(rows)
    breakout_row = res.loc[res["transaction_id"] == "T4"].iloc[0]
    assert "RULE_CARD_TESTING" in breakout_row["triggered_rules"]
    assert any("CARD_TESTING" in r for r in breakout_row["reason_codes"])


def test_impossible_travel_triggers_card_present_only() -> None:
    rows = [
        _make_tx("T1", "2025-02-01T12:00:00Z", 24.00, "POS", True, lat=40.7128, lon=-74.0060, city="New York"),
        _make_tx("T2", "2025-02-01T12:25:00Z", 450.00, "POS", True, lat=51.5074, lon=-0.1278, city="London", merchant_country="GB"),
    ]
    res = _run_engine(rows)
    second = res.loc[res["transaction_id"] == "T2"].iloc[0]
    assert "RULE_IMPOSSIBLE_TRAVEL" in second["triggered_rules"]
    assert any("IMPOSSIBLE_TRAVEL" in r for r in second["reason_codes"])


def test_cnp_after_local_pos_does_not_trigger_impossible_travel() -> None:
    rows = [
        _make_tx("T1", "2025-02-01T12:00:00Z", 12.00, "POS", True, lat=40.7128, lon=-74.0060, city="New York"),
        _make_tx("T2", "2025-02-01T12:10:00Z", 45.00, "CNP", False, mcc="5999", merchant_country="GB", lat=51.5074, lon=-0.1278, city="London"),
    ]
    res = _run_engine(rows)
    assert res["rule_hit_count"].sum() == 0


def test_high_risk_cnp_anomaly_triggers_and_respects_vip_baseline() -> None:
    std_rows = [
        _make_tx("S1", "2025-01-01T10:00:00Z", 45.00),
        _make_tx("S2", "2025-01-05T10:00:00Z", 55.00),
        _make_tx("S3", "2025-01-10T10:00:00Z", 50.00),
        _make_tx("S4", "2025-01-15T10:00:00Z", 850.00, "CNP", False, mcc="6051", merchant_country="CY", lat=None, lon=None, city="ONLINE"),
    ]
    res_std = _run_engine(std_rows)
    assert "RULE_HIGH_RISK_CNP_ANOMALY" in res_std.loc[res_std["transaction_id"] == "S4", "triggered_rules"].iloc[0]

    vip_rows = [
        _make_tx("V1", "2025-01-01T10:00:00Z", 950.00, customer_segment="VIP_HIGH_SPEND", card_token="TOK_VIP"),
        _make_tx("V2", "2025-01-05T10:00:00Z", 1100.00, customer_segment="VIP_HIGH_SPEND", card_token="TOK_VIP"),
        _make_tx("V3", "2025-01-10T10:00:00Z", 1020.00, customer_segment="VIP_HIGH_SPEND", card_token="TOK_VIP"),
        _make_tx("V4", "2025-01-15T10:00:00Z", 1100.00, "CNP", False, mcc="5732", customer_segment="VIP_HIGH_SPEND", card_token="TOK_VIP", lat=None, lon=None, city="ONLINE"),
    ]
    res_vip = _run_engine(vip_rows)
    assert res_vip["rule_hit_count"].sum() == 0


def test_atm_structuring_triggers_only_on_structured_accumulation() -> None:
    rows = [
        _make_tx("A1", "2025-02-01T09:00:00Z", 700.00, "ATM", True, mcc="6011"),
        _make_tx("A2", "2025-02-01T13:00:00Z", 750.00, "ATM", True, mcc="6011"),
        _make_tx("A3", "2025-02-01T17:00:00Z", 800.00, "ATM", True, mcc="6011"),
    ]
    res = _run_engine(rows)
    third = res.loc[res["transaction_id"] == "A3"].iloc[0]
    assert "RULE_ATM_STRUCTURING" in third["triggered_rules"]
    assert res.loc[res["transaction_id"] == "A1", "rule_hit_count"].iloc[0] == 0


def test_dormant_card_reactivation_burst_and_small_purchase_exclusion() -> None:
    rows = [
        _make_tx("D1", "2025-01-01T10:00:00Z", 35.00, card_token="TOK_DORM_1"),
        _make_tx("D2", "2025-04-10T10:00:00Z", 950.00, "CNP", False, card_token="TOK_DORM_1", lat=None, lon=None, city="ONLINE"),
        _make_tx("D3", "2025-01-01T10:00:00Z", 35.00, card_token="TOK_DORM_2"),
        _make_tx("D4", "2025-04-10T10:00:00Z", 18.99, "CNP", False, card_token="TOK_DORM_2", lat=None, lon=None, city="ONLINE"),
    ]
    res = _run_engine(rows)
    assert "RULE_DORMANT_REACTIVATION" in res.loc[res["transaction_id"] == "D2", "triggered_rules"].iloc[0]
    assert res.loc[res["transaction_id"] == "D4", "rule_hit_count"].iloc[0] == 0


def test_normal_behavior_and_null_geo_edge_cases() -> None:
    rows = [
        _make_tx("N1", "2025-02-01T10:00:00Z", 42.00, lat=None, lon=None),
        _make_tx("N2", "2025-02-03T14:00:00Z", 58.00, lat=None, lon=None),
        _make_tx("N3", "2025-02-05T18:00:00Z", 49.50, auth_status="DECLINED", lat=40.71, lon=-74.00),
        _make_tx("N4", "2025-02-05T18:05:00Z", 49.50, auth_status="APPROVED", lat=40.71, lon=-74.00),
    ]
    res = _run_engine(rows)
    assert res["rule_hit_count"].sum() == 0
    assert (res["reason_codes_str"] == "NONE").all()