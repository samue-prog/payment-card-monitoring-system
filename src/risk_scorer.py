"""
Behavioral Risk Scoring, False-Positive Mitigation, and Alert Tiering Module.

Combines deterministic typology rule hits with continuous behavioral anomaly signals
and trust-based false-positive mitigation (repeat-merchant history and VIP baseline
consistency) into a calibrated, deterministic [0.0, 100.0] risk score and audit trail.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def map_score_to_tier(score: float, tier_thresholds: dict[str, float]) -> str:
    """Map a calibrated [0, 100] risk score to an operational alert tier."""
    if score >= float(tier_thresholds.get("CRITICAL", 80.0)):
        return "CRITICAL"
    if score >= float(tier_thresholds.get("HIGH", 60.0)):
        return "HIGH"
    if score >= float(tier_thresholds.get("MEDIUM", 30.0)):
        return "MEDIUM"
    return "LOW"


def score_transactions(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    Compute calibrated [0, 100] risk scores, risk tiers, alert flags, and audit trails.

    Expects output DataFrame from `rule_engine.evaluate_rules`.
    """
    scoring_cfg = config.get("scoring", {})
    beh_cfg = scoring_cfg.get("behavioral_weights", {})
    trust_cfg = scoring_cfg.get("trust_mitigation", {})
    tier_thresholds = scoring_cfg.get(
        "tier_thresholds", {"CRITICAL": 80.0, "HIGH": 60.0, "MEDIUM": 30.0, "LOW": 0.0}
    )

    synergy_bonus = float(scoring_cfg.get("multi_rule_synergy_bonus", 15.0))
    beh_max = float(scoring_cfg.get("behavioral_max_points", 25.0))
    alert_threshold = float(scoring_cfg.get("alert_threshold", 45.0))

    z_thresh = float(beh_cfg.get("zscore_threshold", 1.5))
    z_mult = float(beh_cfg.get("zscore_multiplier", 4.0))
    z_max = float(beh_cfg.get("zscore_max_points", 12.0))

    v_thresh = int(beh_cfg.get("velocity_15m_threshold", 2))
    v_mult = float(beh_cfg.get("velocity_15m_multiplier", 3.0))
    v_max = float(beh_cfg.get("velocity_15m_max_points", 8.0))
    xb_cnp_pts = float(beh_cfg.get("cross_border_cnp_points", 5.0))

    repeat_min = int(trust_cfg.get("repeat_merchant_min_prior_tx", 2))
    repeat_disc_clean = float(trust_cfg.get("repeat_merchant_discount_no_hard_rule", 8.0))
    repeat_disc_cnp = float(trust_cfg.get("repeat_merchant_discount_with_cnp_rule", 5.0))
    vip_disc = float(trust_cfg.get("vip_consistent_baseline_discount", 6.0))
    vip_max_z = float(trust_cfg.get("vip_max_zscore_for_discount", 1.5))

    out = df.reset_index(drop=True).copy()

    multi_bonus = np.where(out["rule_hit_count"] >= 2, synergy_bonus, 0.0)
    rule_component = out["rule_weight_sum"].to_numpy(dtype=float) + multi_bonus

    z_excess = np.maximum(out["amount_zscore"].to_numpy(dtype=float) - z_thresh, 0.0)
    z_pts = np.minimum(z_excess * z_mult, z_max)

    vel_excess = np.maximum(out["tx_count_15m"].to_numpy(dtype=float) - v_thresh, 0.0)
    vel_pts = np.minimum(vel_excess * v_mult, v_max)

    xb_cnp_mask = (
        (out["channel"] == "CNP")
        & (out["is_cross_border"] == 1)
        & (out["amount_zscore"] >= 2.0)
    ).to_numpy()
    xb_pts = np.where(xb_cnp_mask, xb_cnp_pts, 0.0)

    behavioral_component = np.minimum(z_pts + vel_pts + xb_pts, beh_max)

    has_hard_rule = out["triggered_rules"].apply(
        lambda rules: any(r in {"RULE_IMPOSSIBLE_TRAVEL", "RULE_CARD_TESTING", "RULE_ATM_STRUCTURING"} for r in rules)
    ).to_numpy()
    has_cnp_rule = out["triggered_rules"].apply(lambda rules: "RULE_HIGH_RISK_CNP_ANOMALY" in rules).to_numpy()

    is_repeat_merch = (out["prior_merchant_tx_count"] >= repeat_min).to_numpy()
    repeat_discount = np.where(
        is_repeat_merch & ~has_hard_rule,
        np.where(has_cnp_rule, repeat_disc_cnp, repeat_disc_clean),
        0.0,
    )

    is_consistent_vip = (
        (out["customer_segment"] == "VIP_HIGH_SPEND")
        & (out["amount_zscore"] <= vip_max_z)
        & (out["rule_hit_count"] == 0)
    ).to_numpy()
    vip_discount = np.where(is_consistent_vip, vip_disc, 0.0)

    trust_discount = repeat_discount + vip_discount

    raw_score = rule_component + behavioral_component - trust_discount
    calibrated_score = np.round(np.clip(raw_score, 0.0, 100.0), 2)

    out["behavioral_score"] = np.round(behavioral_component, 2)
    out["trust_mitigation"] = np.round(trust_discount, 2)
    out["risk_score"] = calibrated_score
    out["risk_tier"] = [map_score_to_tier(float(s), tier_thresholds) for s in calibrated_score]
    out["alert_flag"] = out["risk_score"] >= alert_threshold

    audit_entries: list[str] = []
    for _, row in out.iterrows():
        ts_str = (
            row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ")
            if hasattr(row["timestamp"], "strftime")
            else str(row["timestamp"])
        )
        if row["alert_flag"]:
            audit_entries.append(
                f"[{ts_str}] ALERT({row['risk_tier']}:{row['risk_score']:.1f}) | "
                f"Card={row['card_token']} | {row['channel']} ${row['amount']:.2f} ({row['auth_status']}) | "
                f"Reasons={row['reason_codes_str']}"
            )
        else:
            audit_entries.append(
                f"[{ts_str}] CLEAR({row['risk_tier']}:{row['risk_score']:.1f}) | "
                f"Card={row['card_token']} | {row['channel']} ${row['amount']:.2f}"
            )
    out["audit_trail"] = audit_entries
    return out