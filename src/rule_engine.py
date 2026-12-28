"""
Explainable Deterministic Rule Engine.

Evaluates YAML-configured fraud typology rules against engineered transaction
features and attaches human-readable reason codes suitable for Level 1/Level 2
fraud analyst review and SAR/STR regulatory documentation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def evaluate_rules(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    Evaluate all enabled fraud typology rules and attach explainable reason codes.

    Adds columns:
      - triggered_rules: list[str]
      - reason_codes: list[str]
      - reason_codes_str: str
      - rule_weight_sum: float
      - rule_hit_count: int
    """
    rules_cfg = config.get("rules", {})
    high_risk_mccs = set(str(m).zfill(4) for m in config.get("high_risk_mccs", []))

    out = df.reset_index(drop=True).copy()
    n_rows = len(out)

    triggered_lists: list[list[str]] = [[] for _ in range(n_rows)]
    reason_lists: list[list[str]] = [[] for _ in range(n_rows)]
    weight_sums = [0.0] * n_rows

    # 1. Card Testing / BIN Enumeration
    r1_cfg = rules_cfg.get("RULE_CARD_TESTING", {})
    if r1_cfg.get("enabled", True):
        p = r1_cfg.get("params", {})
        w = float(r1_cfg.get("weight", 62.0))
        min_prior = int(p.get("min_prior_micro_or_decline_for_breakout", 3))
        breakout_amt = float(p.get("breakout_purchase_min_amount", 50.0))
        min_burst = int(p.get("min_burst_micro_or_decline_count", 4))

        mask_breakout = (out["prior_micro_or_decline_15m"] >= min_prior) & (out["amount"] >= breakout_amt)
        mask_burst = out["micro_or_decline_count_15m"] >= min_burst
        mask_r1 = mask_breakout | mask_burst

        for idx in out.index[mask_r1]:
            row = out.loc[idx]
            triggered_lists[idx].append("RULE_CARD_TESTING")
            reason_lists[idx].append(
                f"CARD_TESTING: {int(row['micro_or_decline_count_15m'])} micro/declined attempts in 15m "
                f"(prior={int(row['prior_micro_or_decline_15m'])}, current_amt=${row['amount']:.2f})"
            )
            weight_sums[idx] += w

    # 2. Impossible Travel / Card-Present Geo-Velocity
    r2_cfg = rules_cfg.get("RULE_IMPOSSIBLE_TRAVEL", {})
    if r2_cfg.get("enabled", True):
        p = r2_cfg.get("params", {})
        w = float(r2_cfg.get("weight", 68.0))
        min_dist = float(p.get("min_distance_km", 100.0))
        max_speed = float(p.get("max_travel_speed_kmh", 900.0))
        cp_only = bool(p.get("card_present_only", True))

        cp_gate = out["card_present"] if cp_only else pd.Series(True, index=out.index)
        mask_r2 = cp_gate & (out["cp_distance_km"] >= min_dist) & (out["cp_implied_speed_kmh"] > max_speed)

        for idx in out.index[mask_r2]:
            row = out.loc[idx]
            triggered_lists[idx].append("RULE_IMPOSSIBLE_TRAVEL")
            hrs = row["cp_time_diff_hours"] if pd.notna(row["cp_time_diff_hours"]) else 0.0
            origin = row["prev_cp_city"] or "PRIOR_TERMINAL"
            reason_lists[idx].append(
                f"IMPOSSIBLE_TRAVEL: {row['cp_distance_km']:.1f} km from {origin} to {row['city']} "
                f"in {hrs:.2f} hrs ({row['cp_implied_speed_kmh']:.0f} km/h > {max_speed:.0f} km/h limit)"
            )
            weight_sums[idx] += w

    # 3. High-Risk MCC + Card-Not-Present (CNP) Anomaly
    r3_cfg = rules_cfg.get("RULE_HIGH_RISK_CNP_ANOMALY", {})
    if r3_cfg.get("enabled", True):
        p = r3_cfg.get("params", {})
        w = float(r3_cfg.get("weight", 55.0))
        min_amt = float(p.get("min_cnp_amount", 250.0))
        min_z = float(p.get("min_amount_zscore", 2.5))
        min_xb_ratio = float(p.get("min_cross_border_baseline_ratio", 2.5))

        mask_r3 = (
            (out["channel"] == "CNP")
            & (out["mcc"].isin(high_risk_mccs))
            & (out["amount"] >= min_amt)
            & (
                (out["amount_zscore"] >= min_z)
                | ((out["is_cross_border"] == 1) & (out["amount_to_baseline_ratio"] >= min_xb_ratio))
            )
        )

        for idx in out.index[mask_r3]:
            row = out.loc[idx]
            triggered_lists[idx].append("RULE_HIGH_RISK_CNP_ANOMALY")
            reason_lists[idx].append(
                f"HIGH_RISK_CNP_ANOMALY: CNP ${row['amount']:.2f} at MCC {row['mcc']} "
                f"({row['merchant_country']}), z={row['amount_zscore']:.2f} vs baseline ${row['baseline_amount_mean']:.2f}"
            )
            weight_sums[idx] += w

    # 4. ATM / Cash-Out Structuring
    r4_cfg = rules_cfg.get("RULE_ATM_STRUCTURING", {})
    if r4_cfg.get("enabled", True):
        p = r4_cfg.get("params", {})
        w = float(r4_cfg.get("weight", 60.0))
        min_cnt = int(p.get("min_atm_count_24h", 3))
        min_tot = float(p.get("min_atm_total_24h", 1500.0))
        max_single = float(p.get("structuring_tx_max_amount", 980.0))
        min_band_cnt = int(p.get("min_structuring_band_count_24h", 2))

        mask_r4 = (
            (out["channel"] == "ATM")
            & (out["auth_status"] == "APPROVED")
            & (out["atm_count_24h"] >= min_cnt)
            & (out["atm_amount_24h"] >= min_tot)
            & (out["amount"] <= max_single)
            & (out["atm_structuring_band_count_24h"] >= min_band_cnt)
        )

        for idx in out.index[mask_r4]:
            row = out.loc[idx]
            triggered_lists[idx].append("RULE_ATM_STRUCTURING")
            reason_lists[idx].append(
                f"ATM_STRUCTURING: {int(row['atm_count_24h'])} ATM withdrawals totaling ${row['atm_amount_24h']:.2f} "
                f"in 24h (current=${row['amount']:.2f} below ${max_single:.0f} single-tx cap)"
            )
            weight_sums[idx] += w

    # 5. Dormant Card Reactivation Burst
    r5_cfg = rules_cfg.get("RULE_DORMANT_REACTIVATION", {})
    if r5_cfg.get("enabled", True):
        p = r5_cfg.get("params", {})
        w = float(r5_cfg.get("weight", 58.0))
        min_days = float(p.get("min_dormant_days", 90.0))
        min_react_amt = float(p.get("min_reactivation_amount", 500.0))

        mask_r5 = (
            out["days_since_last_tx"].notna()
            & (out["days_since_last_tx"] >= min_days)
            & (out["amount"] >= min_react_amt)
            & (out["auth_status"] == "APPROVED")
        )

        for idx in out.index[mask_r5]:
            row = out.loc[idx]
            triggered_lists[idx].append("RULE_DORMANT_REACTIVATION")
            reason_lists[idx].append(
                f"DORMANT_REACTIVATION: Card inactive {row['days_since_last_tx']:.1f} days "
                f"(>= {min_days:.0f}d) then ${row['amount']:.2f} {row['channel']} purchase"
            )
            weight_sums[idx] += w

    out["triggered_rules"] = triggered_lists
    out["reason_codes"] = reason_lists
    out["reason_codes_str"] = [" | ".join(r) if r else "NONE" for r in reason_lists]
    out["rule_weight_sum"] = [round(w, 2) for w in weight_sums]
    out["rule_hit_count"] = [len(r) for r in triggered_lists]
    return out