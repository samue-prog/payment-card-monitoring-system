"""
Leak-Free Behavioral & Velocity Feature Engineering Module.

Computes strictly causal (historical-up-to-current) features compatible with pandas >= 2.0:
  - Rolling 15-minute micro-authorization & decline velocity
  - Rolling 24-hour ATM withdrawal counts and structuring sums
  - Expanding prior cardholder spend baseline (mean, std, z-score) with segment shrinkage
  - Card-present-only Haversine geo-velocity (eliminating false positives from CNP/POS mixes)
  - Dormancy duration (days since last transaction) and repeat-merchant trust counters
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle Haversine distance in kilometers."""
    earth_radius_km = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return earth_radius_km * c


def engineer_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    Generate leak-free transaction monitoring features.

    Note: Ground-truth evaluation labels (`is_fraud`, `fraud_typology`) are never
    referenced during feature computation.
    """
    feat_cfg = config.get("feature_params", {})
    atm_cfg = config.get("rules", {}).get("RULE_ATM_STRUCTURING", {}).get("params", {})

    micro_max = float(feat_cfg.get("micro_auth_max_amount", 5.0))
    min_prior_tx = int(feat_cfg.get("baseline_min_prior_tx", 3))
    std_floor = float(feat_cfg.get("baseline_std_floor", 25.0))
    std_ratio_floor = float(feat_cfg.get("baseline_std_mean_ratio_floor", 0.25))
    segment_priors = feat_cfg.get(
        "segment_priors",
        {"STANDARD": {"mean": 60.0, "std": 35.0}, "VIP_HIGH_SPEND": {"mean": 650.0, "std": 250.0}},
    )
    struct_min = float(atm_cfg.get("structuring_tx_min_amount", 300.0))
    struct_max = float(atm_cfg.get("structuring_tx_max_amount", 980.0))

    # Deterministic sort order preserves exact 1-to-1 alignment across groupby(..., sort=False).rolling(...)
    work = df.sort_values(["card_token", "timestamp", "transaction_id"]).reset_index(drop=True).copy()

    # 1. Numeric indicator columns for pandas >= 2.0 safe time-window rolling aggregations
    work["_is_tx"] = 1.0
    work["_is_decline"] = (work["auth_status"] == "DECLINED").astype(float)
    work["_is_micro"] = (work["amount"] <= micro_max).astype(float)
    work["_is_micro_or_decline"] = ((work["amount"] <= micro_max) | (work["auth_status"] == "DECLINED")).astype(float)

    is_atm_approved = (work["channel"] == "ATM") & (work["auth_status"] == "APPROVED")
    work["_is_atm_approved"] = is_atm_approved.astype(float)
    work["_atm_approved_amt"] = np.where(is_atm_approved, work["amount"], 0.0)
    work["_is_atm_struct_band"] = (
        is_atm_approved & (work["amount"] >= struct_min) & (work["amount"] <= struct_max)
    ).astype(float)

    # 2. Rolling 15-minute velocity (slice strictly to card_token, timestamp, and numeric columns)
    cols_15m = ["_is_tx", "_is_decline", "_is_micro", "_is_micro_or_decline"]
    rolled_15m = (
        work[["card_token", "timestamp"] + cols_15m]
        .groupby("card_token", sort=False)
        .rolling("15min", on="timestamp")[cols_15m]
        .sum()
    )
    work["tx_count_15m"] = rolled_15m["_is_tx"].to_numpy(dtype=int)
    work["decline_count_15m"] = rolled_15m["_is_decline"].to_numpy(dtype=int)
    work["micro_count_15m"] = rolled_15m["_is_micro"].to_numpy(dtype=int)
    work["micro_or_decline_count_15m"] = rolled_15m["_is_micro_or_decline"].to_numpy(dtype=int)
    work["prior_micro_or_decline_15m"] = (
        work["micro_or_decline_count_15m"] - work["_is_micro_or_decline"].astype(int)
    )

    # 3. Rolling 24-hour ATM cash-out structuring velocity
    cols_24h = ["_is_atm_approved", "_atm_approved_amt", "_is_atm_struct_band"]
    rolled_24h = (
        work[["card_token", "timestamp"] + cols_24h]
        .groupby("card_token", sort=False)
        .rolling("24h", on="timestamp")[cols_24h]
        .sum()
    )
    work["atm_count_24h"] = rolled_24h["_is_atm_approved"].to_numpy(dtype=int)
    work["atm_amount_24h"] = np.round(rolled_24h["_atm_approved_amt"].to_numpy(dtype=float), 2)
    work["atm_structuring_band_count_24h"] = rolled_24h["_is_atm_struct_band"].to_numpy(dtype=int)

    # 4. Leak-free cardholder spend baseline (prior approved non-micro transactions only)
    work["_baseline_amt"] = np.where(
        (work["auth_status"] == "APPROVED") & (work["amount"] > micro_max),
        work["amount"],
        np.nan,
    )
    grouped_amt = work.groupby("card_token", sort=False)["_baseline_amt"]
    work["prior_approved_tx_count"] = (
        grouped_amt.transform(lambda s: s.shift(1).expanding().count()).fillna(0).astype(int)
    )
    prior_mean = grouped_amt.transform(lambda s: s.shift(1).expanding().mean())
    prior_std = grouped_amt.transform(lambda s: s.shift(1).expanding().std())

    seg_default_mean = (
        work["customer_segment"].map({k: float(v["mean"]) for k, v in segment_priors.items()}).fillna(60.0)
    )
    seg_default_std = (
        work["customer_segment"].map({k: float(v["std"]) for k, v in segment_priors.items()}).fillna(35.0)
    )

    has_sufficient_history = work["prior_approved_tx_count"] >= min_prior_tx
    effective_mean = np.where(has_sufficient_history & prior_mean.notna(), prior_mean, seg_default_mean)
    raw_std = np.where(has_sufficient_history & prior_std.notna(), prior_std, seg_default_std)
    effective_std = np.maximum(raw_std, np.maximum(effective_mean * std_ratio_floor, std_floor))

    work["baseline_amount_mean"] = np.round(effective_mean, 2)
    work["baseline_amount_std"] = np.round(effective_std, 2)
    work["amount_zscore"] = np.round((work["amount"] - effective_mean) / effective_std, 3)
    work["amount_to_baseline_ratio"] = np.round(work["amount"] / np.maximum(effective_mean, 1.0), 3)

    # 5. Repeat-merchant trust signal (causal count of prior approved purchases at same merchant)
    work["_is_approved"] = (work["auth_status"] == "APPROVED").astype(int)
    work["prior_merchant_tx_count"] = (
        work.groupby(["card_token", "merchant_id"], sort=False)["_is_approved"]
        .transform(lambda s: s.shift(1).cumsum())
        .fillna(0)
        .astype(int)
    )

    # 6. Dormancy duration (days since previous transaction on same card)
    prev_ts = work.groupby("card_token", sort=False)["timestamp"].shift(1)
    work["days_since_last_tx"] = np.round((work["timestamp"] - prev_ts).dt.total_seconds() / 86400.0, 2)

    # 7. Card-present-only geo-velocity (prevents false positives when CNP mixes with POS)
    work["cp_distance_km"] = 0.0
    work["cp_time_diff_hours"] = np.nan
    work["cp_implied_speed_kmh"] = 0.0
    work["prev_cp_city"] = ""

    cp_mask = work["card_present"] & work["latitude"].notna() & work["longitude"].notna()
    if cp_mask.any():
        cp_df = work.loc[cp_mask, ["card_token", "timestamp", "latitude", "longitude", "city"]].copy()
        cp_grp = cp_df.groupby("card_token", sort=False)
        prev_lat = cp_grp["latitude"].shift(1)
        prev_lon = cp_grp["longitude"].shift(1)
        prev_cp_ts = cp_grp["timestamp"].shift(1)
        prev_cp_city = cp_grp["city"].shift(1).fillna("")

        valid_pair = prev_lat.notna() & prev_lon.notna() & prev_cp_ts.notna()
        if valid_pair.any():
            idx_valid = cp_df.index[valid_pair]
            dist_km = haversine_km(
                prev_lat.loc[idx_valid].to_numpy(dtype=float),
                prev_lon.loc[idx_valid].to_numpy(dtype=float),
                cp_df.loc[idx_valid, "latitude"].to_numpy(dtype=float),
                cp_df.loc[idx_valid, "longitude"].to_numpy(dtype=float),
            )
            hours_diff = (
                (cp_df.loc[idx_valid, "timestamp"] - prev_cp_ts.loc[idx_valid]).dt.total_seconds().to_numpy(dtype=float)
                / 3600.0
            )
            implied_speed = np.where(
                hours_diff <= 0.001,
                np.where(dist_km >= 50.0, 99999.0, 0.0),
                dist_km / np.maximum(hours_diff, 0.001),
            )
            work.loc[idx_valid, "cp_distance_km"] = np.round(dist_km, 2)
            work.loc[idx_valid, "cp_time_diff_hours"] = np.round(hours_diff, 4)
            work.loc[idx_valid, "cp_implied_speed_kmh"] = np.round(implied_speed, 2)
            work.loc[idx_valid, "prev_cp_city"] = prev_cp_city.loc[idx_valid]

    # 8. Cross-border flag
    work["is_cross_border"] = (work["merchant_country"] != work["home_country"]).astype(int)

    helper_cols = [c for c in work.columns if c.startswith("_")]
    work = work.drop(columns=helper_cols)
    return work