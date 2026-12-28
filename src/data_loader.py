"""
Data Ingestion, Schema Validation, and Normalization Module.

Enforces strict schema contracts, normalizes UTC timestamps and 4-digit MCC strings,
handles nullable geographic fields gracefully, and sorts transactions deterministically
for causal (leak-free) time-series feature engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REQUIRED_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "card_token",
    "account_id",
    "customer_segment",
    "home_country",
    "timestamp",
    "amount",
    "currency",
    "mcc",
    "merchant_id",
    "merchant_country",
    "channel",
    "card_present",
    "auth_status",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "city",
    "is_fraud",
    "fraud_typology",
)


@dataclass(frozen=True)
class DataQualityReport:
    """Audit summary produced during transaction ingestion."""

    total_rows: int
    unique_cards: int
    duplicate_transaction_ids: int
    null_geo_rows: int
    min_timestamp: str
    max_timestamp: str


def load_rules_config(rules_path: str | Path) -> dict[str, Any]:
    """Load and validate YAML fraud rule configuration."""
    path = Path(rules_path)
    if not path.exists():
        raise FileNotFoundError(f"Rules configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict) or "rules" not in config or "scoring" not in config:
        raise ValueError("Invalid rules YAML: missing required 'rules' or 'scoring' sections.")
    return config


def validate_and_normalize_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Validate required columns, normalize types, and sort deterministically.

    Raises:
        ValueError: If required columns are missing, DataFrame is empty, or negative amounts exist.
    """
    if df.empty:
        raise ValueError("Input transaction DataFrame is empty.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {missing}")

    clean = df.copy()

    clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True, errors="coerce")
    if clean["timestamp"].isna().any():
        bad_count = int(clean["timestamp"].isna().sum())
        raise ValueError(f"Found {bad_count} rows with unparseable timestamps.")

    clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce")
    if clean["amount"].isna().any():
        raise ValueError("Found non-numeric or missing values in 'amount' column.")
    if (clean["amount"] < 0).any():
        raise ValueError("Negative transaction amounts are not permitted in monitoring feed.")

    clean["transaction_id"] = clean["transaction_id"].astype(str).str.strip()
    clean["card_token"] = clean["card_token"].astype(str).str.strip()
    clean["account_id"] = clean["account_id"].astype(str).str.strip()
    clean["customer_segment"] = clean["customer_segment"].fillna("STANDARD").astype(str).str.strip().str.upper()
    clean["home_country"] = clean["home_country"].fillna("US").astype(str).str.strip().str.upper()
    clean["merchant_country"] = clean["merchant_country"].fillna("US").astype(str).str.strip().str.upper()
    clean["merchant_id"] = clean["merchant_id"].fillna("UNKNOWN_MERCH").astype(str).str.strip()
    clean["currency"] = clean["currency"].fillna("USD").astype(str).str.strip().str.upper()
    clean["channel"] = clean["channel"].fillna("POS").astype(str).str.strip().str.upper()
    clean["auth_status"] = clean["auth_status"].fillna("APPROVED").astype(str).str.strip().str.upper()
    clean["mcc"] = (
        clean["mcc"]
        .fillna("0000")
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(4)
    )

    if clean["card_present"].dtype != bool:
        clean["card_present"] = (
            clean["card_present"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes", "y"})
        )

    for col in ("latitude", "longitude"):
        if col not in clean.columns:
            clean[col] = float("nan")
        else:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    if "city" not in clean.columns:
        clean["city"] = "UNKNOWN"
    else:
        clean["city"] = clean["city"].fillna("UNKNOWN").astype(str)

    dup_count = int(clean["transaction_id"].duplicated().sum())
    if dup_count > 0:
        clean = clean.drop_duplicates(subset=["transaction_id"], keep="first")

    clean = clean.sort_values(["card_token", "timestamp", "transaction_id"]).reset_index(drop=True)

    report = DataQualityReport(
        total_rows=len(clean),
        unique_cards=int(clean["card_token"].nunique()),
        duplicate_transaction_ids=dup_count,
        null_geo_rows=int((clean["latitude"].isna() | clean["longitude"].isna()).sum()),
        min_timestamp=clean["timestamp"].min().isoformat(),
        max_timestamp=clean["timestamp"].max().isoformat(),
    )
    return clean, report


def load_transactions(csv_path: str | Path) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load CSV transactions and execute schema validation and normalization."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Transaction CSV file not found: {path}")
    raw_df = pd.read_csv(path, dtype={"mcc": str})
    return validate_and_normalize_transactions(raw_df)