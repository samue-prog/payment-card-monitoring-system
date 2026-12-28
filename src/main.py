"""
End-to-End Payment Card Transaction Monitoring CLI Pipeline.

Executes data validation, leak-free feature engineering, YAML rule evaluation,
behavioral risk scoring, alert export, and operational effectiveness reporting.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from src.data_loader import load_rules_config, load_transactions
from src.feature_engineering import engineer_features
from src.risk_scorer import score_transactions
from src.rule_engine import evaluate_rules


def run_pipeline(
    input_csv: Path,
    rules_yaml: Path,
    output_alerts_csv: Path,
    alert_threshold_override: float | None = None,
) -> pd.DataFrame:
    """Run full transaction monitoring pipeline and persist generated alerts."""
    config = load_rules_config(rules_yaml)
    if alert_threshold_override is not None:
        config.setdefault("scoring", {})["alert_threshold"] = float(alert_threshold_override)

    df_clean, dq_report = load_transactions(input_csv)
    df_feat = engineer_features(df_clean, config)
    df_rules = evaluate_rules(df_feat, config)
    df_scored = score_transactions(df_rules, config)

    alerts = df_scored[df_scored["alert_flag"]].sort_values(["risk_score", "timestamp"], ascending=[False, True])
    output_alerts_csv.parent.mkdir(parents=True, exist_ok=True)

    export_cols = [
        "transaction_id",
        "timestamp",
        "card_token",
        "account_id",
        "customer_segment",
        "channel",
        "amount",
        "mcc",
        "merchant_id",
        "merchant_country",
        "auth_status",
        "risk_score",
        "risk_tier",
        "rule_hit_count",
        "reason_codes_str",
        "audit_trail",
    ]
    if "is_fraud" in alerts.columns:
        export_cols.extend(["is_fraud", "fraud_typology"])
    alerts[export_cols].to_csv(output_alerts_csv, index=False)

    total_tx = len(df_scored)
    total_alerts = len(alerts)
    alert_rate = (total_alerts / total_tx) * 100.0 if total_tx else 0.0

    print("=" * 72)
    print("PAYMENT CARD TRANSACTION MONITORING - PIPELINE EXECUTION SUMMARY")
    print("=" * 72)
    print(f"Data Window         : {dq_report.min_timestamp} -> {dq_report.max_timestamp}")
    print(f"Unique Cards        : {dq_report.unique_cards:,}")
    print(f"Transactions Scored : {total_tx:,}")
    print(f"Alerts Generated    : {total_alerts:,}")
    print(f"Alert Rate          : {alert_rate:.2f}%")
    print("\nRisk Tier Distribution (All Transactions):")
    tier_counts = df_scored["risk_tier"].value_counts().reindex(["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0)
    for tier, cnt in tier_counts.items():
        print(f"  {tier:<10}: {cnt:>6,}")

    if "is_fraud" in df_scored.columns:
        y_true = df_scored["is_fraud"].astype(int) == 1
        y_pred = df_scored["alert_flag"].astype(bool)
        tp = int((y_true & y_pred).sum())
        fp = int((~y_true & y_pred).sum())
        fn = int((y_true & ~y_pred).sum())
        tn = int((~y_true & ~y_pred).sum())

        recall = (tp / (tp + fn)) * 100.0 if (tp + fn) else 0.0
        precision = (tp / (tp + fp)) * 100.0 if (tp + fp) else 0.0
        fpr = (fp / (fp + tn)) * 100.0 if (fp + tn) else 0.0

        fraud_val_total = float(df_scored.loc[y_true, "amount"].sum())
        fraud_val_captured = float(df_scored.loc[y_true & y_pred, "amount"].sum())
        val_capture_pct = (fraud_val_captured / fraud_val_total) * 100.0 if fraud_val_total else 0.0

        print("\nSynthetic Fraud Detection Performance:")
        print(f"  Fraud Capture (Recall) : {recall:.2f}% ({tp}/{tp + fn} fraud tx)")
        print(f"  Fraud Value Captured   : {val_capture_pct:.2f}% (${fraud_val_captured:,.2f} / ${fraud_val_total:,.2f})")
        print(f"  Alert Precision        : {precision:.2f}% (TP={tp}, FP={fp})")
        print(f"  False Positive Rate    : {fpr:.3f}%")

        if "fraud_typology" in df_scored.columns:
            print("\nCapture Rate by Fraud Typology:")
            fraud_only = df_scored[y_true]
            for typ, grp in fraud_only.groupby("fraud_typology"):
                caught = int(grp["alert_flag"].sum())
                print(f"  {typ:<24}: {caught:>3}/{len(grp):<3} ({(caught / len(grp)) * 100:.1f}%)")

    rule_counter: Counter[str] = Counter()
    for r_list in alerts["triggered_rules"]:
        rule_counter.update(r_list)

    print("\nTop Triggered Reason Codes:")
    if rule_counter:
        for rule_id, cnt in rule_counter.most_common():
            print(f"  {rule_id:<28}: {cnt:>4}")
    else:
        print("  None")
    print(f"\nAlerts exported to  : {output_alerts_csv}")
    print("=" * 72)

    return df_scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Payment Card Transaction Monitoring Pipeline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/synthetic_card_transactions.csv"),
        help="Path to input synthetic transactions CSV.",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=Path("rules/card_fraud_rules.yaml"),
        help="Path to YAML fraud rules config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/fraud_alerts_output.csv"),
        help="Path to output alerts CSV.",
    )
    parser.add_argument(
        "--alert-threshold",
        type=float,
        default=None,
        help="Optional override for calibrated risk score alert threshold (0-100).",
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.rules, args.output, args.alert_threshold)


if __name__ == "__main__":
    main()