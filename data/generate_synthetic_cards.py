"""
Synthetic Payment Card Transaction Generator.

Generates ~5,000 PCI-DSS compliant synthetic payment card transactions with realistic
cardholder spend personas, geographic footprints, legitimate edge cases (for false-positive
testing), and ~2% injected fraud across five canonical typologies:
  1. Card Testing / BIN Enumeration
  2. Impossible Travel / Geo-Velocity
  3. High-Risk MCC + Card-Not-Present (CNP) Anomaly
  4. ATM / Cash-Out Structuring
  5. Dormant Card Reactivation Burst
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

METRO_HUBS: dict[str, dict[str, Any]] = {
    "New York": {"country": "US", "currency": "USD", "lat": 40.7128, "lon": -74.0060},
    "Chicago": {"country": "US", "currency": "USD", "lat": 41.8781, "lon": -87.6298},
    "Austin": {"country": "US", "currency": "USD", "lat": 30.2672, "lon": -97.7431},
    "Seattle": {"country": "US", "currency": "USD", "lat": 47.6062, "lon": -122.3321},
    "Miami": {"country": "US", "currency": "USD", "lat": 25.7617, "lon": -80.1918},
    "London": {"country": "GB", "currency": "GBP", "lat": 51.5074, "lon": -0.1278},
    "Toronto": {"country": "CA", "currency": "CAD", "lat": 43.6532, "lon": -79.3832},
}

DISTANT_FRAUD_HUBS: list[dict[str, Any]] = [
    {"city": "Los Angeles", "country": "US", "currency": "USD", "lat": 34.0522, "lon": -118.2437},
    {"city": "Miami", "country": "US", "currency": "USD", "lat": 25.7617, "lon": -80.1918},
    {"city": "London", "country": "GB", "currency": "GBP", "lat": 51.5074, "lon": -0.1278},
    {"city": "Frankfurt", "country": "DE", "currency": "EUR", "lat": 50.1109, "lon": 8.6821},
]

NORMAL_MCCS = ["5411", "5812", "5814", "5541", "5912", "5999", "4121", "5311"]
HIGH_RISK_MCCS = ["5967", "7995", "6051", "4829", "5944", "5732"]
CROSS_BORDER_COUNTRIES = ["NG", "RU", "BR", "CY", "DE"]


def _jitter_coords(rng: np.random.Generator, lat: float, lon: float, scale: float = 0.03) -> tuple[float, float]:
    """Add small metro-area coordinate jitter (~1-3 km)."""
    return round(float(lat + rng.normal(0.0, scale)), 6), round(float(lon + rng.normal(0.0, scale)), 6)


def generate_dataset(total_normal_rows: int = 4900, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic card transactions with ~2% injected fraud and edge-case negatives."""
    rng = np.random.default_rng(seed)
    base_start = datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc)

    n_cards = 220
    hub_names = list(METRO_HUBS.keys())
    cards: list[dict[str, Any]] = []

    for i in range(1, n_cards + 1):
        hub_name = hub_names[i % len(hub_names)]
        hub = METRO_HUBS[hub_name]
        if i <= 30:
            segment = "VIP_HIGH_SPEND"
            mean_amt, std_amt = 650.0, 220.0
        elif i <= 190:
            segment = "STANDARD"
            mean_amt, std_amt = 58.0, 28.0
        else:
            segment = "OCCASIONAL"
            mean_amt, std_amt = 42.0, 20.0

        cards.append(
            {
                "card_token": f"TOK_{i:04d}",
                "account_id": f"ACCT_{(i // 2) + 1:04d}",
                "customer_segment": segment,
                "home_city": hub_name,
                "home_country": hub["country"],
                "currency": hub["currency"],
                "home_lat": hub["lat"],
                "home_lon": hub["lon"],
                "mean_amt": mean_amt,
                "std_amt": std_amt,
                "fav_merchants": [f"MERCH_{(i % 40) + 1:04d}", f"MERCH_{((i + 7) % 40) + 1:04d}"],
            }
        )

    rows: list[dict[str, Any]] = []
    tx_counter = 1

    def add_row(
        card: dict[str, Any],
        ts: datetime,
        amount: float,
        mcc: str,
        merchant_id: str,
        merchant_country: str,
        channel: str,
        card_present: bool,
        auth_status: str,
        lat: float | None,
        lon: float | None,
        city: str,
        is_fraud: int = 0,
        fraud_typology: str = "NONE",
    ) -> None:
        nonlocal tx_counter
        rows.append(
            {
                "transaction_id": f"TXN_{tx_counter:06d}",
                "card_token": card["card_token"],
                "account_id": card["account_id"],
                "customer_segment": card["customer_segment"],
                "home_country": card["home_country"],
                "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "amount": round(max(float(amount), 0.50), 2),
                "currency": card["currency"],
                "mcc": mcc,
                "merchant_id": merchant_id,
                "merchant_country": merchant_country,
                "channel": channel,
                "card_present": card_present,
                "auth_status": auth_status,
                "latitude": lat,
                "longitude": lon,
                "city": city,
                "is_fraud": is_fraud,
                "fraud_typology": fraud_typology,
            }
        )
        tx_counter += 1

    active_cards = [c for c in cards if c["customer_segment"] != "OCCASIONAL"]
    occasional_cards = [c for c in cards if c["customer_segment"] == "OCCASIONAL"]

    last_card_ts: dict[str, datetime] = {
        c["card_token"]: base_start + timedelta(hours=int(rng.integers(0, 48))) for c in cards
    }

    # Occasional cards get 2 early transactions in days 1..10 so they become dormant (>= 90 days)
    for card in occasional_cards:
        t0 = base_start + timedelta(days=int(rng.integers(1, 5)), hours=int(rng.integers(9, 18)))
        for k in range(2):
            ts = t0 + timedelta(days=k * 3, hours=int(rng.integers(1, 5)))
            lat, lon = _jitter_coords(rng, card["home_lat"], card["home_lon"])
            add_row(
                card,
                ts,
                float(rng.normal(card["mean_amt"], 12.0)),
                str(rng.choice(NORMAL_MCCS)),
                card["fav_merchants"][0],
                card["home_country"],
                "POS",
                True,
                "APPROVED",
                lat,
                lon,
                card["home_city"],
            )
            last_card_ts[card["card_token"]] = ts

    attempts = 0
    max_attempts = total_normal_rows * 10
    while len(rows) < total_normal_rows - 20 and attempts < max_attempts:
        attempts += 1
        card = active_cards[int(rng.integers(0, len(active_cards)))]
        step_hours = int(rng.integers(6, 36))
        ts = last_card_ts[card["card_token"]] + timedelta(hours=step_hours, minutes=int(rng.integers(0, 59)))
        if ts > base_start + timedelta(days=118):
            continue
        last_card_ts[card["card_token"]] = ts

        channel = str(rng.choice(["POS", "CNP", "ATM"], p=[0.62, 0.30, 0.08]))
        is_vip = card["customer_segment"] == "VIP_HIGH_SPEND"

        if channel == "ATM":
            amount = float(rng.choice([40.0, 60.0, 100.0, 160.0, 200.0]))
            mcc = "6011"
            card_present = True
            lat, lon = _jitter_coords(rng, card["home_lat"], card["home_lon"])
            city = card["home_city"]
            merchant_id = f"ATM_{card['home_city'][:3].upper()}_{int(rng.integers(1, 8)):02d}"
            merchant_country = card["home_country"]
        elif channel == "CNP":
            raw_amt = rng.normal(card["mean_amt"], card["std_amt"] * 0.65)
            amount = float(np.clip(raw_amt, 8.0, card["mean_amt"] * 2.1))
            mcc = str(rng.choice(NORMAL_MCCS + (["5732", "5944"] if is_vip else [])))
            card_present = False
            lat, lon = None, None
            city = "ONLINE"
            merchant_id = (
                card["fav_merchants"][int(rng.integers(0, 2))]
                if rng.random() < 0.6
                else f"MERCH_{int(rng.integers(41, 140)):04d}"
            )
            merchant_country = card["home_country"]
        else:
            raw_amt = rng.normal(card["mean_amt"], card["std_amt"] * 0.65)
            amount = float(np.clip(raw_amt, 6.0, card["mean_amt"] * 2.1))
            mcc = str(rng.choice(NORMAL_MCCS))
            card_present = True
            lat, lon = _jitter_coords(rng, card["home_lat"], card["home_lon"])
            city = card["home_city"]
            merchant_id = (
                card["fav_merchants"][int(rng.integers(0, 2))]
                if rng.random() < 0.55
                else f"MERCH_{int(rng.integers(41, 140)):04d}"
            )
            merchant_country = card["home_country"]

        auth_status = "DECLINED" if rng.random() < 0.015 else "APPROVED"
        add_row(
            card,
            ts,
            amount,
            mcc,
            merchant_id,
            merchant_country,
            channel,
            card_present,
            auth_status,
            lat,
            lon,
            city,
        )

    # Hard-negative legitimate edge cases (testing false-positive reduction)
    for vip_card in [c for c in cards if c["customer_segment"] == "VIP_HIGH_SPEND"][:4]:
        ts = last_card_ts[vip_card["card_token"]] + timedelta(hours=18)
        last_card_ts[vip_card["card_token"]] = ts
        add_row(
            vip_card,
            ts,
            1150.00,
            "5732",
            vip_card["fav_merchants"][0],
            vip_card["home_country"],
            "CNP",
            False,
            "APPROVED",
            None,
            None,
            "ONLINE",
        )

    for std_card in active_cards[40:44]:
        ts1 = last_card_ts[std_card["card_token"]] + timedelta(hours=12)
        lat, lon = _jitter_coords(rng, std_card["home_lat"], std_card["home_lon"])
        add_row(
            std_card,
            ts1,
            14.50,
            "5814",
            std_card["fav_merchants"][0],
            std_card["home_country"],
            "POS",
            True,
            "APPROVED",
            lat,
            lon,
            std_card["home_city"],
        )
        ts2 = ts1 + timedelta(minutes=15)
        add_row(std_card, ts2, 42.00, "5999", "MERCH_0145", "GB", "CNP", False, "APPROVED", None, None, "ONLINE")
        last_card_ts[std_card["card_token"]] = ts2

    for occ_card in occasional_cards[:3]:
        ts = last_card_ts[occ_card["card_token"]] + timedelta(days=96)
        last_card_ts[occ_card["card_token"]] = ts
        add_row(
            occ_card,
            ts,
            14.99,
            "5968",
            "MERCH_0120",
            occ_card["home_country"],
            "CNP",
            False,
            "APPROVED",
            None,
            None,
            "ONLINE",
        )

    # Injected fraud typologies (~2% of dataset)
    # 1. Card Testing / BIN Enumeration (25 fraud tx)
    for idx in range(5):
        victim = active_cards[10 + idx]
        t_base = last_card_ts[victim["card_token"]] + timedelta(days=2, hours=3)
        for attempt in range(4):
            ts_a = t_base + timedelta(minutes=attempt * 2)
            amt_a = round(float(rng.uniform(0.99, 2.50)), 2)
            status_a = "DECLINED" if attempt % 2 == 0 else "APPROVED"
            add_row(
                victim,
                ts_a,
                amt_a,
                "5999",
                f"MERCH_90{idx:02d}",
                "US",
                "CNP",
                False,
                status_a,
                None,
                None,
                "ONLINE",
                is_fraud=1,
                fraud_typology="CARD_TESTING",
            )
        ts_break = t_base + timedelta(minutes=9)
        add_row(
            victim,
            ts_break,
            round(float(rng.uniform(220.0, 480.0)), 2),
            "5732",
            f"MERCH_90{idx:02d}",
            "US",
            "CNP",
            False,
            "APPROVED",
            None,
            None,
            "ONLINE",
            is_fraud=1,
            fraud_typology="CARD_TESTING",
        )
        last_card_ts[victim["card_token"]] = ts_break

    # 2. Impossible Travel / Geo-Velocity (18 fraud tx)
    for idx in range(18):
        victim = active_cards[20 + idx]
        ts_legit = last_card_ts[victim["card_token"]] + timedelta(hours=10)
        lat1, lon1 = _jitter_coords(rng, victim["home_lat"], victim["home_lon"])
        add_row(
            victim,
            ts_legit,
            32.00,
            "5812",
            victim["fav_merchants"][0],
            victim["home_country"],
            "POS",
            True,
            "APPROVED",
            lat1,
            lon1,
            victim["home_city"],
        )
        distant = [h for h in DISTANT_FRAUD_HUBS if h["city"] != victim["home_city"]][idx % 3]
        ts_fraud = ts_legit + timedelta(minutes=int(rng.integers(12, 40)))
        add_row(
            victim,
            ts_fraud,
            round(float(rng.uniform(180.0, 890.0)), 2),
            "5311",
            f"MERCH_88{idx:02d}",
            distant["country"],
            "POS",
            True,
            "APPROVED",
            distant["lat"],
            distant["lon"],
            distant["city"],
            is_fraud=1,
            fraud_typology="IMPOSSIBLE_TRAVEL",
        )
        last_card_ts[victim["card_token"]] = ts_fraud

    # 3. High-Risk MCC + CNP Anomaly (22 fraud tx)
    std_cards = [c for c in active_cards if c["customer_segment"] == "STANDARD"]
    for idx in range(22):
        victim = std_cards[idx]
        ts_fraud = last_card_ts[victim["card_token"]] + timedelta(hours=14)
        last_card_ts[victim["card_token"]] = ts_fraud
        mcc = HIGH_RISK_MCCS[idx % len(HIGH_RISK_MCCS)]
        country = CROSS_BORDER_COUNTRIES[idx % len(CROSS_BORDER_COUNTRIES)]
        amt = round(float(rng.uniform(450.0, 1650.0)), 2)
        add_row(
            victim,
            ts_fraud,
            amt,
            mcc,
            f"MERCH_77{idx:02d}",
            country,
            "CNP",
            False,
            "APPROVED",
            None,
            None,
            "ONLINE",
            is_fraud=1,
            fraud_typology="HIGH_RISK_CNP",
        )

    # 4. ATM / Cash-Out Structuring (18 fraud tx)
    for idx in range(6):
        victim = active_cards[55 + idx]
        t_base = last_card_ts[victim["card_token"]] + timedelta(days=1, hours=22)
        for w in range(3):
            ts_w = t_base + timedelta(hours=w * 4, minutes=int(rng.integers(5, 40)))
            lat, lon = _jitter_coords(rng, victim["home_lat"], victim["home_lon"], scale=0.06)
            amt_w = round(float(rng.uniform(620.0, 940.0)), 2)
            add_row(
                victim,
                ts_w,
                amt_w,
                "6011",
                f"ATM_STR_{idx}_{w}",
                victim["home_country"],
                "ATM",
                True,
                "APPROVED",
                lat,
                lon,
                victim["home_city"],
                is_fraud=1,
                fraud_typology="ATM_STRUCTURING",
            )
            last_card_ts[victim["card_token"]] = ts_w

    # 5. Dormant Card Reactivation Burst (17 fraud tx)
    for idx, occ_card in enumerate(occasional_cards[3:20]):
        ts_burst = last_card_ts[occ_card["card_token"]] + timedelta(days=int(rng.integers(95, 112)))
        last_card_ts[occ_card["card_token"]] = ts_burst
        amt_burst = round(float(rng.uniform(650.0, 1950.0)), 2)
        add_row(
            occ_card,
            ts_burst,
            amt_burst,
            str(rng.choice(["5732", "5944", "6051"])),
            f"MERCH_66{idx:02d}",
            "US",
            "CNP",
            False,
            "APPROVED",
            None,
            None,
            "ONLINE",
            is_fraud=1,
            fraud_typology="DORMANT_REACTIVATION",
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["timestamp", "card_token", "transaction_id"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic payment card transactions.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_card_transactions.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument("--normal-rows", type=int, default=4900, help="Target normal transaction count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    df = generate_dataset(total_normal_rows=args.normal_rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    fraud_count = int(df["is_fraud"].sum())
    fraud_pct = (fraud_count / len(df)) * 100.0
    print(f"Generated {len(df):,} synthetic transactions -> {args.output}")
    print(f"Injected fraud transactions: {fraud_count} ({fraud_pct:.2f}%)")
    print("Typology breakdown:")
    print(df[df["is_fraud"] == 1]["fraud_typology"].value_counts().to_string())


if __name__ == "__main__":
    main()