"""
fetch_data.py - Polymarket Whale Trade Data Retrieval
=====================================================
Target Wallet: influenz.eth (0xe8dd7741ccb12350957ec71e9ee332e0d1e6ec86)

Optimized single-pass approach (per task2_spec.md Section VI):
  - ONLY fetch Taker trades (aggressive orders)
  - Filter: usdcSize > $100 (discard noise)
  - Temporal aggregation for dense periods (>50 trades/min → 1-min OHLCV)
  - Page backward from newest, stop when we exceed the time window
"""

import os
import json
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

# ── Configuration ──────────────────────────────────────────────────────────────
WALLET = "0xe8dd7741ccb12350957ec71e9ee332e0d1e6ec86"
WALLET_NAME = "influenz.eth"
BASE_URL = "https://data-api.polymarket.com"
GAMMA_URL = "https://gamma-api.polymarket.com"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LOOKBACK_DAYS = 14
MIN_USDC_SIZE = 100.0         # Discard trades < $100
AGGREGATION_THRESHOLD = 50    # If >50 trades/min, aggregate to 1-min OHLCV

os.makedirs(DATA_DIR, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (research backtest)",
    "Accept": "application/json",
})


def fetch_activity_filtered(wallet: str, start_ts: int, end_ts: int) -> list[dict]:
    """
    Fetch trade activity via /activity endpoint with time-based pagination.
    Applies $100 minimum filter on the fly (per spec Section VI).
    """
    filtered_trades = []
    cursor_start = start_ts
    page = 0
    total_raw = 0

    print(f"[Fetch] Activity trades > ${MIN_USDC_SIZE:.0f} for {wallet}")
    print(f"  Window: {datetime.fromtimestamp(start_ts, tz=timezone.utc)} → "
          f"{datetime.fromtimestamp(end_ts, tz=timezone.utc)}")

    while cursor_start < end_ts:
        url = (
            f"{BASE_URL}/activity?user={wallet}&type=TRADE&limit=500"
            f"&sortDirection=ASC&start={cursor_start}&end={end_ts}"
        )
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        batch = resp.json()

        if len(batch) == 0:
            break

        total_raw += len(batch)

        for t in batch:
            # Compute usdcSize
            size = float(t.get("size", 0))
            price = float(t.get("price", 0))
            usdc_size = size * price
            if usdc_size < MIN_USDC_SIZE:
                continue
            t["usdcSize"] = usdc_size
            filtered_trades.append(t)

        latest_ts = max(t["timestamp"] for t in batch)
        cursor_start = latest_ts + 1
        page += 1

        if page % 20 == 0 or len(batch) < 500:
            print(f"  Page {page}: raw={total_raw}, kept={len(filtered_trades)}, "
                  f"latest={datetime.fromtimestamp(latest_ts, tz=timezone.utc)}")

        if len(batch) < 500:
            break
        time.sleep(0.3)

    print(f"  ✓ Total: {total_raw} raw → {len(filtered_trades)} after >${MIN_USDC_SIZE:.0f} filter "
          f"(kept {len(filtered_trades)/max(total_raw,1)*100:.1f}%)")
    return filtered_trades


def build_dataframe(trades: list[dict]) -> pd.DataFrame:
    """Build DataFrame from taker trades. All trades are already taker."""
    print("\n[Processing] Building DataFrame...")

    df = pd.DataFrame(trades)
    if df.empty:
        print("  ⚠ No trades found!")
        return df

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["is_taker"] = 1  # All trades are taker

    # Ensure usdcSize exists
    if "usdcSize" not in df.columns:
        df["usdcSize"] = df["size"].astype(float) * df["price"].astype(float)

    df["size"] = df["size"].astype(float)
    df["price"] = df["price"].astype(float)

    df = df.sort_values("timestamp").reset_index(drop=True)

    cols = [
        "timestamp", "datetime", "conditionId", "title", "slug", "eventSlug",
        "outcome", "outcomeIndex", "side", "size", "usdcSize", "price",
        "asset", "transactionHash", "is_taker",
    ]
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols]

    return df


def apply_temporal_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    """
    If trade density > AGGREGATION_THRESHOLD trades/min in any period,
    aggregate those periods into 1-minute OHLCV buckets per market.
    """
    print("\n[Aggregation] Checking trade density...")

    df["minute"] = df["datetime"].dt.floor("min")
    minute_counts = df.groupby("minute").size()
    dense_minutes = minute_counts[minute_counts > AGGREGATION_THRESHOLD]

    if len(dense_minutes) == 0:
        print(f"  No minutes exceed {AGGREGATION_THRESHOLD} trades/min. Skipping aggregation.")
        df = df.drop(columns=["minute"])
        return df

    print(f"  {len(dense_minutes)} minutes exceed {AGGREGATION_THRESHOLD} trades/min. Aggregating...")

    # Split into dense vs sparse
    dense_mask = df["minute"].isin(dense_minutes.index)
    sparse_df = df[~dense_mask].copy()
    dense_df = df[dense_mask].copy()

    # Aggregate dense periods into 1-min OHLCV per market
    agg_rows = []
    for (minute, cid), group in dense_df.groupby(["minute", "conditionId"]):
        agg_rows.append({
            "timestamp": int(minute.timestamp()),
            "datetime": minute,
            "conditionId": cid,
            "title": group["title"].iloc[0],
            "slug": group["slug"].iloc[0] if "slug" in group.columns else "",
            "eventSlug": group["eventSlug"].iloc[0] if "eventSlug" in group.columns else "",
            "outcome": group["outcome"].iloc[0],
            "outcomeIndex": group["outcomeIndex"].iloc[0] if "outcomeIndex" in group.columns else 0,
            "side": "BUY" if group[group["side"] == "BUY"]["usdcSize"].sum() >
                    group[group["side"] == "SELL"]["usdcSize"].sum() else "SELL",
            "size": group["size"].sum(),
            "usdcSize": group["usdcSize"].sum(),
            "price": group["price"].iloc[-1],  # close price
            "asset": group["asset"].iloc[0] if "asset" in group.columns else "",
            "transactionHash": group["transactionHash"].iloc[0],
            "is_taker": 1,
        })

    agg_df = pd.DataFrame(agg_rows)
    if not agg_df.empty:
        agg_df["datetime"] = pd.to_datetime(agg_df["datetime"], utc=True)

    # Combine sparse (individual) + aggregated
    sparse_df = sparse_df.drop(columns=["minute"])
    result = pd.concat([sparse_df, agg_df], ignore_index=True)
    result = result.sort_values("timestamp").reset_index(drop=True)

    print(f"  Dense trades: {len(dense_df)} → {len(agg_df)} aggregated rows")
    print(f"  Final: {len(result)} rows (was {len(df)})")
    return result


def print_summary(df: pd.DataFrame):
    """Print data quality summary."""
    print("\n" + "=" * 70)
    print("DATA SUMMARY")
    print("=" * 70)

    print(f"Total trades: {len(df)}")
    print(f"Date range: {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"Unique markets: {df['conditionId'].nunique()}")
    print(f"BUY trades: {(df['side']=='BUY').sum()} ({(df['side']=='BUY').mean()*100:.1f}%)")
    print(f"SELL trades: {(df['side']=='SELL').sum()} ({(df['side']=='SELL').mean()*100:.1f}%)")
    print(f"Total volume (USDC): ${df['usdcSize'].sum():,.2f}")
    print(f"Avg trade size: ${df['usdcSize'].mean():,.2f}")

    # Per-day breakdown
    print("\n── Daily Breakdown ──")
    df_copy = df.copy()
    df_copy["date"] = df_copy["datetime"].dt.date
    daily = df_copy.groupby("date").agg(
        trades=("timestamp", "count"),
        volume_usdc=("usdcSize", "sum"),
        markets=("conditionId", "nunique"),
    )
    for date, row in daily.iterrows():
        print(f"  {date}: {row['trades']:>5} trades, "
              f"${row['volume_usdc']:>12,.2f} vol, "
              f"{row['markets']:>3} markets")

    # Per-market breakdown (top 10)
    print("\n── Top Markets by Volume ──")
    market_stats = df.groupby(["conditionId", "title"]).agg(
        trades=("timestamp", "count"),
        volume_usdc=("usdcSize", "sum"),
    ).sort_values("volume_usdc", ascending=False)
    for (cid, title), row in market_stats.head(10).iterrows():
        short_title = title[:50] if isinstance(title, str) else str(title)[:50]
        print(f"  {short_title:<50} | {row['trades']:>5} trades | "
              f"${row['volume_usdc']:>10,.2f}")

    # Data quality checks
    print("\n── Data Quality ──")
    assert (df["price"] >= 0).all() and (df["price"] <= 1).all(), "Price out of [0,1] range!"
    print("  ✓ All prices in [0, 1]")
    assert (df["size"] > 0).all(), "Negative or zero size found!"
    print("  ✓ All sizes > 0")
    assert (df["usdcSize"] >= MIN_USDC_SIZE).all(), f"Trades < ${MIN_USDC_SIZE} found!"
    print(f"  ✓ All trades ≥ ${MIN_USDC_SIZE:.0f}")


def fetch_positions(wallet: str) -> list[dict]:
    """Fetch current open positions."""
    print(f"\n[Positions] Fetching for {wallet}")
    url = f"{BASE_URL}/positions?user={wallet}&sizeThreshold=0"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    positions = resp.json()
    print(f"  ✓ Open positions: {len(positions)}")
    return positions


def fetch_profile(wallet: str) -> dict:
    """Fetch public profile info."""
    print(f"\n[Profile] Fetching for {wallet}")
    url = f"{GAMMA_URL}/public-profile?address={wallet}"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    profile = resp.json()
    print(f"  ✓ Profile: {profile.get('name', 'N/A')}")
    return profile


def main():
    print(f"{'=' * 70}")
    print(f"POLYMARKET WHALE DATA FETCHER (Taker > ${MIN_USDC_SIZE:.0f} only)")
    print(f"Wallet: {WALLET_NAME} ({WALLET})")
    print(f"{'=' * 70}\n")

    # Calculate time window
    now = datetime.now(timezone.utc)
    end_ts = int(now.timestamp())
    start_ts = int((now - timedelta(days=LOOKBACK_DAYS)).timestamp())

    # Fetch activity trades with $100 filter
    trades = fetch_activity_filtered(WALLET, start_ts, end_ts)

    # Build DataFrame
    df = build_dataframe(trades)

    if df.empty:
        print("No data retrieved. Exiting.")
        return

    # Apply temporal aggregation for dense periods
    df = apply_temporal_aggregation(df)

    # Print summary
    print_summary(df)

    # Save outputs
    csv_path = os.path.join(DATA_DIR, "all_trades.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved {len(df)} trades to {csv_path}")

    # Fetch and save positions
    positions = fetch_positions(WALLET)
    positions_path = os.path.join(DATA_DIR, "positions.json")
    with open(positions_path, "w") as f:
        json.dump(positions, f, indent=2)
    print(f"✓ Saved positions to {positions_path}")

    # Fetch and save profile
    profile = fetch_profile(WALLET)
    profile_path = os.path.join(DATA_DIR, "profile.json")
    with open(profile_path, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"✓ Saved profile to {profile_path}")


if __name__ == "__main__":
    main()
