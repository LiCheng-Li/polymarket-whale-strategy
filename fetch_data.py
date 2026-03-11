"""
fetch_data.py - Polymarket Whale Trade Data Retrieval (Subgraph)
================================================================
Target Wallet: influenz.eth (0xe8dd7741ccb12350957ec71e9ee332e0d1e6ec86)
Source:        Goldsky Orderbook Subgraph (OrderFilledEvent)
Period:        2026-01-01 ~ 2026-01-31 UTC

Rules (task2_spec.md Section VI):
  - ONLY fetch Taker trades (wallet == taker address)
  - Filter: usd_value > $100
  - Output: data/raw_trades.csv
"""

import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone

# ── Config ─────────────────────────────────────────────────────────────────────
WALLET      = "0xe8dd7741ccb12350957ec71e9ee332e0d1e6ec86"
WALLET_NAME = "influenz.eth"

ENDPOINT = (
    "https://api.goldsky.com/api/public/"
    "project_cl6mb8i9h0003e201j6li0diw/"
    "subgraphs/orderbook-subgraph/0.0.1/gn"
)

# 2026-01-01 00:00:00 UTC
TS_START = 1767225600
# 2026-01-31 23:59:59 UTC
TS_END   = 1769903999

MIN_USD  = 100.0          # drop trades with USD value <= $100
USDC_ID  = "0"            # asset ID 0 = USDC in CTF Exchange

DATA_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_CSV  = os.path.join(DATA_DIR, "raw_trades.csv")

# ── GraphQL query (timestamp cursor pagination) ────────────────────────────────
QUERY = """
query TakerTrades($wallet: String!, $tsFrom: Int!, $tsEnd: Int!) {
  orderFilledEvents(
    first: 1000
    orderBy: timestamp
    orderDirection: asc
    where: {
      taker: $wallet
      timestamp_gte: $tsFrom
      timestamp_lte: $tsEnd
    }
  ) {
    id
    transactionHash
    timestamp
    orderHash
    maker
    taker
    makerAssetId
    takerAssetId
    makerAmountFilled
    takerAmountFilled
    fee
  }
}
"""


def gql(variables: dict) -> list[dict]:
    resp = requests.post(
        ENDPOINT,
        json={"query": QUERY, "variables": variables},
        timeout=60,
    )
    resp.raise_for_status()
    body = resp.json()
    if "errors" in body:
        raise RuntimeError(f"GraphQL error: {body['errors']}")
    return body["data"]["orderFilledEvents"]


def fetch_all() -> list[dict]:
    """
    Paginate by timestamp cursor.
    If last page returns 1000 rows, advance cursor to last timestamp
    and deduplicate by id to handle ties at the boundary.
    """
    seen_ids: set[str] = set()
    all_events: list[dict] = []
    ts_from = TS_START
    page = 0

    while True:
        batch = gql({
            "wallet": WALLET,
            "tsFrom": ts_from,
            "tsEnd":  TS_END,
        })

        if not batch:
            break

        # deduplicate (handles timestamp tie at page boundary)
        new = [e for e in batch if e["id"] not in seen_ids]
        for e in new:
            seen_ids.add(e["id"])
        all_events.extend(new)

        page += 1
        print(f"  Page {page}: +{len(new)} new events (total {len(all_events)})")

        if len(batch) < 1000:
            break

        # advance cursor to last timestamp in batch
        ts_from = int(batch[-1]["timestamp"])
        time.sleep(0.3)

    return all_events


def compute_usd_value(row) -> float:
    """
    In CTF Exchange:
      - takerAssetId == "0"  → taker pays USDC  → BUY  → usd = takerAmountFilled
      - makerAssetId == "0"  → maker pays USDC  → SELL → usd = makerAmountFilled
    Amounts are in USDC with 6 decimals.
    """
    if str(row["takerAssetId"]) == USDC_ID:
        return int(row["takerAmountFilled"]) / 1e6
    elif str(row["makerAssetId"]) == USDC_ID:
        return int(row["makerAmountFilled"]) / 1e6
    else:
        # fallback: use larger of the two amounts as USDC proxy
        return max(int(row["makerAmountFilled"]), int(row["takerAmountFilled"])) / 1e6


def derive_side(row) -> str:
    """BUY = taker pays USDC to get outcome tokens. SELL = opposite."""
    return "BUY" if str(row["takerAssetId"]) == USDC_ID else "SELL"


def derive_outcome_token(row) -> str:
    """Return the outcome token asset ID."""
    return str(row["makerAssetId"]) if str(row["takerAssetId"]) == USDC_ID else str(row["takerAssetId"])


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 65)
    print(f"POLYMARKET SUBGRAPH FETCHER  |  Taker-only  |  > ${MIN_USD:.0f}")
    print(f"Wallet : {WALLET_NAME} ({WALLET})")
    print(f"Period : 2026-01-01 → 2026-01-31 UTC")
    print(f"Source : Goldsky orderbook-subgraph")
    print("=" * 65)

    # ── 1. Fetch ────────────────────────────────────────────────────────────────
    print("\n[1/3] Fetching from subgraph...")
    raw = fetch_all()
    print(f"  Raw taker events: {len(raw)}")

    if not raw:
        print("No data found. Check endpoint or time range.")
        return

    # ── 2. Build DataFrame & filter ────────────────────────────────────────────
    print("\n[2/3] Processing...")
    df = pd.DataFrame(raw)

    # numeric conversions
    df["timestamp"]          = pd.to_numeric(df["timestamp"])
    df["makerAmountFilled"]  = pd.to_numeric(df["makerAmountFilled"])
    df["takerAmountFilled"]  = pd.to_numeric(df["takerAmountFilled"])
    df["fee"]                = pd.to_numeric(df["fee"])

    df["datetime"]      = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["usd_value"]     = df.apply(compute_usd_value, axis=1)
    df["side"]          = df.apply(derive_side, axis=1)
    df["outcome_token"] = df.apply(derive_outcome_token, axis=1)

    before = len(df)
    df = df[df["usd_value"] > MIN_USD].reset_index(drop=True)
    print(f"  After ${MIN_USD:.0f} filter: {len(df)} / {before} trades kept")

    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── 3. Save ────────────────────────────────────────────────────────────────
    print(f"\n[3/3] Saving to {OUTPUT_CSV}...")
    cols = [
        "timestamp", "datetime",
        "side", "outcome_token",
        "makerAmountFilled", "takerAmountFilled", "usd_value",
        "fee", "maker", "taker",
        "makerAssetId", "takerAssetId",
        "transactionHash", "orderHash", "id",
    ]
    df[cols].to_csv(OUTPUT_CSV, index=False)

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"Total trades   : {len(df)}")
    print(f"Date range     : {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"BUY trades     : {(df['side']=='BUY').sum()}")
    print(f"SELL trades    : {(df['side']=='SELL').sum()}")
    print(f"Total volume   : ${df['usd_value'].sum():,.2f}")
    print(f"Avg trade size : ${df['usd_value'].mean():,.2f}")
    print(f"Unique markets : {df['outcome_token'].nunique()}")
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
