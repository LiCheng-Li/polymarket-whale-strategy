"""
fetch_market_data.py
====================
Fetches full-market price data for the certainty_arb_backtest.py.

Based on Jon-Becker/prediction-market-analysis approach:
  - Gamma API  → market metadata (question, closed, end_date, token IDs)
  - CLOB API   → prices-history per token (hourly price snapshots)

Universe: non-NegRisk binary markets, volume >= $500k,
          closed between 2026-02-02 and 2026-02-16

Output: data/market_data.csv
  columns: timestamp, datetime, market_id, market_title, price, side, size_usd, is_settled, end_date
"""

import os
import json
import time
import httpx
import pandas as pd
from datetime import datetime, timezone

# ── Config ─────────────────────────────────────────────────────────────────────
GAMMA_URL  = "https://gamma-api.polymarket.com/markets"
CLOB_URL   = "https://clob.polymarket.com/prices-history"
DATA_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_CSV     = os.path.join(DATA_DIR, "market_data.csv")
OUTPUT_MARKETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "markets.md")

# Backtest window
TS_START = 1769990400   # 2026-02-02 00:00:00 UTC
TS_END   = 1771286399   # 2026-02-16 23:59:59 UTC

# Market filters
VOLUME_MIN   = 500_000   # USD
ENTRY_PRICE_MIN = 0.85   # Only keep price snapshots >= this (strategy threshold)

SLEEP_GAMMA = 0.2
SLEEP_CLOB  = 0.15

client = httpx.Client(timeout=20, headers={"User-Agent": "Mozilla/5.0 (research)"})


# ── 1. Fetch market universe from Gamma API ────────────────────────────────────

def fetch_markets() -> list[dict]:
    """Get all non-NegRisk binary markets closed during Feb 2-16 with volume >= 500k."""
    markets = []
    offset = 0
    while True:
        resp = client.get(GAMMA_URL, params={
            "limit":           500,
            "closed":          "true",
            "end_date_min":    "2026-02-02T00:00:00Z",
            "end_date_max":    "2026-02-16T23:59:59Z",
            "volume_num_min":  VOLUME_MIN,
            "neg_risk":        "false",
            "offset":          offset,
        })
        resp.raise_for_status()
        batch = resp.json()
        if not isinstance(batch, list) or not batch:
            break
        markets.extend(batch)
        print(f"  Gamma: offset={offset} +{len(batch)} → {len(markets)} markets")
        if len(batch) < 500:
            break
        offset += 500
        time.sleep(SLEEP_GAMMA)
    return markets


def parse_markets(markets: list[dict]) -> list[dict]:
    """Extract relevant fields and expand clobTokenIds."""
    rows = []
    for m in markets:
        question = m.get("question", "")
        closed   = bool(m.get("closed", False))

        try:
            token_ids = json.loads(m["clobTokenIds"]) if isinstance(m["clobTokenIds"], str) else m.get("clobTokenIds", [])
        except Exception:
            token_ids = []

        try:
            outcome_prices = json.loads(m["outcomePrices"]) if isinstance(m["outcomePrices"], str) else m.get("outcomePrices", [])
            outcome_prices = [float(p) for p in outcome_prices]
        except Exception:
            outcome_prices = []

        # Keep only the YES token (the one with the highest final price)
        # If prices are [0, 1] → YES token is index 1; if [1, 0] → YES token is index 0
        if len(token_ids) >= 2 and len(outcome_prices) >= 2:
            yes_idx = outcome_prices.index(max(outcome_prices))
            yes_token = token_ids[yes_idx]
        elif len(token_ids) == 1:
            yes_token = token_ids[0]
        else:
            continue

        rows.append({
            "market_id":    yes_token,
            "market_title": question,
            "is_settled":   int(closed),
            "end_date":     m.get("endDate", ""),
            "volume":       float(m.get("volume", 0)),
        })
    return rows


# ── 2. Fetch price history from CLOB ──────────────────────────────────────────

def fetch_price_history(token_id: str) -> list[dict]:
    """
    Fetch all price history for a token from CLOB.
    Returns list of {t: unix_ts, p: price} filtered to [TS_START, TS_END].
    """
    try:
        resp = client.get(CLOB_URL, params={
            "market":   token_id,
            "interval": "max",
            "fidelity": 60,    # hourly granularity
        })
        resp.raise_for_status()
        data = resp.json()
        history = data.get("history", [])
        # Filter to backtest window
        filtered = [
            h for h in history
            if TS_START <= h["t"] <= TS_END and h["p"] >= ENTRY_PRICE_MIN
        ]
        return filtered
    except Exception as e:
        return []


# ── 3. Build market_data.csv ──────────────────────────────────────────────────

def build_rows(market_meta: list[dict]) -> list[dict]:
    rows = []
    total = len(market_meta)
    skipped = 0

    for i, m in enumerate(market_meta):
        token   = m["market_id"]
        title   = m["market_title"]
        end_date_str = m["end_date"]

        # Parse end_date to unix timestamp for per-row is_settled comparison
        end_ts = None
        if end_date_str:
            try:
                end_ts = datetime.fromisoformat(end_date_str.replace("Z", "+00:00")).timestamp()
            except Exception:
                end_ts = None

        history = fetch_price_history(token)
        time.sleep(SLEEP_CLOB)

        if not history:
            skipped += 1
            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{total}] skipped={skipped} rows_so_far={len(rows)}")
            continue

        for h in history:
            # is_settled is dynamic: 1 if this snapshot is at or after end_date
            row_settled = int(end_ts is not None and h["t"] >= end_ts)
            rows.append({
                "timestamp":    h["t"],
                "datetime":     datetime.fromtimestamp(h["t"], tz=timezone.utc).isoformat(),
                "market_id":    token,
                "market_title": title,
                "price":        h["p"],
                "side":         "BUY",   # strategy scans for buy opportunities
                "size_usd":     500.0,   # placeholder — actual sizing handled by backtest
                "is_settled":   row_settled,
                "end_date":     end_date_str,
            })

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] skipped={skipped} rows_so_far={len(rows)}")

    return rows


# ── 4. Write markets.md ───────────────────────────────────────────────────────

def save_markets_md(market_meta: list[dict], df: pd.DataFrame):
    """Write markets.md listing all markets included in the backtest."""
    # Aggregate stats per market
    stats = df.groupby("market_id").agg(
        snapshots=("price", "count"),
        price_min=("price", "min"),
        price_max=("price", "max"),
        is_settled=("is_settled", "first"),
    ).reset_index()
    stats_map = {row["market_id"]: row for _, row in stats.iterrows()}

    lines = [
        "# Backtest Market Universe",
        "",
        f"**Period**: 2026-02-02 ~ 2026-02-16  ",
        f"**Filter**: closed markets | volume ≥ $500,000 | negRisk=false | price ≥ 0.85  ",
        f"**Total markets**: {len(market_meta)}  ",
        f"**Markets with price data**: {df['market_id'].nunique()}  ",
        "",
        "---",
        "",
        "| # | Market | End Date | Vol | Settled | Price Range | Snapshots |",
        "|---|--------|----------|-----|---------|-------------|-----------|",
    ]

    for i, m in enumerate(sorted(market_meta, key=lambda x: -x["volume"]), 1):
        tid = m["market_id"]
        s = stats_map.get(tid)
        if s is None:
            continue
        end = m["end_date"][:10] if m["end_date"] else "?"
        vol = f"${m['volume']:,.0f}"
        settled = "✓" if m["is_settled"] else "○"
        p_range = f"{s['price_min']:.3f}~{s['price_max']:.3f}"
        title = m["market_title"][:70]
        lines.append(
            f"| {i} | {title} | {end} | {vol} | {settled} | {p_range} | {int(s['snapshots'])} |"
        )

    with open(OUTPUT_MARKETS, "w") as f:
        f.write("\n".join(lines) + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 65)
    print("FETCH MARKET DATA FOR BACKTEST")
    print(f"Universe: closed Feb 2-16 2026 | volume >= ${VOLUME_MIN:,} | negRisk=false")
    print(f"Price filter: >= {ENTRY_PRICE_MIN} (strategy entry threshold)")
    print(f"Output: {OUTPUT_CSV}")
    print("=" * 65)

    # Step 1: market list
    print("\n[1/3] Fetching market universe from Gamma API...")
    raw_markets = fetch_markets()
    print(f"  Total markets: {len(raw_markets)}")

    market_meta = parse_markets(raw_markets)
    print(f"  After parsing (YES-token only): {len(market_meta)}")

    # Step 2: price histories
    print(f"\n[2/3] Fetching CLOB price histories ({len(market_meta)} tokens)...")
    rows = build_rows(market_meta)
    print(f"  Total price snapshots (price >= {ENTRY_PRICE_MIN}): {len(rows)}")

    if not rows:
        print("No data collected. Check filters or API connectivity.")
        return

    # Step 3: save
    print(f"\n[3/3] Saving to {OUTPUT_CSV}...")
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    print(f"  Markets with data: {df['market_id'].nunique()}")
    print(f"  Date range: {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"  Price range: {df['price'].min():.4f} → {df['price'].max():.4f}")

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved {len(df)} rows")

    # Write markets.md
    save_markets_md(market_meta, df)
    print(f"  Saved market list → {OUTPUT_MARKETS}")
    print("\nDone. Run: python3 certainty_arb_backtest.py")


if __name__ == "__main__":
    main()
