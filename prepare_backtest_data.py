"""
prepare_backtest_data.py
========================
Transforms raw_trades_backtest.csv → market_data.csv
for use with certainty_arb_backtest.py.

Fetches from Gamma API (no hardcoded defaults):
  - question     → market_title
  - closed       → is_settled
  - outcomePrices → latest price (for positions without a trade price)

Output columns required by backtest:
  timestamp, datetime, market_id, market_title, price, side, size_usd, is_settled
"""

import os
import time
import requests
import pandas as pd

DATA_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INPUT_CSV  = os.path.join(DATA_DIR, "raw_trades_backtest.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "market_data.csv")
GAMMA_URL  = "https://gamma-api.polymarket.com/markets"
BATCH_SIZE = 10   # tokens per Gamma API request
SLEEP_S    = 0.3

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (research)", "Accept": "application/json"})


# ── 1. Load raw trades ─────────────────────────────────────────────────────────

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime"]          = pd.to_datetime(df["datetime"], utc=True)
    df["makerAmountFilled"] = pd.to_numeric(df["makerAmountFilled"])
    df["takerAmountFilled"] = pd.to_numeric(df["takerAmountFilled"])
    df["outcome_token"]     = df["outcome_token"].astype(str)
    return df.sort_values("timestamp").reset_index(drop=True)


# ── 2. Compute implied price per trade ────────────────────────────────────────

def compute_price(df: pd.DataFrame) -> pd.Series:
    """
    BUY:  taker pays USDC (takerAmountFilled), receives outcome tokens (makerAmountFilled)
          price = USDC_paid / tokens_received = takerAmountFilled / makerAmountFilled
    SELL: taker sends outcome tokens (takerAmountFilled), receives USDC (makerAmountFilled)
          price = USDC_received / tokens_sent = makerAmountFilled / takerAmountFilled
    Both amounts share the same 6-decimal base so the ratio is dimensionless.
    """
    prices = []
    for _, r in df.iterrows():
        if r["side"] == "BUY":
            p = r["takerAmountFilled"] / r["makerAmountFilled"] if r["makerAmountFilled"] else None
        else:
            p = r["makerAmountFilled"] / r["takerAmountFilled"] if r["takerAmountFilled"] else None
        prices.append(p)
    return pd.Series(prices, index=df.index)


# ── 3. Fetch market metadata from Gamma API ───────────────────────────────────

def fetch_market_meta(tokens: list[str]) -> dict[str, dict]:
    """
    Batch-query Gamma API.
    Returns dict: token_id → {"title": str, "closed": bool, "outcome_price": float}
    Only includes tokens successfully resolved by the API.
    """
    result: dict[str, dict] = {}
    total = len(tokens)

    for i in range(0, total, BATCH_SIZE):
        batch = tokens[i : i + BATCH_SIZE]
        params = {"clob_token_ids": ",".join(batch)}
        try:
            resp = session.get(GAMMA_URL, params=params, timeout=20)
            resp.raise_for_status()
            markets = resp.json()
        except Exception as e:
            print(f"  [warn] Gamma API error batch {i//BATCH_SIZE + 1}: {e}")
            time.sleep(1)
            continue

        for mkt in markets:
            clob_ids = mkt.get("clobTokenIds") or []
            # Parse outcomePrices to get the price for each token slot
            outcome_prices_raw = mkt.get("outcomePrices") or []
            try:
                outcome_prices = [float(p) for p in outcome_prices_raw]
            except Exception:
                outcome_prices = []

            for idx, tid in enumerate(clob_ids):
                if tid in batch:
                    op = outcome_prices[idx] if idx < len(outcome_prices) else None
                    result[tid] = {
                        "title":  mkt.get("question") or mkt.get("slug") or tid,
                        "closed": bool(mkt.get("closed", False)),
                        "active": bool(mkt.get("active", True)),
                        "outcome_price": op,
                        "end_date": mkt.get("endDate"),
                    }

        done = min(i + BATCH_SIZE, total)
        print(f"  Gamma API: {done}/{total} tokens fetched ({len(result)} resolved)")
        time.sleep(SLEEP_S)

    return result


# ── 4. Build market_data.csv ──────────────────────────────────────────────────

def build_market_data(df: pd.DataFrame, meta: dict[str, dict]) -> pd.DataFrame:
    unresolved = [t for t in df["outcome_token"].unique() if t not in meta]
    if unresolved:
        print(f"\n  [warn] {len(unresolved)} tokens not resolved by Gamma API — dropped")
        df = df[df["outcome_token"].isin(meta)].copy()

    df["market_id"]    = df["outcome_token"]
    df["market_title"] = df["outcome_token"].map(lambda t: meta[t]["title"])
    df["is_settled"]   = df["outcome_token"].map(lambda t: int(meta[t]["closed"]))
    df["size_usd"]     = df["usd_value"]
    df["price"]        = compute_price(df)

    # Drop rows where price could not be computed
    before = len(df)
    df = df.dropna(subset=["price"])
    df = df[(df["price"] > 0) & (df["price"] <= 1)]
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} rows with invalid price")

    cols = ["timestamp", "datetime", "market_id", "market_title",
            "price", "side", "size_usd", "is_settled"]
    return df[cols].sort_values("timestamp").reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("PREPARE BACKTEST DATA")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print("=" * 65)

    # Load
    print("\n[1/4] Loading raw trades...")
    df = load_raw(INPUT_CSV)
    print(f"  {len(df)} trades, {df['outcome_token'].nunique()} unique markets")
    print(f"  Period: {df['datetime'].min()} → {df['datetime'].max()}")

    # Fetch metadata
    tokens = df["outcome_token"].unique().tolist()
    print(f"\n[2/4] Fetching market metadata from Gamma API ({len(tokens)} tokens)...")
    meta = fetch_market_meta(tokens)
    print(f"  Resolved: {len(meta)} / {len(tokens)} tokens")

    settled_count = sum(1 for v in meta.values() if v["closed"])
    print(f"  Settled markets: {settled_count}")
    print(f"  Active markets : {len(meta) - settled_count}")

    # Build
    print("\n[3/4] Building market_data.csv...")
    out = build_market_data(df, meta)
    print(f"  Output rows: {len(out)}")
    print(f"  BUY signals : {(out['side']=='BUY').sum()}")
    print(f"  SELL signals: {(out['side']=='SELL').sum()}")
    print(f"  Price range : {out['price'].min():.4f} → {out['price'].max():.4f}")
    print(f"  Settled rows: {out['is_settled'].sum()}")

    # Save
    print(f"\n[4/4] Saving...")
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved {len(out)} rows → {OUTPUT_CSV}")

    # Quick sanity
    print("\n-- Sanity Checks --")
    assert out["price"].between(0, 1).all(), "Price out of [0,1]!"
    print("  All prices in (0, 1]: OK")
    assert out["size_usd"].gt(0).all(), "size_usd <= 0 found!"
    print("  All size_usd > 0: OK")
    assert out["market_title"].notna().all(), "Null market_title found!"
    print("  All market_title present: OK")

    print("\nDone. Run: python3 certainty_arb_backtest.py")


if __name__ == "__main__":
    main()
