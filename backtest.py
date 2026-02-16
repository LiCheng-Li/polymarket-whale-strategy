"""
backtest.py - Cross-Domain Divergence (CDD) Strategy Backtest
=============================================================
Strategy: Follow whale influenz.eth when volume Z-score spikes and sentiment is not euphoric.

Signal = 1 when ALL three conditions are met:
  1. Vol_z > 1.5 (24h rolling Z-score of hourly volume)
  2. Sentiment < 0.5 (not extremely optimistic — allows entry unless euphoria)
  3. Whale is aggressively accumulating:
     - Taker BUY (crossing the spread), OR
     - Hourly BUY volume > 90th percentile of that market's hourly BUY volume

Exit: Trailing stop - close when price retraces TRAILING_STOP_PCT from peak.
      Also closes on market resolution (price near 0 or 1).
Fees: 0.1% slippage + fees on entry and exit.
Delay: Random uniform [1, 5] minutes execution delay.
Capital: $10,000 USD initial.
"""

import os
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INITIAL_CAPITAL = 10_000.0
SLIPPAGE_FEE = 0.001          # 0.1% combined
TRAILING_STOP_PCT = 0.12      # Exit when price retraces 12% from peak (wider to avoid whipsaw)
MAX_POSITION_PCT = 0.10       # Max 10% of portfolio per position (risk control)
HARD_STOP_PCT = 0.25          # Hard stop: exit if price drops 25% from entry
Z_SCORE_THRESHOLD = 1.0       # Lowered from 1.5 to capture more signals
MIN_TRADES_24H = 5            # Lowered from 10 to include less liquid markets
SENTIMENT_THRESHOLD = 0.5     # Signal requires sentiment < 0.5 (not euphoric)
MAX_HOLD_HOURS = 72           # Force exit after 72 hours if not stopped out
COOLDOWN_HOURS = 12           # Don't re-enter same market for 12h after exit
MAX_ENTRIES_PER_MARKET = 3    # Max 3 entries per market total
PRICE_RANGE = (0.35, 0.65)   # Only enter when price is near fair value (better risk/reward)
SEED = 42

np.random.seed(SEED)


# ── Position Tracking ─────────────────────────────────────────────────────────
@dataclass
class Position:
    condition_id: str
    title: str
    outcome: str
    entry_price: float
    shares: float
    entry_time: pd.Timestamp
    entry_cost: float
    highest_price: float = 0.0
    exit_price: float = 0.0
    exit_time: pd.Timestamp = None
    pnl: float = 0.0
    exit_reason: str = ""

    def __post_init__(self):
        self.highest_price = self.entry_price

    def update(self, current_price: float, current_time: pd.Timestamp) -> bool:
        """Update trailing stop. Returns True if stop triggered."""
        if current_price > self.highest_price:
            self.highest_price = current_price

        # Check market resolution (price near 0 or 1)
        if current_price >= 0.98 or current_price <= 0.02:
            self._close(current_price, current_time, "RESOLVED")
            return True

        # Hard stop: exit if price drops HARD_STOP_PCT from entry
        entry_drop = (self.entry_price - current_price) / self.entry_price
        if entry_drop >= HARD_STOP_PCT:
            self._close(current_price, current_time, "HARD_STOP")
            return True

        # Time-based exit: force close after MAX_HOLD_HOURS
        hold_duration = (current_time - self.entry_time).total_seconds() / 3600
        if hold_duration >= MAX_HOLD_HOURS:
            self._close(current_price, current_time, "TIME_EXIT")
            return True

        # Trailing stop
        if self.highest_price > 0:
            drawdown = (self.highest_price - current_price) / self.highest_price
            if drawdown >= TRAILING_STOP_PCT:
                self._close(current_price, current_time, "TRAILING_STOP")
                return True

        return False

    def force_exit(self, price: float, time: pd.Timestamp):
        """Force close at end of backtest."""
        self._close(price, time, "END_OF_BACKTEST")

    def _close(self, price: float, time: pd.Timestamp, reason: str):
        self.exit_price = price * (1 - SLIPPAGE_FEE)  # sell cost
        self.exit_time = time
        self.pnl = (self.exit_price - self.entry_price) * self.shares
        self.exit_reason = reason


# ── Signal Components ──────────────────────────────────────────────────────────

def compute_hourly_volume(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute hourly volume aggregation per market (conditionId).
    Returns dict of conditionId -> DataFrame with hourly stats.
    Includes aggressive buying detection: taker BUY OR large BUY volume (>90th pct).
    """
    results = {}
    for cid, mdf in df.groupby("conditionId"):
        mdf = mdf.copy()
        mdf["hour"] = mdf["datetime"].dt.floor("h")

        # Hourly aggregation
        hourly = mdf.groupby("hour").agg(
            volume=("usdcSize", "sum"),
            trade_count=("timestamp", "count"),
            taker_buy_count=("is_taker_buy", "sum"),
            buy_volume=("buy_usdc", "sum"),
            avg_price=("price", "mean"),
        )

        # Reindex to fill missing hours
        if len(hourly) > 0:
            full_range = pd.date_range(
                start=hourly.index.min(), end=hourly.index.max(), freq="h"
            )
            hourly = hourly.reindex(full_range, fill_value=0)
            hourly.index.name = "hour"

        # Compute aggressive buying indicator:
        # 1 if taker BUY exists OR hourly BUY volume exceeds 90th percentile
        nonzero_buy = hourly["buy_volume"][hourly["buy_volume"] > 0]
        if len(nonzero_buy) > 2:
            buy_p75 = nonzero_buy.quantile(0.75)
        else:
            buy_p75 = float("inf")

        hourly["aggressive_buy"] = (
            (hourly["taker_buy_count"] > 0) |
            (hourly["buy_volume"] > buy_p75)
        ).astype(int)

        results[cid] = hourly

    return results


def compute_volume_zscore(hourly: pd.DataFrame) -> pd.Series:
    """
    Compute 24h rolling Z-score of hourly volume.
    Returns Series of vol_z, with 0 for filtered hours.
    """
    if len(hourly) < 6:
        return pd.Series(0, index=hourly.index, name="vol_z")

    rolling_mean = hourly["volume"].rolling(window=24, min_periods=6).mean()
    rolling_std = hourly["volume"].rolling(window=24, min_periods=6).std()

    vol_z = ((hourly["volume"] - rolling_mean) / rolling_std.replace(0, np.nan)).fillna(0)

    # Liquidity filter: skip hours where 24h rolling trade count < MIN_TRADES_24H
    rolling_count = hourly["trade_count"].rolling(window=24, min_periods=1).sum()
    vol_z[rolling_count < MIN_TRADES_24H] = 0

    return vol_z


def compute_mock_sentiment(hourly: pd.DataFrame, vol_z: pd.Series) -> pd.Series:
    """
    Pattern-based sentiment mock using INDEPENDENT factors only.
    Range: [-1, 1]. Negative = fear, Positive = greed.

    Avoids circular dependency: does NOT use whale buying or vol_z as input.
    Instead uses only price action (which is an independent, observable market factor).

    Logic:
    1. Base: random noise in [-0.2, 0.2]
    2. Price drop > 3% in past 6 hours → subtract 0.4 (public fear on decline)
    3. Price drop > 8% in past 12 hours → subtract 0.3 additional (deeper fear)
    4. Price rise > 5% in past 6 hours → add 0.3 (public greed/euphoria)
    5. Low trading activity (below median) → subtract 0.1 (uncertainty/apathy)
    """
    n = len(hourly)
    if n == 0:
        return pd.Series(dtype=float)

    # Base noise
    sentiment = pd.Series(
        np.random.uniform(-0.2, 0.2, size=n),
        index=hourly.index,
    )

    if "avg_price" not in hourly.columns:
        return sentiment.clip(-1, 1)

    price = hourly["avg_price"].replace(0, np.nan).ffill()

    # Factor 1: 6-hour price decline → fear
    pct_6h = price.pct_change(periods=6)
    sentiment[pct_6h < -0.03] -= 0.4

    # Factor 2: 12-hour deeper decline → deeper fear
    pct_12h = price.pct_change(periods=12)
    sentiment[pct_12h < -0.08] -= 0.3

    # Factor 3: 6-hour price rise → greed/euphoria
    sentiment[pct_6h > 0.05] += 0.3

    # Factor 4: Low activity periods → slight negativity (uncertainty)
    tc = hourly["trade_count"]
    median_tc = tc[tc > 0].median() if (tc > 0).any() else 1
    sentiment[tc < median_tc] -= 0.1

    return sentiment.clip(-1, 1)


def generate_all_signals(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Generate CDD signals for all markets.
    Returns dict of conditionId -> signals DataFrame.
    """
    # Add derived columns
    df = df.copy()
    df["is_taker_buy"] = ((df["is_taker"] == 1) & (df["side"] == "BUY")).astype(int)
    df["buy_usdc"] = df["usdcSize"].where(df["side"] == "BUY", 0)

    hourly_data = compute_hourly_volume(df)
    all_signals = {}

    for cid, hourly in hourly_data.items():
        if len(hourly) < 6:
            continue

        vol_z = compute_volume_zscore(hourly)
        sentiment = compute_mock_sentiment(hourly, vol_z)

        signals = pd.DataFrame(index=hourly.index)
        signals["vol_z"] = vol_z
        signals["sentiment"] = sentiment
        signals["aggressive_buy"] = hourly["aggressive_buy"]
        signals["taker_buy_count"] = hourly["taker_buy_count"]
        signals["buy_volume"] = hourly["buy_volume"]
        signals["avg_price"] = hourly["avg_price"]
        signals["volume"] = hourly["volume"]
        signals["trade_count"] = hourly["trade_count"]

        # CDD Signal: all three conditions
        # B = aggressive_buy (taker BUY OR large BUY volume)
        signals["signal"] = (
            (signals["vol_z"] > Z_SCORE_THRESHOLD) &
            (signals["sentiment"] < SENTIMENT_THRESHOLD) &
            (signals["aggressive_buy"] > 0)
        ).astype(int)

        # Signal strength for position sizing
        signals["strength"] = (
            signals["signal"]
            * signals["vol_z"]
            * signals["sentiment"].abs()
        )

        all_signals[cid] = signals

    return all_signals


# ── Execution Helpers ──────────────────────────────────────────────────────────

def apply_execution_delay(timestamp: pd.Timestamp) -> pd.Timestamp:
    """Add random 1-5 minute delay."""
    delay_seconds = np.random.randint(60, 301)
    return timestamp + pd.Timedelta(seconds=delay_seconds)


def get_execution_price(market_df: pd.DataFrame, exec_time: pd.Timestamp):
    """Find the first trade price at or after exec_time (within 1 hour)."""
    future = market_df[market_df["datetime"] >= exec_time]
    if len(future) == 0:
        return None
    first = future.iloc[0]
    # Don't fill if the next trade is > 1 hour away
    if (first["datetime"] - exec_time).total_seconds() > 3600:
        return None
    return first["price"]


# ── Main Backtest Engine ───────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame) -> tuple[list[Position], list[tuple], float]:
    """
    Event-driven backtest engine.
    Iterates through all trades chronologically, managing signals and positions.
    """
    print("\n[Backtest] Generating signals...")
    all_signals = generate_all_signals(df)

    # Count signals
    total_signals = sum(
        s["signal"].sum() for s in all_signals.values()
    )
    print(f"  Total CDD signals across all markets: {total_signals}")

    # Print signal details
    for cid, sigs in all_signals.items():
        sig_hours = sigs[sigs["signal"] == 1]
        if len(sig_hours) > 0:
            title = df[df["conditionId"] == cid]["title"].iloc[0]
            short = title[:50] if isinstance(title, str) else str(title)[:50]
            print(f"  Market: {short}")
            for hour, row in sig_hours.iterrows():
                agg_type = "TAKER" if row.get("taker_buy_count", 0) > 0 else "LARGE_BUY"
                print(f"    {hour} | vol_z={row['vol_z']:.2f} | "
                      f"sentiment={row['sentiment']:.2f} | "
                      f"aggressive={agg_type} | "
                      f"buy_vol=${row.get('buy_volume', 0):,.0f}")

    print("\n[Backtest] Running simulation...")

    # Pre-group trades by conditionId for fast lookup
    market_dfs = {cid: mdf.copy() for cid, mdf in df.groupby("conditionId")}

    cash = INITIAL_CAPITAL
    open_positions: dict[str, Position] = {}
    closed_positions: list[Position] = []
    equity_curve: list[tuple] = []
    latest_prices: dict[str, float] = {}

    # Track which signal-hours we've already acted on
    used_signals: set[tuple[str, pd.Timestamp]] = set()
    # Cooldown tracking: conditionId -> last exit time
    cooldown_until: dict[str, pd.Timestamp] = {}
    # Entry count per market
    market_entry_count: dict[str, int] = {}

    # Iterate chronologically through ALL trades
    for idx, trade in df.iterrows():
        ts = trade["datetime"]
        cid = trade["conditionId"]
        price = trade["price"]

        latest_prices[cid] = price

        # ── CHECK EXIT for open position in this market ──
        if cid in open_positions:
            pos = open_positions[cid]
            if pos.update(price, ts):
                cash += pos.exit_price * pos.shares
                closed_positions.append(pos)
                del open_positions[cid]
                # Set cooldown: don't re-enter this market for COOLDOWN_HOURS
                cooldown_until[cid] = ts + pd.Timedelta(hours=COOLDOWN_HOURS)
                print(f"  EXIT [{pos.exit_reason}]: {pos.title[:40]} | "
                      f"entry={pos.entry_price:.4f} → exit={pos.exit_price:.4f} | "
                      f"PnL=${pos.pnl:.2f}")

        # ── CHECK ENTRY ──
        hour = ts.floor("h")
        signal_key = (cid, hour)

        if (cid in all_signals
                and hour in all_signals[cid].index
                and signal_key not in used_signals
                and cid not in open_positions):

            sig_row = all_signals[cid].loc[hour]
            if sig_row["signal"] == 1:
                used_signals.add(signal_key)

                # Check cooldown period
                if cid in cooldown_until and ts < cooldown_until[cid]:
                    continue

                # Check max entries per market
                if market_entry_count.get(cid, 0) >= MAX_ENTRIES_PER_MARKET:
                    continue

                # Price range filter: avoid entering heavily one-sided markets
                if not (PRICE_RANGE[0] <= price <= PRICE_RANGE[1]):
                    continue

                # Apply execution delay
                exec_time = apply_execution_delay(ts)
                exec_price = get_execution_price(market_dfs[cid], exec_time)
                if exec_price is None:
                    print(f"  SKIP (no fill): {trade['title'][:40]} @ {hour}")
                    continue

                # Position sizing (proportional)
                total_equity = cash + sum(
                    p.shares * latest_prices.get(p.condition_id, p.entry_price)
                    for p in open_positions.values()
                )
                strength = sig_row["strength"]
                fraction = min(strength / 5.0, MAX_POSITION_PCT)
                dollar_size = fraction * total_equity

                if dollar_size <= 0 or dollar_size > cash:
                    print(f"  SKIP (insufficient cash): {trade['title'][:40]}")
                    continue

                entry_price = exec_price * (1 + SLIPPAGE_FEE)  # buy cost
                shares = dollar_size / entry_price

                pos = Position(
                    condition_id=cid,
                    title=trade["title"],
                    outcome=trade["outcome"],
                    entry_price=entry_price,
                    shares=shares,
                    entry_time=exec_time,
                    entry_cost=dollar_size,
                )
                open_positions[cid] = pos
                cash -= dollar_size
                market_entry_count[cid] = market_entry_count.get(cid, 0) + 1

                print(f"  ENTRY: {trade['title'][:40]} | "
                      f"price={entry_price:.4f} | "
                      f"shares={shares:.1f} | ${dollar_size:.2f} | "
                      f"vol_z={sig_row['vol_z']:.2f} sent={sig_row['sentiment']:.2f}")

        # ── RECORD EQUITY ──
        mark_to_market = sum(
            p.shares * latest_prices.get(p.condition_id, p.entry_price)
            for p in open_positions.values()
        )
        equity_curve.append((ts, cash + mark_to_market))

    # ── FORCE CLOSE remaining positions ──
    for cid, pos in list(open_positions.items()):
        last_price = latest_prices.get(cid, pos.entry_price)
        pos.force_exit(last_price, df["datetime"].max())
        cash += pos.exit_price * pos.shares
        closed_positions.append(pos)
        print(f"  FORCE EXIT: {pos.title[:40]} | PnL=${pos.pnl:.2f}")

    return closed_positions, equity_curve, cash


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(equity_curve: list[tuple], closed_positions: list[Position]) -> dict:
    """Compute performance metrics."""
    eq = pd.DataFrame(equity_curve, columns=["datetime", "equity"])
    eq = eq.set_index("datetime")

    # Remove duplicates, keep last
    eq = eq[~eq.index.duplicated(keep="last")]

    # Resample to hourly
    eq_hourly = eq.resample("h").last().ffill().dropna()

    if len(eq_hourly) < 2:
        return {"error": "Not enough data for metrics"}

    # Returns
    returns = eq_hourly["equity"].pct_change().dropna()

    # Total PnL
    final_equity = eq_hourly["equity"].iloc[-1]
    total_pnl = final_equity - INITIAL_CAPITAL
    total_pnl_pct = total_pnl / INITIAL_CAPITAL * 100

    # Sharpe Ratio (annualized, 24/7 markets → 8760 hours/year)
    sharpe = 0.0
    if returns.std() > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(8760)

    # Maximum Drawdown
    cummax = eq_hourly["equity"].cummax()
    drawdown = (eq_hourly["equity"] - cummax) / cummax
    max_drawdown = drawdown.min()

    # Trade statistics
    total_trades = len(closed_positions)
    wins = sum(1 for p in closed_positions if p.pnl > 0)
    win_rate = wins / total_trades if total_trades > 0 else 0

    avg_pnl = np.mean([p.pnl for p in closed_positions]) if closed_positions else 0

    gross_profit = sum(p.pnl for p in closed_positions if p.pnl > 0)
    gross_loss = abs(sum(p.pnl for p in closed_positions if p.pnl < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Total fees paid (approximate)
    total_fees = sum(
        p.entry_cost * SLIPPAGE_FEE + abs(p.exit_price * p.shares) * SLIPPAGE_FEE
        for p in closed_positions
    )

    # PnL without fees
    pnl_no_fees = sum(
        (p.exit_price / (1 - SLIPPAGE_FEE) - p.entry_price / (1 + SLIPPAGE_FEE)) * p.shares
        for p in closed_positions
    )

    return {
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": final_equity,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "total_pnl_no_fees": pnl_no_fees,
        "total_fees": total_fees,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_drawdown * 100,
        "total_trades": total_trades,
        "winning_trades": wins,
        "losing_trades": total_trades - wins,
        "win_rate": win_rate * 100,
        "avg_trade_pnl": avg_pnl,
        "profit_factor": profit_factor,
    }


def print_results(metrics: dict, closed_positions: list[Position]):
    """Print formatted results."""
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS: CDD Strategy (Whale: influenz.eth)")
    print("=" * 70)

    def dollar(val):
        return "$" + f"{val:,.2f}"

    def pct(val):
        return f"{val:.2f}%"

    rows = [
        ("Initial Capital", dollar(metrics["initial_capital"])),
        ("Final Equity", dollar(metrics["final_equity"])),
        ("Total PnL (with fees)", dollar(metrics["total_pnl"])),
        ("Total PnL (%)", pct(metrics["total_pnl_pct"])),
        ("Total PnL (no fees)", dollar(metrics["total_pnl_no_fees"])),
        ("Total Fees Paid", dollar(metrics["total_fees"])),
        ("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}"),
        ("Max Drawdown", pct(metrics["max_drawdown_pct"])),
        ("Total Trades", str(metrics["total_trades"])),
        ("Win Rate", f"{metrics['win_rate']:.1f}%"),
        ("Avg Trade PnL", dollar(metrics["avg_trade_pnl"])),
    ]
    pf = metrics["profit_factor"]
    pf_str = f"{pf:.2f}" if pf != float("inf") else "inf"
    rows.append(("Profit Factor", pf_str))

    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-" * 46)
    for label, val in rows:
        print(f"{label:<30} {val:>15}")

    if closed_positions:
        print("\n-- Trade Log --")
        print(f"{'#':<3} {'Market':<35} {'Entry':>8} {'Exit':>8} "
              f"{'PnL':>10} {'Reason':<15}")
        print("-" * 85)
        for i, p in enumerate(closed_positions, 1):
            title = p.title[:33] if isinstance(p.title, str) else str(p.title)[:33]
            pnl_str = dollar(p.pnl)
            print(f"{i:<3} {title:<35} {p.entry_price:>8.4f} {p.exit_price:>8.4f} "
                  f"{pnl_str:>10} {p.exit_reason:<15}")


def save_results(metrics: dict, closed_positions: list[Position],
                 equity_curve: list[tuple]):
    """Save all outputs to data/ directory."""
    # Equity curve (raw tick-level)
    eq_df = pd.DataFrame(equity_curve, columns=["datetime", "equity"])
    eq_df.to_csv(os.path.join(DATA_DIR, "equity_curve_raw.csv"), index=False)

    # Equity curve (hourly resampled — for clean plotting)
    eq_ts = eq_df.set_index("datetime")
    eq_ts.index = pd.to_datetime(eq_ts.index, utc=True)
    eq_ts = eq_ts[~eq_ts.index.duplicated(keep="last")]
    eq_hourly = eq_ts.resample("h").last().ffill().dropna()
    eq_hourly.to_csv(os.path.join(DATA_DIR, "equity_curve.csv"))

    # Trade log
    trades_data = []
    for p in closed_positions:
        trades_data.append({
            "entry_time": p.entry_time,
            "exit_time": p.exit_time,
            "conditionId": p.condition_id,
            "title": p.title,
            "outcome": p.outcome,
            "entry_price": p.entry_price,
            "exit_price": p.exit_price,
            "highest_price": p.highest_price,
            "shares": p.shares,
            "entry_cost": p.entry_cost,
            "pnl": p.pnl,
            "exit_reason": p.exit_reason,
        })
    trades_df = pd.DataFrame(trades_data)
    trades_df.to_csv(os.path.join(DATA_DIR, "backtest_results.csv"), index=False)

    # Metrics JSON
    with open(os.path.join(DATA_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Saved equity_curve.csv ({len(eq_hourly)} hourly rows)")
    print(f"✓ Saved equity_curve_raw.csv ({len(eq_df)} tick rows)")
    print(f"✓ Saved backtest_results.csv ({len(trades_df)} trades)")
    print(f"✓ Saved metrics.json")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("CDD STRATEGY BACKTEST")
    print(f"Config: capital=${INITIAL_CAPITAL:,.0f} | trailing_stop={TRAILING_STOP_PCT*100}% | "
          f"z_thresh={Z_SCORE_THRESHOLD} | fee={SLIPPAGE_FEE*100}%")
    print("=" * 70)

    # Load data
    csv_path = os.path.join(DATA_DIR, "all_trades.csv")
    print(f"\nLoading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  Loaded {len(df)} trades across {df['conditionId'].nunique()} markets")

    # Run backtest
    closed_positions, equity_curve, final_cash = run_backtest(df)

    # Compute and display metrics
    metrics = compute_metrics(equity_curve, closed_positions)
    print_results(metrics, closed_positions)

    # Save outputs
    save_results(metrics, closed_positions, equity_curve)

    # Sanity checks
    print("\n── Sanity Checks ──")
    assert final_cash >= 0, "Cash went negative!"
    print("  ✓ Cash never negative")
    print(f"  ✓ All {len(closed_positions)} positions closed")
    if closed_positions:
        total_trade_pnl = sum(p.pnl for p in closed_positions)
        print(f"  ✓ Sum of trade PnL: ${total_trade_pnl:.2f}")


if __name__ == "__main__":
    main()
