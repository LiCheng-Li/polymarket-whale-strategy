"""
certainty_arb_backtest.py - Certainty Premium Arbitrage Backtest
================================================================
Strategy: Simulate influenz.eth's core strategy — buying near-certain
outcome tokens (price > 0.85) at a discount and holding to settlement
for $1.00 redemption.

Based on analysis in influenz.md:
- 78% of trades at price > 0.80, 69% at price > 0.90
- 97% of markets are single-direction only
- Average BUY price: 0.937, average position $100-$5,000
- Exit: settlement ($1.00), stop-loss, or time-based

Quantitative framework (SKILL.md alignment):
- Fix 1: Risk Parity position sizing (Sec. 8) — Bernoulli sigma
- Fix 2: Dynamic entry threshold with sqrt(T) decay (Sec. 3)
- Fix 3: Category-based factor exposure limits (Sec. 6 copula spirit)
- Fix 4: Kyle's Lambda dynamic slippage model (Sec. 9)

Data interface: reads a CSV with columns:
  timestamp, datetime, market_id, market_title, price, side, size_usd, is_settled, end_date
"""

import os
import json
import math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INITIAL_CAPITAL = 10_000.0
MAX_POSITION_PER_MARKET = 5000  # Max $5,000 per market
MIN_TRADE_SIZE = 100            # Minimum $100 per trade
MAX_CONCURRENT_MARKETS = 50     # Max simultaneous open positions
STOP_LOSS_PRICE = 0.75          # Exit if price drops below this
MAX_HOLD_HOURS = 168            # Force exit after 7 days
SEED = 42

# Fix 1: Risk Parity — each position's risk budget = 2% of equity
RISK_BUDGET_FRACTION = 0.008

# Fix 2: Dynamic entry threshold — threshold(T) = max(1.0 - k*sqrt(T_hours), FLOOR)
# Calibrated: T=168h → threshold=0.85 → k = 0.15 / sqrt(168) ≈ 0.01157
THRESHOLD_K = 0.01157
THRESHOLD_FLOOR = 0.85

# Fix 3: Category-based factor exposure limits
MAX_EXPOSURE_PER_CATEGORY = 8

CATEGORY_KEYWORDS = {
    "crypto": ["bitcoin", "btc", "ethereum", "eth", "solana", "crypto"],
    "esports_cs": ["counter-strike", "csgo", "pgl"],
    "esports_lol": ["lol", "league", "lcs", "lck", "lec"],
    "esports_other": ["dota", "valorant"],
    "sports_football": ["fc", "united", "city win", "madrid", "bundesliga", "serie a", "la liga"],
    "sports_nba": ["nba", "cavaliers", "nets", "wizards", "celtics", "lakers", "grizzlies", "bulls"],
    "sports_nfl": ["super bowl", "nfl"],
    "politics": ["election", "party", "congress", "senate", "government shutdown"],
    "social_media": ["elon musk", "tweet", "musk"],
    "entertainment": ["halftime", "bad bunny", "mrbeast", "travis scott"],
}

# Fix 4: Kyle's Lambda dynamic slippage
BASE_SLIPPAGE = 0.0005       # 0.05% base friction
SLIPPAGE_LAMBDA = 0.0005     # Kyle's lambda coefficient
DEPTH_AT_MIDPOINT = 50_000   # Notional depth USD at price=0.50
DEPTH_EXPONENT = 1.5         # Depth decay exponent as price → 1.0

np.random.seed(SEED)


# ── Helper Functions ─────────────────────────────────────────────────────────

def classify_market(title: str) -> str:
    """Classify a market into a risk factor category based on title keywords."""
    title_lower = title.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in title_lower:
                return category
    return "other"


def dynamic_entry_threshold(hours_to_settlement: float) -> float:
    """
    Compute dynamic entry price threshold based on time to settlement.
    threshold(T) = max(1.0 - k * sqrt(T_hours), FLOOR)

    Near settlement → threshold close to 1.0 (only buy very safe tokens).
    Far from settlement → threshold drops (allow more discount).
    """
    if hours_to_settlement <= 0:
        return 0.999  # About to settle — only near-certain
    threshold = 1.0 - THRESHOLD_K * math.sqrt(hours_to_settlement)
    return max(threshold, THRESHOLD_FLOOR)


def compute_slippage(price: float, size_usd: float) -> float:
    """
    Dynamic slippage model based on Kyle's Lambda (SKILL.md Sec. 9).

    Price-level x size dual-factor:
    - Depth decreases as price → 1.0 (thin order book near certainty)
    - Larger orders have more price impact
    """
    distance = max(1.0 - price, 0.001)
    depth = DEPTH_AT_MIDPOINT * (distance ** DEPTH_EXPONENT)
    slippage = BASE_SLIPPAGE + SLIPPAGE_LAMBDA * size_usd / depth
    return min(slippage, 0.05)  # Cap at 5%


# ── Position Tracking ─────────────────────────────────────────────────────────
@dataclass
class Position:
    market_id: str
    market_title: str
    entry_price: float
    shares: float
    entry_time: pd.Timestamp
    entry_cost: float
    category: str = ""
    exit_price: float = 0.0
    exit_time: pd.Timestamp = None
    pnl: float = 0.0
    exit_reason: str = ""

    def check_exit(self, current_price: float, current_time: pd.Timestamp,
                   is_settled: bool) -> bool:
        """Check exit conditions. Returns True if position should close."""
        # 1. Market settled → redeem at $1.00 (no slippage — on-chain redemption)
        if is_settled:
            self._close(1.0, current_time, "SETTLED", settled=True)
            return True

        # 2. Price >= 0.99 → treat as effectively settled
        if current_price >= 0.99:
            self._close(current_price, current_time, "NEAR_SETTLED")
            return True

        # 3. Stop-loss: price drops below threshold
        if current_price < STOP_LOSS_PRICE:
            self._close(current_price, current_time, "STOP_LOSS")
            return True

        # 4. Time-based exit: held too long
        hold_hours = (current_time - self.entry_time).total_seconds() / 3600
        if hold_hours >= MAX_HOLD_HOURS:
            self._close(current_price, current_time, "TIME_EXIT")
            return True

        return False

    def force_exit(self, price: float, time: pd.Timestamp):
        """Force close at end of backtest."""
        self._close(price, time, "END_OF_BACKTEST")

    def _close(self, price: float, time: pd.Timestamp, reason: str,
               settled: bool = False):
        if settled:
            # On-chain redemption at $1.00 — no order book slippage
            self.exit_price = price
        else:
            # Market sell — apply dynamic slippage
            notional = self.shares * price
            slippage = compute_slippage(price, notional)
            self.exit_price = price * (1 - slippage)
        self.exit_time = time
        self.pnl = (self.exit_price - self.entry_price) * self.shares
        self.exit_reason = reason


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_market_data(csv_path: str) -> pd.DataFrame:
    """
    Load market data from CSV.

    Expected columns:
        timestamp    : unix timestamp (int/float)
        datetime     : ISO datetime string
        market_id    : unique market identifier (str)
        market_title : human-readable market name (str)
        price        : current YES token price (0.0 - 1.0)
        side         : "BUY" or "SELL"
        size_usd     : trade size in USD (float)
        is_settled   : whether market has settled (bool/int, 0 or 1)
        end_date     : market settlement date (ISO string, optional)
    """
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    # Parse end_date with fallback for missing column
    if "end_date" in df.columns:
        df["end_date"] = pd.to_datetime(df["end_date"], utc=True, errors="coerce")
    else:
        df["end_date"] = pd.NaT
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ── Signal Generation ─────────────────────────────────────────────────────────

def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify BUY entry signals using dynamic threshold based on time to settlement.

    For each row, computes hours_to_settlement and the corresponding
    dynamic entry threshold. A signal fires only if price >= threshold.

    Adds columns:
        expected_return       : (1.0 - price) / price
        hours_to_settlement   : hours until market end_date
        entry_threshold       : dynamic threshold for this row
        signal                : 1 if entry candidate, 0 otherwise
    """
    df = df.copy()
    df["expected_return"] = (1.0 - df["price"]) / df["price"]

    # Compute hours to settlement
    df["hours_to_settlement"] = (
        (df["end_date"] - df["datetime"]).dt.total_seconds() / 3600
    )
    # Fallback: if end_date is NaT, use MAX_HOLD_HOURS (conservative)
    df["hours_to_settlement"] = df["hours_to_settlement"].fillna(MAX_HOLD_HOURS)
    df["hours_to_settlement"] = df["hours_to_settlement"].clip(lower=0)

    # Dynamic entry threshold per row
    df["entry_threshold"] = df["hours_to_settlement"].apply(dynamic_entry_threshold)

    df["signal"] = (
        (df["price"] >= df["entry_threshold"]) &
        (df["side"] == "BUY") &
        (df["is_settled"] == 0)
    ).astype(int)
    return df


# ── Position Sizing ───────────────────────────────────────────────────────────

def compute_position_size(price: float, available_cash: float,
                          total_equity: float) -> float:
    """
    Risk Parity position sizing using Bernoulli standard deviation.

    For a binary outcome token at price p:
        sigma(p) = sqrt(p * (1 - p))

    Risk budget per position = RISK_BUDGET_FRACTION * total_equity.
    Dollar size = risk_budget / sigma(p).

    Effect: safer tokens (price closer to 1.0) get LARGER positions,
    because their sigma is lower → equal risk contribution per position.
    """
    sigma = math.sqrt(price * (1 - price))
    if sigma < 1e-6:
        return 0.0
    dollar_size = (RISK_BUDGET_FRACTION * total_equity) / sigma
    dollar_size = max(dollar_size, MIN_TRADE_SIZE)
    dollar_size = min(dollar_size, MAX_POSITION_PER_MARKET)
    dollar_size = min(dollar_size, available_cash)
    if dollar_size < MIN_TRADE_SIZE:
        return 0.0
    return dollar_size


# ── Main Backtest Engine ──────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame) -> tuple[list[Position], list[tuple], float]:
    """
    Event-driven backtest engine for Certainty Premium Arbitrage.

    Iterates through all trades chronologically:
    - Checks exits for open positions
    - Checks entries for new signals (with category exposure limits)
    - Records equity curve
    """
    df = generate_signals(df)

    total_signals = df["signal"].sum()
    n_markets = df["market_id"].nunique()
    print(f"\n[Backtest] {len(df)} rows, {n_markets} markets, "
          f"{total_signals} entry candidates")

    cash = INITIAL_CAPITAL
    open_positions: dict[str, Position] = {}  # market_id -> Position
    closed_positions: list[Position] = []
    equity_curve: list[tuple] = []
    latest_prices: dict[str, float] = {}
    entered_markets: set[str] = set()  # track all markets ever entered (single-direction)
    category_exposure: dict[str, int] = {}  # Fix 3: category -> count of open positions

    for _, row in df.iterrows():
        ts = row["datetime"]
        mid = row["market_id"]
        price = row["price"]
        is_settled = bool(row["is_settled"])

        latest_prices[mid] = price

        # ── CHECK EXIT for open position ──
        if mid in open_positions:
            pos = open_positions[mid]
            if pos.check_exit(price, ts, is_settled):
                cash += pos.exit_price * pos.shares
                closed_positions.append(pos)
                # Decrement category exposure
                if pos.category in category_exposure:
                    category_exposure[pos.category] = max(
                        0, category_exposure[pos.category] - 1
                    )
                del open_positions[mid]
                print(f"  EXIT [{pos.exit_reason}]: {pos.market_title[:45]} | "
                      f"entry={pos.entry_price:.4f} exit={pos.exit_price:.4f} | "
                      f"PnL=${pos.pnl:+.2f}")

        # ── CHECK ENTRY ──
        if (row["signal"] == 1
                and mid not in open_positions
                and mid not in entered_markets  # 97% single-direction
                and len(open_positions) < MAX_CONCURRENT_MARKETS):

            # Fix 3: Check category exposure limit
            category = classify_market(row["market_title"])
            if category_exposure.get(category, 0) >= MAX_EXPOSURE_PER_CATEGORY:
                continue

            total_equity = cash + sum(
                p.shares * latest_prices.get(p.market_id, p.entry_price)
                for p in open_positions.values()
            )

            dollar_size = compute_position_size(price, cash, total_equity)
            if dollar_size <= 0:
                continue

            # Fix 4: Dynamic slippage on entry
            entry_slippage = compute_slippage(price, dollar_size)
            entry_price = price * (1 + entry_slippage)

            # Skip if slippage pushes entry above $1.00 — guaranteed loss
            if entry_price >= 1.0:
                continue

            shares = dollar_size / entry_price

            pos = Position(
                market_id=mid,
                market_title=row["market_title"],
                entry_price=entry_price,
                shares=shares,
                entry_time=ts,
                entry_cost=dollar_size,
                category=category,
            )
            open_positions[mid] = pos
            entered_markets.add(mid)
            cash -= dollar_size

            # Increment category exposure
            category_exposure[category] = category_exposure.get(category, 0) + 1

            exp_ret = (1.0 - entry_price) / entry_price * 100
            print(f"  ENTRY: {row['market_title'][:45]} | "
                  f"price={entry_price:.4f} | "
                  f"${dollar_size:.0f} | exp_ret={exp_ret:.1f}% | "
                  f"cat={category} slip={entry_slippage:.4f}")

        # ── RECORD EQUITY ──
        mark_to_market = sum(
            p.shares * latest_prices.get(p.market_id, p.entry_price)
            for p in open_positions.values()
        )
        equity_curve.append((ts, cash + mark_to_market))

    # ── FORCE CLOSE remaining positions ──
    for mid, pos in list(open_positions.items()):
        last_price = latest_prices.get(mid, pos.entry_price)
        pos.force_exit(last_price, df["datetime"].max())
        cash += pos.exit_price * pos.shares
        closed_positions.append(pos)
        if pos.category in category_exposure:
            category_exposure[pos.category] = max(
                0, category_exposure[pos.category] - 1
            )
        print(f"  FORCE EXIT: {pos.market_title[:45]} | PnL=${pos.pnl:+.2f}")

    return closed_positions, equity_curve, cash


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(equity_curve: list[tuple],
                    closed_positions: list[Position]) -> dict:
    """Compute performance metrics."""
    eq = pd.DataFrame(equity_curve, columns=["datetime", "equity"])
    eq = eq.set_index("datetime")
    eq = eq[~eq.index.duplicated(keep="last")]

    # Resample to hourly
    eq_hourly = eq.resample("h").last().ffill().dropna()

    if len(eq_hourly) < 2:
        return {"error": "Not enough data for metrics"}

    returns = eq_hourly["equity"].pct_change().dropna()
    final_equity = eq_hourly["equity"].iloc[-1]
    total_pnl = final_equity - INITIAL_CAPITAL
    total_pnl_pct = total_pnl / INITIAL_CAPITAL * 100

    # Sharpe (annualized, 24/7 → 8760 hours/year)
    sharpe = 0.0
    if returns.std() > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(8760)

    # Max Drawdown
    cummax = eq_hourly["equity"].cummax()
    drawdown = (eq_hourly["equity"] - cummax) / cummax
    max_drawdown = drawdown.min()

    # Trade stats
    total_trades = len(closed_positions)
    wins = sum(1 for p in closed_positions if p.pnl > 0)
    win_rate = wins / total_trades if total_trades > 0 else 0

    avg_pnl = np.mean([p.pnl for p in closed_positions]) if closed_positions else 0
    avg_hold_hours = (
        np.mean([(p.exit_time - p.entry_time).total_seconds() / 3600
                 for p in closed_positions if p.exit_time is not None])
        if closed_positions else 0
    )

    gross_profit = sum(p.pnl for p in closed_positions if p.pnl > 0)
    gross_loss = abs(sum(p.pnl for p in closed_positions if p.pnl < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Exit reason breakdown
    exit_reasons = {}
    for p in closed_positions:
        exit_reasons[p.exit_reason] = exit_reasons.get(p.exit_reason, 0) + 1

    # Category breakdown
    category_counts = {}
    for p in closed_positions:
        cat = p.category if p.category else "other"
        category_counts[cat] = category_counts.get(cat, 0) + 1

    return {
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": final_equity,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_drawdown * 100,
        "total_trades": total_trades,
        "winning_trades": wins,
        "losing_trades": total_trades - wins,
        "win_rate": win_rate * 100,
        "avg_trade_pnl": avg_pnl,
        "avg_hold_hours": avg_hold_hours,
        "profit_factor": profit_factor,
        "exit_reasons": exit_reasons,
        "category_breakdown": category_counts,
    }


def print_results(metrics: dict, closed_positions: list[Position]):
    """Print formatted results."""
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS: Certainty Premium Arbitrage (influenz.eth)")
    print("=" * 70)

    def dollar(val):
        return f"${val:,.2f}"

    def pct(val):
        return f"{val:.2f}%"

    rows = [
        ("Initial Capital", dollar(metrics["initial_capital"])),
        ("Final Equity", dollar(metrics["final_equity"])),
        ("Total PnL", dollar(metrics["total_pnl"])),
        ("Total PnL (%)", pct(metrics["total_pnl_pct"])),
        ("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}"),
        ("Max Drawdown", pct(metrics["max_drawdown_pct"])),
        ("Total Trades", str(metrics["total_trades"])),
        ("Win Rate", f"{metrics['win_rate']:.1f}%"),
        ("Avg Trade PnL", dollar(metrics["avg_trade_pnl"])),
        ("Avg Hold (hours)", f"{metrics['avg_hold_hours']:.1f}"),
    ]
    pf = metrics["profit_factor"]
    rows.append(("Profit Factor", f"{pf:.2f}" if pf != float("inf") else "inf"))

    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-" * 46)
    for label, val in rows:
        print(f"{label:<30} {val:>15}")

    # Exit reason breakdown
    if metrics.get("exit_reasons"):
        print("\n-- Exit Reasons --")
        for reason, count in sorted(metrics["exit_reasons"].items(),
                                    key=lambda x: -x[1]):
            print(f"  {reason:<20} {count:>5}")

    # Category breakdown
    if metrics.get("category_breakdown"):
        print("\n-- Category Breakdown --")
        for cat, count in sorted(metrics["category_breakdown"].items(),
                                 key=lambda x: -x[1]):
            print(f"  {cat:<20} {count:>5}")

    # Trade log
    if closed_positions:
        print(f"\n-- Trade Log (top 20 of {len(closed_positions)}) --")
        print(f"{'#':<3} {'Market':<40} {'Entry':>7} {'Exit':>7} "
              f"{'PnL':>10} {'Reason':<15}")
        print("-" * 85)
        for i, p in enumerate(closed_positions[:20], 1):
            title = (p.market_title[:38]
                     if isinstance(p.market_title, str)
                     else str(p.market_title)[:38])
            print(f"{i:<3} {title:<40} {p.entry_price:>7.4f} "
                  f"{p.exit_price:>7.4f} {dollar(p.pnl):>10} "
                  f"{p.exit_reason:<15}")
        if len(closed_positions) > 20:
            print(f"  ... and {len(closed_positions) - 20} more trades")


def save_results(metrics: dict, closed_positions: list[Position],
                 equity_curve: list[tuple]):
    """Save outputs to data/ directory."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # Equity curve CSV
    eq_df = pd.DataFrame(equity_curve, columns=["datetime", "equity"])
    eq_path = os.path.join(DATA_DIR, "certainty_arb_equity.csv")
    eq_ts = eq_df.set_index("datetime")
    eq_ts = eq_ts[~eq_ts.index.duplicated(keep="last")]
    eq_hourly = eq_ts.resample("h").last().ffill().dropna()
    eq_hourly.to_csv(eq_path)

    # Trade log CSV
    trades_data = []
    for p in closed_positions:
        trades_data.append({
            "entry_time": p.entry_time,
            "exit_time": p.exit_time,
            "market_id": p.market_id,
            "market_title": p.market_title,
            "entry_price": p.entry_price,
            "exit_price": p.exit_price,
            "shares": p.shares,
            "entry_cost": p.entry_cost,
            "pnl": p.pnl,
            "exit_reason": p.exit_reason,
            "category": p.category,
        })
    trades_df = pd.DataFrame(trades_data)
    trades_path = os.path.join(DATA_DIR, "certainty_arb_trades.csv")
    trades_df.to_csv(trades_path, index=False)

    # Metrics JSON
    metrics_path = os.path.join(DATA_DIR, "certainty_arb_metrics.json")
    # Convert non-serializable values
    metrics_out = {k: v for k, v in metrics.items()}
    pf = metrics_out.get("profit_factor")
    if pf == float("inf"):
        metrics_out["profit_factor"] = "inf"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)

    print(f"\nSaved: {eq_path} ({len(eq_hourly)} hourly rows)")
    print(f"Saved: {trades_path} ({len(trades_df)} trades)")
    print(f"Saved: {metrics_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("CERTAINTY PREMIUM ARBITRAGE BACKTEST (v2 — Quant Framework)")
    print(f"Config: capital=${INITIAL_CAPITAL:,.0f} | "
          f"risk_budget={RISK_BUDGET_FRACTION*100}% | "
          f"threshold_floor={THRESHOLD_FLOOR} | "
          f"stop_loss={STOP_LOSS_PRICE} | "
          f"max_hold={MAX_HOLD_HOURS}h")
    print(f"Slippage: base={BASE_SLIPPAGE*100}% | "
          f"lambda={SLIPPAGE_LAMBDA} | "
          f"depth_mid=${DEPTH_AT_MIDPOINT:,} | "
          f"exp={DEPTH_EXPONENT}")
    print(f"Category limit: {MAX_EXPOSURE_PER_CATEGORY} per category")
    print("=" * 70)

    csv_path = os.path.join(DATA_DIR, "market_data.csv")
    print(f"\nLoading data from {csv_path} ...")
    df = load_market_data(csv_path)
    print(f"  Loaded {len(df)} rows across {df['market_id'].nunique()} markets")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    has_end_date = df["end_date"].notna().sum()
    print(f"  Rows with end_date: {has_end_date}/{len(df)}")

    # Run backtest
    closed_positions, equity_curve, final_cash = run_backtest(df)

    # Metrics
    metrics = compute_metrics(equity_curve, closed_positions)
    print_results(metrics, closed_positions)

    # Save
    save_results(metrics, closed_positions, equity_curve)

    # Sanity checks
    print("\n-- Sanity Checks --")
    assert final_cash >= 0, "Cash went negative!"
    print(f"  Cash >= 0: OK (${final_cash:,.2f})")
    print(f"  All {len(closed_positions)} positions closed: OK")
    if closed_positions:
        total_trade_pnl = sum(p.pnl for p in closed_positions)
        print(f"  Sum of trade PnL: ${total_trade_pnl:,.2f}")


if __name__ == "__main__":
    main()
