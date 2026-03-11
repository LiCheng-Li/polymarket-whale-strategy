# Polymarket Certainty Arbitrage Strategy

A quantitative backtesting framework that reverse-engineers and simulates the trading behavior of **influenz.eth** — a high-frequency whale on [Polymarket](https://polymarket.com/) — implementing a **Certainty Premium Arbitrage** strategy.

## Strategy Overview

The core idea is simple: buy outcome tokens that are already near-certain to resolve YES (price ≥ 0.85–0.99), then hold until settlement at $1.00, capturing the remaining premium.

This is **not** a news-trading or prediction strategy. It is a systematic arbitrage that profits from the certainty discount — the gap between a near-certain outcome's market price and its $1.00 settlement value.

### How It Works

1. **Scan** — Every hour, scan all active Polymarket markets for tokens priced above a dynamic threshold
2. **Filter** — Apply category exposure limits to avoid concentration risk
3. **Size** — Use risk-parity (Bernoulli σ) position sizing so each position contributes equal risk
4. **Enter** — Buy the token with Kyle's λ slippage model applied
5. **Hold** — Wait for the market to approach settlement
6. **Exit** — Close when price ≥ 0.99 (NEAR_SETTLED), market settles (SETTLED), or 7-day time limit hit (TIME_EXIT)

### Key Quantitative Features (v2)

| Feature | Description |
|---------|-------------|
| **Risk Parity Sizing** | Position size = `(risk_budget × equity) / σ(p)` where `σ(p) = √(p(1-p))` — safer tokens get larger positions |
| **Dynamic Entry Threshold** | `threshold(T) = max(1.0 - k√T, 0.85)` — stricter near settlement, more flexible far out |
| **Category Exposure Limits** | Max 8 concurrent positions per category (crypto, sports, esports, social media, etc.) |
| **Kyle's Lambda Slippage** | Realistic slippage model with depth decay near price extremes |

## Project Structure

```
├── fetch_data.py                 # Fetch raw whale trades from Polymarket (GraphQL/Goldsky)
├── fetch_market_data.py          # Build market universe + hourly price snapshots (Gamma/CLOB API)
├── prepare_backtest_data.py      # Transform raw trades into backtest-ready format
├── certainty_arb_backtest.py     # Core backtest engine (625 lines)
├── influenz.md                   # Analysis of influenz.eth trading patterns
├── polymarket.md                 # Polymarket platform documentation
├── backtest_report.md            # Detailed backtest results report
└── data/
    ├── market_data.csv           # Hourly price snapshots (~22k rows, 752 markets)
    ├── raw_trades.csv            # On-chain trades for influenz.eth (Jan 2026)
    ├── raw_trades_backtest.csv   # Historical trade data for backtesting
    ├── certainty_arb_trades.csv  # Strategy trade log (entry/exit, PnL, category)
    ├── certainty_arb_equity.csv  # Hourly equity curve
    ├── certainty_arb_metrics.json# Performance summary
    ├── report.pdf                # Full backtest report
    └── *.png                     # Visualizations (dashboard, equity curve, comparisons)
```

## Backtest Results

**Period:** 2026-02-02 to 2026-02-16 (15 days)

| Metric | v1 (Baseline) | v2 (Conservative) |
|--------|--------------|-------------------|
| Final Equity | $10,895 (+8.9%) | $11,026 (+10.3%) |
| Sharpe Ratio | 7.88 | 15.85 |
| Max Drawdown | -3.84% | -2.43% |
| Total Trades | 64 | 115 |
| Win Rate | 60.9% | 71.3% |
| Profit Factor | 2.81 | 4.67 |
| Avg Hold Time | 50.5h | 55.8h |

### Exit Reason Breakdown (v2)

- **NEAR_SETTLED** (87): Exited when price ≥ 0.99
- **SETTLED** (15): Market officially settled at $1.00
- **TIME_EXIT** (13): Hit 7-day maximum hold limit

### Market Categories Traded (v2)

Crypto (42) · Social Media (35) · Other (18) · Sports NFL (10) · ESports LoL (6) · Sports Football (3) · ESports CS (1)

## Data Pipeline

```
1. fetch_data.py          → data/raw_trades.csv          (whale trade history)
2. fetch_market_data.py   → data/market_data.csv         (market universe + prices)
3. certainty_arb_backtest.py → data/certainty_arb_*.csv  (backtest results)
```

### Data Sources

- **Goldsky Subgraph** — On-chain Polymarket orderbook trades (GraphQL)
- **Gamma API** — Market metadata (titles, settlement dates, volumes)
- **CLOB API** — Historical price snapshots (hourly resolution)

## Configuration

Key parameters in `certainty_arb_backtest.py`:

```python
INITIAL_CAPITAL        = 10_000     # Starting capital (USD)
RISK_BUDGET_FRACTION   = 0.008      # 0.8% of equity per position risk
THRESHOLD_K            = 0.01157    # Entry threshold decay rate
THRESHOLD_FLOOR        = 0.85       # Minimum entry price
MAX_CONCURRENT_MARKETS = 50         # Max simultaneous positions
MAX_EXPOSURE_PER_CATEGORY = 8       # Max positions per category
STOP_LOSS_PRICE        = 0.75       # Stop-loss trigger price
MAX_HOLD_HOURS         = 168        # 7-day maximum hold period
```

## Target Wallet

- **Address:** `0xe8dd7741ccb12350957ec71e9ee332e0d1e6ec86` (influenz.eth)
- **Behavior:** ~284 trades/day, 33% executed within 1 second, fully automated
- **Edge:** Speed + volume on near-certain outcomes, not prediction skill
