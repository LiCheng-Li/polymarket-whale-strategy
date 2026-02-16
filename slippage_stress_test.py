"""
slippage_stress_test.py - Slippage Sensitivity Analysis
========================================================
Run the CDD backtest at multiple slippage levels (0.1% ~ 0.5%)
to measure how execution cost impacts Sharpe, PnL, and other metrics.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# We'll patch backtest module's SLIPPAGE_FEE before each run
import backtest as bt

DATA_DIR = bt.DATA_DIR

SLIPPAGE_LEVELS = [0.001, 0.002, 0.003, 0.004, 0.005]  # 0.1% ~ 0.5%


def run_at_slippage(df: pd.DataFrame, slippage: float) -> dict:
    """Run backtest with a specific slippage level."""
    # Patch the module-level constant
    bt.SLIPPAGE_FEE = slippage
    np.random.seed(bt.SEED)  # Reset seed for reproducibility

    closed_positions, equity_curve, final_cash = bt.run_backtest(df)
    metrics = bt.compute_metrics(equity_curve, closed_positions)
    metrics["slippage_pct"] = slippage * 100
    return metrics


def main():
    # Load data
    csv_path = os.path.join(DATA_DIR, "all_trades.csv")
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  Loaded {len(df)} trades across {df['conditionId'].nunique()} markets\n")

    # Run at each slippage level
    results = []
    for slip in SLIPPAGE_LEVELS:
        print(f"\n{'='*70}")
        print(f"  SLIPPAGE = {slip*100:.1f}%")
        print(f"{'='*70}")
        metrics = run_at_slippage(df, slip)
        results.append(metrics)

    # Restore original
    bt.SLIPPAGE_FEE = 0.001

    # Summary table
    print("\n\n" + "=" * 80)
    print("SLIPPAGE STRESS TEST RESULTS")
    print("=" * 80)

    header = (
        f"{'Slippage':>10} | {'Total PnL':>12} | {'PnL %':>8} | "
        f"{'Sharpe':>8} | {'MDD':>8} | {'Trades':>7} | "
        f"{'Win Rate':>9} | {'PF':>6} | {'Fees':>10}"
    )
    print(header)
    print("-" * len(header))

    for m in results:
        print(
            f"{m['slippage_pct']:>9.1f}% | "
            f"${m['total_pnl']:>10,.2f} | "
            f"{m['total_pnl_pct']:>7.2f}% | "
            f"{m['sharpe_ratio']:>8.2f} | "
            f"{m['max_drawdown_pct']:>7.2f}% | "
            f"{m['total_trades']:>7} | "
            f"{m['win_rate']:>8.1f}% | "
            f"{m['profit_factor']:>5.2f} | "
            f"${m['total_fees']:>8,.2f}"
        )

    # Degradation analysis
    base = results[0]  # 0.1%
    worst = results[-1]  # 0.5%
    print(f"\n── 敏感度分析 ──")
    print(f"  Sharpe 衰退: {base['sharpe_ratio']:.2f} → {worst['sharpe_ratio']:.2f} "
          f"({(worst['sharpe_ratio']/base['sharpe_ratio']-1)*100:+.1f}%)")
    print(f"  PnL 衰退:   ${base['total_pnl']:,.2f} → ${worst['total_pnl']:,.2f} "
          f"({(worst['total_pnl']/base['total_pnl']-1)*100:+.1f}%)")
    print(f"  MDD 變化:    {base['max_drawdown_pct']:.2f}% → {worst['max_drawdown_pct']:.2f}%")
    print(f"  費用增幅:    ${base['total_fees']:,.2f} → ${worst['total_fees']:,.2f} "
          f"({worst['total_fees']/base['total_fees']:.1f}x)")

    if worst['sharpe_ratio'] / base['sharpe_ratio'] > 0.8:
        print(f"\n  ✓ 策略對滑點不敏感 — Sharpe 在 0.5% 滑點下僅衰退 "
              f"{(1-worst['sharpe_ratio']/base['sharpe_ratio'])*100:.1f}%")
        print(f"    生產環境執行速度要求：中等（5 分鐘內下單即可）")
    elif worst['sharpe_ratio'] / base['sharpe_ratio'] > 0.5:
        print(f"\n  ⚠ 策略對滑點中度敏感 — Sharpe 衰退 "
              f"{(1-worst['sharpe_ratio']/base['sharpe_ratio'])*100:.1f}%")
        print(f"    生產環境執行速度要求：較高（建議 1-2 分鐘內下單）")
    else:
        print(f"\n  ✗ 策略對滑點高度敏感 — Sharpe 衰退 "
              f"{(1-worst['sharpe_ratio']/base['sharpe_ratio'])*100:.1f}%")
        print(f"    生產環境執行速度要求：極高（需要亞秒級下單）")

    # Save results
    out_path = os.path.join(DATA_DIR, "slippage_stress_test.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ 結果已存至 {out_path}")


if __name__ == "__main__":
    main()
