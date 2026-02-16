"""
plot.py - CDD Strategy Visualization & Metrics Report
======================================================
Generates:
  1. Equity Curve (hourly resampled for clean rendering)
  2. Cumulative PnL + Drawdown
  3. Position Timeline (Entry/Exit chart)
  4. Signal Components per top market (Price, Vol Z-Score, Sentiment)
  5. Metrics Summary Table
  6. Combined Dashboard

Reads from data/ directory (output of backtest.py).
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INITIAL_CAPITAL = 10_000.0
import backtest as bt_module
Z_THRESHOLD = bt_module.Z_SCORE_THRESHOLD  # Read from backtest.py to stay in sync

# Style
plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

COLORS = {
    "equity": "#2196F3",
    "profit": "#4CAF50",
    "loss": "#F44336",
    "neutral": "#9E9E9E",
    "volume": "#FF9800",
    "sentiment_neg": "#F44336",
    "sentiment_pos": "#4CAF50",
    "signal": "#E91E63",
    "entry": "#4CAF50",
    "exit": "#F44336",
}


def load_data():
    """Load all backtest output data."""
    # Hourly-resampled equity curve (index is datetime)
    eq = pd.read_csv(os.path.join(DATA_DIR, "equity_curve.csv"), index_col=0)
    eq.index = pd.to_datetime(eq.index, utc=True)
    eq = eq.reset_index()
    eq.columns = ["datetime", "equity"]

    results = pd.read_csv(os.path.join(DATA_DIR, "backtest_results.csv"))
    if not results.empty:
        results["entry_time"] = pd.to_datetime(results["entry_time"], utc=True)
        results["exit_time"] = pd.to_datetime(results["exit_time"], utc=True)

    with open(os.path.join(DATA_DIR, "metrics.json")) as f:
        metrics = json.load(f)

    trades = pd.read_csv(os.path.join(DATA_DIR, "all_trades.csv"))
    trades["datetime"] = pd.to_datetime(trades["datetime"], utc=True)

    return eq, results, metrics, trades


def plot_equity_curve(eq: pd.DataFrame):
    """Chart 1: Portfolio Equity Curve (hourly)."""
    fig, ax = plt.subplots(figsize=(14, 5))

    # Deduplicate and sort to avoid rendering artifacts
    eq_clean = eq.drop_duplicates(subset=["datetime"]).sort_values("datetime")

    ax.plot(eq_clean["datetime"], eq_clean["equity"], color=COLORS["equity"],
            linewidth=1.8, label="Portfolio Equity", zorder=3)
    ax.axhline(y=INITIAL_CAPITAL, color=COLORS["neutral"], linestyle="--",
               alpha=0.6, linewidth=0.8, label="Initial Capital")

    ax.fill_between(eq_clean["datetime"], INITIAL_CAPITAL, eq_clean["equity"],
                    where=eq_clean["equity"] >= INITIAL_CAPITAL,
                    alpha=0.12, color=COLORS["profit"], interpolate=True)
    ax.fill_between(eq_clean["datetime"], INITIAL_CAPITAL, eq_clean["equity"],
                    where=eq_clean["equity"] < INITIAL_CAPITAL,
                    alpha=0.12, color=COLORS["loss"], interpolate=True)

    ax.set_title("CDD Strategy - Equity Curve (Whale: influenz.eth)", fontweight="bold")
    ax.set_ylabel("Portfolio Value (USDC)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator())

    fig.tight_layout()
    path = os.path.join(DATA_DIR, "equity_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def plot_pnl_drawdown(eq: pd.DataFrame):
    """Chart 2: Cumulative PnL + Drawdown."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
    )

    eq_clean = eq.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    pnl = eq_clean["equity"] - INITIAL_CAPITAL
    ax1.plot(eq_clean["datetime"], pnl, color=COLORS["profit"], linewidth=1.8)
    ax1.fill_between(eq_clean["datetime"], 0, pnl,
                     where=pnl >= 0, alpha=0.15, color=COLORS["profit"], interpolate=True)
    ax1.fill_between(eq_clean["datetime"], 0, pnl,
                     where=pnl < 0, alpha=0.15, color=COLORS["loss"], interpolate=True)
    ax1.axhline(y=0, color="black", linewidth=0.5)
    ax1.set_ylabel("Cumulative PnL (USDC)")
    ax1.set_title("Cumulative PnL & Drawdown", fontweight="bold")

    cummax = eq_clean["equity"].cummax()
    dd_pct = (eq_clean["equity"] - cummax) / cummax * 100
    ax2.fill_between(eq_clean["datetime"], 0, dd_pct,
                     color=COLORS["loss"], alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax2.xaxis.set_major_locator(mdates.DayLocator())

    fig.tight_layout()
    path = os.path.join(DATA_DIR, "pnl_drawdown.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def plot_position_timeline(results: pd.DataFrame):
    """Chart 3: Position Timeline (horizontal bars from entry to exit)."""
    if results.empty:
        print("  Skipped position_timeline.png (no trades)")
        return

    n = len(results)
    fig, ax = plt.subplots(figsize=(14, max(3, n * 0.8 + 1)))

    for i, (_, row) in enumerate(results.iterrows()):
        duration_h = (row["exit_time"] - row["entry_time"]).total_seconds() / 3600
        duration_h = max(duration_h, 2)  # minimum visibility
        color = COLORS["profit"] if row["pnl"] > 0 else COLORS["loss"]

        ax.barh(i, duration_h / 24, left=mdates.date2num(row["entry_time"]),
                height=0.5, color=color, alpha=0.7, edgecolor="white",
                linewidth=0.5)

        title = row["title"][:35] if isinstance(row["title"], str) else str(row["title"])[:35]
        pnl_str = f"${row['pnl']:.2f}"
        reason = row.get("exit_reason", "")
        label = f" {title} ({pnl_str}) [{reason}]"
        ax.text(mdates.date2num(row["entry_time"]), i, label,
                va="center", fontsize=7.5,
                fontweight="bold" if row["pnl"] > 0 else "normal")

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"Trade {i+1}" for i in range(n)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    ax.set_title("Trade Positions Timeline", fontweight="bold")
    ax.set_xlabel("Date")
    ax.invert_yaxis()

    fig.tight_layout()
    path = os.path.join(DATA_DIR, "position_timeline.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def plot_signal_components(trades: pd.DataFrame, results: pd.DataFrame):
    """
    Chart 4: Per-market signal component visualization.
    For top 3 markets by trade count, show Price + Entries/Exits, Vol Z-Score, Sentiment.
    X-axis clipped to actual trading range (no dangling markers).
    """
    import backtest as bt

    trades_copy = trades.copy()
    trades_copy["is_taker_buy"] = (
        (trades_copy["is_taker"] == 1) & (trades_copy["side"] == "BUY")
    ).astype(int)
    trades_copy["buy_usdc"] = trades_copy["usdcSize"].where(
        trades_copy["side"] == "BUY", 0
    )

    market_counts = trades_copy.groupby("conditionId")["timestamp"].count()
    top_markets = market_counts.nlargest(3).index.tolist()

    np.random.seed(42)
    all_signals = bt.generate_all_signals(trades_copy)

    for cid in top_markets:
        if cid not in all_signals:
            continue

        mdf = trades_copy[trades_copy["conditionId"] == cid].copy()
        sigs = all_signals[cid]
        title = mdf["title"].iloc[0]
        slug = mdf["slug"].iloc[0] if "slug" in mdf.columns else cid[:20]

        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(14, 10), sharex=True,
            gridspec_kw={"height_ratios": [3, 2, 2], "hspace": 0.08}
        )

        # ── Panel 1: Price with entry/exit markers ──
        mdf["hour"] = mdf["datetime"].dt.floor("h")
        hourly_price = mdf.groupby("hour")["price"].mean()

        ax1.plot(hourly_price.index, hourly_price.values,
                 color="#333333", linewidth=1.2, alpha=0.8, label="Avg Price")

        # Mark signal hours
        sig_hours = sigs[sigs["signal"] == 1]
        for sh in sig_hours.index:
            ax1.axvline(x=sh, color=COLORS["signal"], alpha=0.2, linewidth=0.8)

        # Mark entries and exits — clamp exit to price data range
        market_trades = results[results["conditionId"] == cid]
        price_data_end = hourly_price.index.max()
        for _, tr in market_trades.iterrows():
            ax1.scatter(tr["entry_time"], tr["entry_price"],
                        marker="^", color=COLORS["entry"], s=150, zorder=5,
                        edgecolor="white", linewidth=1.5, label="Entry")
            # Clamp exit time to price data range to avoid floating markers
            exit_t = min(tr["exit_time"], price_data_end)
            exit_p = tr["exit_price"]
            # If exit was clamped, use the last known price instead
            if tr["exit_time"] > price_data_end:
                exit_p = hourly_price.iloc[-1]
            ax1.scatter(exit_t, exit_p,
                        marker="v", color=COLORS["exit"], s=150, zorder=5,
                        edgecolor="white", linewidth=1.5, label="Exit")
            # Draw connecting line
            ax1.plot([tr["entry_time"], exit_t],
                     [tr["entry_price"], exit_p],
                     color=COLORS["neutral"], linewidth=0.8, linestyle=":",
                     alpha=0.5)

        short_title = title[:60] if isinstance(title, str) else str(title)[:60]
        ax1.set_title(f"CDD Signal Components - {short_title}", fontweight="bold")
        ax1.set_ylabel("Price")
        # Deduplicate legend
        handles, labels = ax1.get_legend_handles_labels()
        seen = set()
        unique = [(h, l) for h, l in zip(handles, labels) if l not in seen and not seen.add(l)]
        if unique:
            ax1.legend(*zip(*unique), loc="upper left", fontsize=8)

        # ── Panel 2: Volume Z-Score ──
        vol_z = sigs["vol_z"]
        bar_colors = [COLORS["signal"] if v > Z_THRESHOLD else COLORS["volume"]
                      for v in vol_z]
        ax2.bar(vol_z.index, vol_z.values, width=0.04, color=bar_colors, alpha=0.7)
        ax2.axhline(y=Z_THRESHOLD, color=COLORS["loss"], linestyle="--",
                     linewidth=1, label=f"Threshold ({Z_THRESHOLD})")
        ax2.set_ylabel("Vol Z-Score")
        ax2.legend(loc="upper left", fontsize=8)

        # ── Panel 3: Sentiment ──
        sent = sigs["sentiment"]
        sent_colors = [COLORS["sentiment_neg"] if s < 0 else COLORS["sentiment_pos"]
                       for s in sent]
        ax3.bar(sent.index, sent.values, width=0.04, color=sent_colors, alpha=0.6)
        ax3.axhline(y=0, color="black", linewidth=0.5)
        ax3.axhline(y=0.5, color=COLORS["loss"], linestyle="--",
                     linewidth=0.8, alpha=0.5, label="Threshold (0.5)")
        ax3.set_ylabel("Sentiment")
        ax3.set_xlabel("Date")
        ax3.legend(loc="upper left", fontsize=8)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))

        # Clip x-axis to actual data range (with small padding)
        data_start = hourly_price.index.min()
        data_end = hourly_price.index.max()
        padding = pd.Timedelta(hours=6)
        ax3.set_xlim(data_start - padding, data_end + padding)

        fig.tight_layout()
        safe_slug = slug.replace("/", "_").replace(" ", "_")[:40]
        path = os.path.join(DATA_DIR, f"signal_{safe_slug}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved {path}")
        plt.close(fig)


def plot_metrics_table(metrics: dict):
    """Chart 5: Metrics Summary Table."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")

    def dollar(v):
        return f"${v:,.2f}"

    pf = metrics.get("profit_factor", 0)
    pf_str = f"{pf:.2f}" if pf != float("inf") else "inf"

    table_data = [
        ["Initial Capital", dollar(metrics["initial_capital"])],
        ["Final Equity", dollar(metrics["final_equity"])],
        ["Total PnL (with fees)", dollar(metrics["total_pnl"])],
        ["Total PnL (%)", f"{metrics['total_pnl_pct']:.2f}%"],
        ["Total PnL (no fees)", dollar(metrics["total_pnl_no_fees"])],
        ["Total Fees", dollar(metrics["total_fees"])],
        ["Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}"],
        ["Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%"],
        ["Total Trades", str(metrics["total_trades"])],
        ["Win Rate", f"{metrics['win_rate']:.1f}%"],
        ["Avg Trade PnL", dollar(metrics["avg_trade_pnl"])],
        ["Profit Factor", pf_str],
    ]

    col_labels = ["Metric", "Value"]
    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="left",
        colColours=["#E3F2FD", "#E3F2FD"],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.4, 1.6)

    for j in range(2):
        table[(0, j)].set_text_props(fontweight="bold")

    pnl_color = "#C8E6C9" if metrics["total_pnl"] >= 0 else "#FFCDD2"
    table[(3, 1)].set_facecolor(pnl_color)
    table[(4, 1)].set_facecolor(pnl_color)

    ax.set_title("CDD Strategy Performance Metrics\n"
                 f"Whale: influenz.eth | Z>{Z_THRESHOLD} | Sent<0.5 | "
                 f"Stop {bt_module.TRAILING_STOP_PCT*100:.0f}% | "
                 f"Hold {bt_module.MAX_HOLD_HOURS}h",
                 fontsize=13, fontweight="bold", pad=20)

    fig.tight_layout()
    path = os.path.join(DATA_DIR, "metrics_table.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def plot_combined_dashboard(eq: pd.DataFrame, results: pd.DataFrame, metrics: dict):
    """Combined 2x2 dashboard overview."""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("CDD Strategy Dashboard - Whale: influenz.eth\n"
                 f"Z-Score>{Z_THRESHOLD} | Sentiment<0.5 | "
                 f"Trailing Stop {bt_module.TRAILING_STOP_PCT*100:.0f}% | "
                 f"Max Hold {bt_module.MAX_HOLD_HOURS}h | 14 days",
                 fontsize=15, fontweight="bold", y=0.98)

    # Deduplicate for clean rendering
    eq_clean = eq.drop_duplicates(subset=["datetime"]).sort_values("datetime")

    # ── 1. Equity Curve (top-left) ──
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(eq_clean["datetime"], eq_clean["equity"], color=COLORS["equity"], linewidth=1.8)
    ax1.axhline(y=INITIAL_CAPITAL, color=COLORS["neutral"],
                linestyle="--", alpha=0.5, linewidth=0.8)
    ax1.fill_between(eq_clean["datetime"], INITIAL_CAPITAL, eq_clean["equity"],
                     where=eq_clean["equity"] >= INITIAL_CAPITAL,
                     alpha=0.12, color=COLORS["profit"], interpolate=True)
    ax1.fill_between(eq_clean["datetime"], INITIAL_CAPITAL, eq_clean["equity"],
                     where=eq_clean["equity"] < INITIAL_CAPITAL,
                     alpha=0.12, color=COLORS["loss"], interpolate=True)
    ax1.set_title("Equity Curve", fontweight="bold")
    ax1.set_ylabel("Portfolio (USDC)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ── 2. Cumulative PnL (top-right) ──
    ax2 = fig.add_subplot(2, 2, 2)
    pnl = eq_clean["equity"] - INITIAL_CAPITAL
    ax2.plot(eq_clean["datetime"], pnl, color=COLORS["profit"], linewidth=1.8)
    ax2.fill_between(eq_clean["datetime"], 0, pnl,
                     where=pnl >= 0, alpha=0.15, color=COLORS["profit"], interpolate=True)
    ax2.fill_between(eq_clean["datetime"], 0, pnl,
                     where=pnl < 0, alpha=0.15, color=COLORS["loss"], interpolate=True)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.set_title("Cumulative PnL", fontweight="bold")
    ax2.set_ylabel("PnL (USDC)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ── 3. Drawdown (bottom-left) ──
    ax3 = fig.add_subplot(2, 2, 3)
    cummax = eq_clean["equity"].cummax()
    dd_pct = (eq_clean["equity"] - cummax) / cummax * 100
    ax3.fill_between(eq_clean["datetime"], 0, dd_pct,
                     color=COLORS["loss"], alpha=0.4)
    ax3.set_title("Drawdown", fontweight="bold")
    ax3.set_ylabel("Drawdown (%)")
    ax3.set_xlabel("Date")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ── 4. Metrics Summary (bottom-right) ──
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis("off")

    def dollar(v):
        return f"${v:,.2f}"

    pf = metrics.get("profit_factor", 0)
    pf_str = f"{pf:.2f}" if pf != float("inf") else "inf"

    info_lines = [
        f"Initial Capital:  {dollar(INITIAL_CAPITAL)}",
        f"Final Equity:     {dollar(metrics['final_equity'])}",
        f"Total PnL:        {dollar(metrics['total_pnl'])} ({metrics['total_pnl_pct']:.2f}%)",
        f"Sharpe Ratio:     {metrics['sharpe_ratio']:.2f}",
        f"Max Drawdown:     {metrics['max_drawdown_pct']:.2f}%",
        f"Total Trades:     {metrics['total_trades']}",
        f"Win Rate:         {metrics['win_rate']:.1f}%",
        f"Profit Factor:    {pf_str}",
        f"Avg Trade PnL:    {dollar(metrics['avg_trade_pnl'])}",
        f"Total Fees:       {dollar(metrics['total_fees'])}",
    ]
    text = "\n".join(info_lines)
    ax4.text(0.1, 0.95, text, transform=ax4.transAxes, fontsize=11,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#E3F2FD", alpha=0.8))
    ax4.set_title("Key Metrics", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(DATA_DIR, "dashboard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def main():
    print("=" * 70)
    print("CDD STRATEGY VISUALIZATION")
    print("=" * 70)

    print("\nLoading data...")
    eq, results, metrics, trades = load_data()
    print(f"  Equity curve: {len(eq)} hourly points")
    print(f"  Closed trades: {len(results)}")

    print("\nGenerating charts...")
    plot_equity_curve(eq)
    plot_pnl_drawdown(eq)
    plot_position_timeline(results)
    plot_metrics_table(metrics)
    plot_signal_components(trades, results)
    plot_combined_dashboard(eq, results, metrics)

    print("\nAll charts saved to data/ directory.")
    print("=" * 70)


if __name__ == "__main__":
    main()
