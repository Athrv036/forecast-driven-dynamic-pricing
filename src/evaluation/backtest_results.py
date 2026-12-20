"""
backtest_results.py — Historical Backtesting for the Dynamic Pricing Pipeline
==============================================================================

Why backtesting is needed:
---------------------------
Training an RL agent and measuring training reward is not sufficient to claim
business value. Backtesting replays the agent's decisions on a fixed,
previously unseen evaluation period (the test window) and measures real
business KPIs: total revenue, average revenue per day, and stockout frequency.
This is the standard approach in quantitative finance and operations research
for evaluating decision-making systems before live deployment.

How static pricing serves as a baseline:
------------------------------------------
A static pricing strategy charges the same fixed price every day regardless of
demand signals. This is what most brick-and-mortar retailers actually do in
practice. By comparing RL-based dynamic pricing against static pricing, we
directly quantify the economic value added by our two-stage forecasting +
reinforcement learning pipeline.

Why revenue is the main metric:
---------------------------------
Revenue (units_sold * actual_price) is the primary business objective.
Other metrics like RMSE or reward signal are proxies — they exist to guide
training but do not tell a store manager anything directly actionable.
Framing results in dollar revenue makes the project's impact tangible and
defensible in a viva or industry presentation.

How this supports the research claim:
---------------------------------------
If RL dynamic pricing consistently outperforms static pricing across the
evaluation window, it empirically validates the core thesis:
  "Combining demand forecasting (Stage 1) with deep RL (Stage 2) produces
   superior pricing strategies compared to conventional static approaches."
"""

from src.paths import ROOT
import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from stable_baselines3 import DQN, PPO
from src.rl.retail_env import RetailPricingEnv

# ── Reproducibility ────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

INITIAL_INVENTORY = 500_000
BASE_PRICE        = 100


# ══════════════════════════════════════════════════════════════════
#  STRATEGY RUNNERS
# ══════════════════════════════════════════════════════════════════

def run_static_pricing(env: RetailPricingEnv, multiplier: float = 1.0) -> dict:
    """
    Baseline: always apply the same price multiplier (default = 1.0, i.e., no change).
    This simulates a retailer who never adjusts prices regardless of demand.

    Returns a dict of per-step metrics.
    """
    obs, _ = env.reset(seed=SEED)
    action = np.argmin(np.abs(env.action_multipliers - multiplier))  # closest action

    revenues, prices, units_sold_list, inventory_list, stockouts = [], [], [], [], 0

    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(action)
        revenues.append(info["revenue"])
        prices.append(info["actual_price"])
        units_sold_list.append(info["units_sold"])
        inventory_list.append(info["inventory_remaining"])
        if info["inventory_remaining"] <= 0:
            stockouts += 1
        done = terminated or truncated

    return {
        "revenues": revenues,
        "prices": prices,
        "units_sold": units_sold_list,
        "inventory": inventory_list,
        "stockouts": stockouts,
    }


def run_agent(model, env: RetailPricingEnv, label: str) -> dict:
    """
    Run a trained SB3 agent deterministically through one full episode.
    Collects per-step revenue, price chosen, units sold, and inventory level.
    """
    obs, _ = env.reset(seed=SEED)
    revenues, prices, units_sold_list, inventory_list, stockouts = [], [], [], [], 0

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        revenues.append(info["revenue"])
        prices.append(info["actual_price"])
        units_sold_list.append(info["units_sold"])
        inventory_list.append(info["inventory_remaining"])
        if info["inventory_remaining"] <= 0:
            stockouts += 1
        done = terminated or truncated

    return {
        "revenues": revenues,
        "prices": prices,
        "units_sold": units_sold_list,
        "inventory": inventory_list,
        "stockouts": stockouts,
    }


# ══════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════

def compute_metrics(name: str, result: dict) -> dict:
    """Summarise a strategy result into a single-row dict of KPIs."""
    revenues = np.array(result["revenues"])
    return {
        "Strategy":            name,
        "Total_Revenue":       revenues.sum(),
        "Avg_Revenue_per_Day": revenues.mean(),
        "Max_Daily_Revenue":   revenues.max(),
        "Min_Daily_Revenue":   revenues.min(),
        "Avg_Price":           np.mean(result["prices"]),
        "Total_Units_Sold":    sum(result["units_sold"]),
        "Stockout_Days":       result["stockouts"],
        "Episode_Length":      len(revenues),
    }


# ══════════════════════════════════════════════════════════════════
#  PLOTS
# ══════════════════════════════════════════════════════════════════

PALETTE = {
    "Static (1.0x)":       "#7f8c8d",
    "Static (1.2x)":       "#bdc3c7",
    "DQN w/ Forecast":     "#2c3e50",
    "PPO w/ Forecast":     "#27ae60",
    "DQN w/o Forecast":    "#e74c3c",
}


def plot_cumulative_revenue(results: dict, save_path: str):
    """Line chart of cumulative revenue over time for all strategies."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for name, result in results.items():
        cumrev = np.cumsum(result["revenues"])
        color  = PALETTE.get(name, None)
        lw     = 2.5 if "DQN" in name or "PPO" in name else 1.5
        ls     = "--" if "Static" in name else "-"
        ax.plot(cumrev, label=name, color=color, linewidth=lw, linestyle=ls)

    ax.set_title("Cumulative Revenue Over Evaluation Period",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Evaluation Timestep (Days)", fontsize=12)
    ax.set_ylabel("Cumulative Revenue ($)", fontsize=12)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {save_path}")


def plot_total_revenue_bar(metrics_df: pd.DataFrame, save_path: str):
    """Horizontal bar chart comparing total revenue across all strategies."""
    df_sorted = metrics_df.sort_values("Total_Revenue", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE.get(s, "#3498db") for s in df_sorted["Strategy"]]
    bars = ax.barh(df_sorted["Strategy"], df_sorted["Total_Revenue"],
                   color=colors, edgecolor="white", height=0.55)

    for bar, val in zip(bars, df_sorted["Total_Revenue"]):
        ax.text(bar.get_width() + df_sorted["Total_Revenue"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"${val/1e6:.2f}M", va="center", fontsize=10, fontweight="bold")

    ax.set_xlabel("Total Revenue ($)", fontsize=12)
    ax.set_title("Total Backtest Revenue by Pricing Strategy",
                 fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {save_path}")


def plot_price_trajectories(results: dict, save_path: str):
    """Line chart showing the price chosen each day by each strategy."""
    fig, ax = plt.subplots(figsize=(12, 5))

    for name, result in results.items():
        color = PALETTE.get(name, None)
        lw    = 2 if "DQN" in name or "PPO" in name else 1.2
        ls    = "--" if "Static" in name else "-"
        ax.plot(result["prices"], label=name, color=color,
                linewidth=lw, linestyle=ls, alpha=0.85)

    ax.set_title("Daily Price Trajectory by Strategy",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Day", fontsize=12)
    ax.set_ylabel("Actual Price ($)", fontsize=12)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {save_path}")


def plot_revenue_lift_heatmap(metrics_df: pd.DataFrame, baseline_name: str, save_path: str):
    """
    Show pairwise revenue lift (%) of every strategy relative to the baseline.
    """
    baseline_rev = metrics_df.loc[
        metrics_df["Strategy"] == baseline_name, "Total_Revenue"
    ].values[0]

    metrics_df = metrics_df.copy()
    metrics_df["Revenue_Lift_%"] = (
        (metrics_df["Total_Revenue"] - baseline_rev) / baseline_rev * 100
    ).round(2)

    fig, ax = plt.subplots(figsize=(8, 4))
    lift_data = metrics_df[["Strategy", "Revenue_Lift_%"]].set_index("Strategy")
    sns.heatmap(lift_data, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                linewidths=0.5, ax=ax, annot_kws={"size": 12})
    ax.set_title(f"Revenue Lift (%) vs {baseline_name}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {save_path}")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    os.makedirs(ROOT / "data/processed",  exist_ok=True)
    os.makedirs(ROOT / "reports/figures", exist_ok=True)

    # ── 1. Load environments ──────────────────────────────────────
    print("Initialising environments ...")
    env_forecast   = RetailPricingEnv(include_forecast=True,
                                      initial_inventory=INITIAL_INVENTORY,
                                      base_price=BASE_PRICE)
    env_no_forecast = RetailPricingEnv(include_forecast=False,
                                       initial_inventory=INITIAL_INVENTORY,
                                       base_price=BASE_PRICE)

    # ── 2. Load trained agents ────────────────────────────────────
    agents = {}

    dqn_path = ROOT / "models/dqn_agent.zip"
    if os.path.exists(dqn_path):
        print(f"Loading DQN from {dqn_path} ...")
        agents["DQN w/ Forecast"] = (DQN.load(dqn_path, env=env_forecast), env_forecast)
    else:
        print(f"WARNING: {dqn_path} not found. Skipping DQN w/ Forecast.")

    ppo_path = ROOT / "models/ppo_agent.zip"
    if os.path.exists(ppo_path):
        print(f"Loading PPO from {ppo_path} ...")
        agents["PPO w/ Forecast"] = (PPO.load(ppo_path, env=env_forecast), env_forecast)
    else:
        print(f"WARNING: {ppo_path} not found. Skipping PPO w/ Forecast.")

    # ── 3. Run all strategies ─────────────────────────────────────
    print("\nRunning backtest ...")
    raw_results = {}

    # Static baselines (1.0x = no change, 1.2x = 20% above base price)
    print("  Strategy: Static (1.0x) ...")
    raw_results["Static (1.0x)"] = run_static_pricing(env_forecast, multiplier=1.0)

    print("  Strategy: Static (1.2x) ...")
    raw_results["Static (1.2x)"] = run_static_pricing(env_forecast, multiplier=1.2)

    for name, (model, env) in agents.items():
        print(f"  Strategy: {name} ...")
        raw_results[name] = run_agent(model, env, name)

    # NOTE: The DQN without forecast ablation model uses a 3-feature observation
    # space, but the saved dqn_agent.zip was trained on the 4-feature forecast env.
    # Loading a mismatched model raises a ValueError from SB3's space check.
    # To include this strategy, re-train with:
    #   dqn_abl = DQN(..., env=env_no_forecast); dqn_abl.save(ROOT / "models/dqn_ablation.zip")
    # and load ROOT / "models/dqn_ablation.zip" here.
    dqn_abl_path = ROOT / "models/dqn_ablation.zip"
    if os.path.exists(dqn_abl_path):
        print("  Strategy: DQN w/o Forecast (ablation) ...")
        dqn_abl = DQN.load(dqn_abl_path, env=env_no_forecast)
        raw_results["DQN w/o Forecast"] = run_agent(dqn_abl, env_no_forecast,
                                                     "DQN w/o Forecast")
    else:
        print("  Skipping DQN w/o Forecast: no ablation model saved separately.")

    # ── 4. Compute metrics ────────────────────────────────────────
    print("\nComputing metrics ...")
    metrics_rows = [compute_metrics(name, res) for name, res in raw_results.items()]
    metrics_df   = pd.DataFrame(metrics_rows)

    # Revenue lift relative to static 1.0x baseline
    static_rev = metrics_df.loc[
        metrics_df["Strategy"] == "Static (1.0x)", "Total_Revenue"
    ].values[0]
    metrics_df["Revenue_Lift_%_vs_Static"] = (
        (metrics_df["Total_Revenue"] - static_rev) / static_rev * 100
    ).round(2)

    # ── 5. Print results table ────────────────────────────────────
    print("\n" + "=" * 70)
    print("  BACKTEST RESULTS SUMMARY")
    print("=" * 70)
    display_cols = ["Strategy", "Total_Revenue", "Avg_Revenue_per_Day",
                    "Stockout_Days", "Revenue_Lift_%_vs_Static"]
    print(metrics_df[display_cols].to_string(index=False))
    print("=" * 70)

    # ── 6. Save CSV ───────────────────────────────────────────────
    csv_path = ROOT / "data/processed/backtest_results.csv"
    metrics_df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics -> {csv_path}")

    # ── 7. Generate plots ─────────────────────────────────────────
    plot_cumulative_revenue(
        raw_results,
        ROOT / "reports/figures/backtest_cumulative_revenue.png"
    )
    plot_total_revenue_bar(
        metrics_df,
        ROOT / "reports/figures/backtest_revenue_bar.png"
    )
    plot_price_trajectories(
        raw_results,
        ROOT / "reports/figures/backtest_price_trajectory.png"
    )
    plot_revenue_lift_heatmap(
        metrics_df,
        baseline_name="Static (1.0x)",
        save_path=ROOT / "reports/figures/backtest_lift_heatmap.png"
    )

    # ── 8. Final highlight ────────────────────────────────────────
    best = metrics_df.sort_values("Total_Revenue", ascending=False).iloc[0]
    print(f"\nBest strategy  : {best['Strategy']}")
    print(f"Total revenue  : ${best['Total_Revenue']:,.0f}")
    print(f"Revenue lift   : {best['Revenue_Lift_%_vs_Static']:+.2f}% vs Static (1.0x)")


if __name__ == "__main__":
    main()
