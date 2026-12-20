"""Replay the last 60 observations with identical supply and demand for every policy."""
from src.paths import ROOT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from stable_baselines3 import DQN, PPO
from src.rl.retail_env import RetailPricingEnv


def replay(model=None, fixed_action=None, include_forecast=True):
    env = RetailPricingEnv(include_forecast=include_forecast)
    obs, _ = env.reset(seed=42)
    steps = []
    for _ in range(env.episode_length):
        action = fixed_action if model is None else model.predict(obs, deterministic=True)[0].item()
        obs, _, _, _, info = env.step(action)
        steps.append(info)
    return pd.DataFrame(steps)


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

    ax.set_xlim(0, df_sorted["Total_Revenue"].max() * 1.18)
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
    models = ROOT / "models"
    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    processed = ROOT / "data/processed"
    policies = {
        "Static (1.0x)": replay(fixed_action=2),
        "Static (1.2x)": replay(fixed_action=4),
        "DQN w/ Forecast": replay(DQN.load(models / "dqn_agent.zip")),
        "PPO w/ Forecast": replay(PPO.load(models / "ppo_agent.zip")),
        "DQN w/o Forecast": replay(DQN.load(models / "dqn_ablation.zip"), include_forecast=False),
    }
    rows = []
    traces = {}
    for name, df in policies.items():
        traces[name] = dict(revenues=df.revenue, prices=df.actual_price)
        rows.append(dict(Strategy=name, Total_Revenue=df.revenue.sum(),
                         Total_Profit=df.profit.sum(), Total_Reward=df.reward.sum(),
                         Avg_Revenue_per_Day=df.revenue.mean(), Max_Daily_Revenue=df.revenue.max(),
                         Min_Daily_Revenue=df.revenue.min(), Avg_Price=df.actual_price.mean(),
                         Total_Units_Sold=df.units_sold.sum(), Stockout_Days=df.stockout.sum(),
                         Episode_Length=len(df)))
    metrics = pd.DataFrame(rows)
    for metric in ("Revenue", "Profit"):
        totals = metrics[f"Total_{metric}"]
        metrics[f"{metric}_Lift_%_vs_Static"] = 100 * (totals / totals.iloc[0] - 1)
    metrics.round(4).to_csv(processed / "backtest_results.csv", index=False)
    print(metrics.round(2).to_string(index=False))
    comparison = metrics.iloc[2:][["Strategy", "Total_Reward"]].rename(columns={"Strategy": "Model"})
    comparison.to_csv(processed / "rl_comparison_results.csv", index=False)
    counts = pd.DataFrame({name: df.multiplier.value_counts() for name, df in policies.items()})
    counts.fillna(0).astype(int).sort_index().to_csv(ROOT / "reports/policy_summary.csv",
                                                    index_label="Multiplier")
    plot_cumulative_revenue(traces, figures / "backtest_cumulative_revenue.png")
    plot_total_revenue_bar(metrics, figures / "backtest_revenue_bar.png")
    plot_price_trajectories(traces, figures / "backtest_price_trajectory.png")
    plot_revenue_lift_heatmap(metrics, "Static (1.0x)", figures / "backtest_lift_heatmap.png")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for name, df in policies.items():
        ax.plot(df.reward.cumsum(), label=name, color=PALETTE[name])
    ax.legend()
    ax.set(xlabel="Trading day (zero based)", ylabel="Cumulative scaled profit",
           title="Policy rewards on the same demand path")
    fig.savefig(figures / "reward_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
