"""Expose matched simulation runs while preserving the original summary keys."""
from pathlib import Path

import pandas as pd

BACKTEST_FILE = Path(__file__).resolve().parents[1] / "data/processed/backtest_results.csv"


def get_backtest_summary():
    frame = pd.read_csv(BACKTEST_FILE)
    indexed = frame.set_index("Strategy")
    dqn = indexed.loc["DQN w/ Forecast"]
    return {
        "dqn_revenue": float(dqn.Total_Revenue),
        "static_revenue": float(indexed.loc["Static (1.0x)", "Total_Revenue"]),
        "revenue_lift_percentage": float(dqn["Revenue_Lift_%_vs_Static"]),
        "policies": frame.to_dict(orient="records"),
    }
