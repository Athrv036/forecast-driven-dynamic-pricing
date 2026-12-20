"""Read the same benchmark outputs linked in the README."""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"


def get_project_metrics():
    accuracy = pd.read_csv(RESULTS / "accuracy.csv", index_col="forecast")
    pricing = pd.read_csv(RESULTS / "pricing.csv")
    example = pricing.query("capacity == 4500 and elasticity == 1.5").iloc[0]
    fixed = example.filter(like="fixed_")
    return {
        "forecast_mae": float(accuracy.loc["ridge", "MAE"]),
        "forecast_rmse": float(accuracy.loc["ridge", "RMSE"]),
        "revenue_lift": round(float(example["ridge_vs_best_fixed_pct"]), 2),
        "total_revenue": float(example["ridge"]),
        "best_multiplier": float(fixed.idxmax().removeprefix("fixed_")),
    }
