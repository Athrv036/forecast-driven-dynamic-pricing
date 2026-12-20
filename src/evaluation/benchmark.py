"""Forecast the next observed trading day, then simulate daily pricing decisions."""

from src.paths import ROOT

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = ROOT / "data/processed/prophet_forecast.csv"
OUTPUT = ROOT / "results"
HORIZON = 120
BLOCK = 30


def load_sales(path):
    # Ignore saved model predictions. Some dates were part of Prophet's training set.
    sales = pd.read_csv(path, usecols=["ds", "actual"], parse_dates=["ds"])
    y = sales.dropna(subset=["actual"]).set_index("ds").sort_index()["actual"].astype(float)
    if not isinstance(y.index, pd.DatetimeIndex) or y.index.hasnans or not y.index.is_unique:
        raise ValueError("Expected one observation per valid date")
    if len(y) <= HORIZON + 28 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected sufficient finite, nonnegative sales history")
    return y


def make_features(y):
    x = pd.DataFrame(index=y.index)
    for lag in (1, 2, 6, 12):
        x[f"lag_{lag}"] = y.shift(lag)
    for window in (6, 28):
        x[f"mean_{window}"] = y.shift().rolling(window).mean()
    for day in range(7):
        x[f"weekday_{day}"] = (y.index.weekday == day).astype(int)
    x["month_edge"] = (y.index.day <= 3) | (y.index.day >= 28)
    x["gap_days"] = y.index.to_series().diff().dt.days
    return x


def forecast(y):
    x = make_features(y).dropna()
    result = pd.DataFrame({"actual": y, "previous": y.shift()})
    result["same_weekday"] = y.groupby(y.index.weekday).shift()
    result = result.iloc[-HORIZON:].copy()
    if result.isna().any().any():
        raise ValueError("Missing prior observations for a baseline")
    for start in range(0, HORIZON, BLOCK):
        dates = result.index[start:start + BLOCK]
        history = x.loc[x.index < dates[0]]
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(history, y.loc[history.index])
        result.loc[dates, "ridge"] = model.predict(x.loc[dates]).clip(min=0)
    return result


def score(frame):
    errors = frame.drop(columns="actual").sub(frame.actual, axis=0)
    return pd.DataFrame({
        "MAE": errors.abs().mean(),
        "RMSE": np.sqrt(errors.pow(2).mean()),
    }).rename_axis("forecast")


def simulate(frame, capacity, elasticity):
    # Sales at the reference price stand in for demand. Capacity resets each day.
    prices = np.array([0.9, 1.0, 1.1, 1.2])
    response = np.maximum(0, 1 - elasticity * (prices - 1))

    def revenue(demand):
        return np.minimum(capacity, demand.to_numpy()[:, None] * response) * prices

    realized = revenue(frame.actual)
    totals = dict(zip([f"fixed_{p:.1f}" for p in prices], realized.sum(axis=0)))
    for name in ("same_weekday", "ridge"):
        choice = revenue(frame[name]).argmax(axis=1)
        totals[name] = realized[np.arange(len(frame)), choice].sum()
    return {"capacity": capacity, "elasticity": elasticity, **totals}


def plot(frame):
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator

    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "retail"}):
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        ax.set_title("Daily sales   /   Store 1", loc="left", weight="bold",
                     fontsize=16, color="#153353", pad=18)
        ax.plot(frame.index, frame.actual, label="Observed", color="#173757", lw=1.8)
        ax.plot(frame.index, frame.ridge, label="Ridge forecast", color="#008978", lw=1.6)
        for start in range(BLOCK, len(frame), BLOCK):
            ax.axvline(frame.index[start], color="#9aafc1", ls="--", lw=1,
                       label="Model refit" if start == BLOCK else None)
        ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
        ax.xaxis.set_major_locator(MonthLocator())
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
        ax.grid(axis="y", color="#e5ecf1")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors="#415873")
        fig.savefig(OUTPUT / "forecast.svg", metadata={"Date": None})
        plt.close(fig)


def main():
    y = load_sales(SOURCE)
    frame = forecast(y)
    metrics = score(frame)
    scenarios = pd.DataFrame([
        simulate(frame, cap, elasticity)
        for cap in (3500, 4500, 6000)
        for elasticity in (0.5, 1.5, 2.5)
    ])
    fixed = scenarios.filter(like="fixed_").max(axis=1)
    scenarios["ridge_vs_best_fixed_pct"] = 100 * (scenarios.ridge / fixed - 1)
    OUTPUT.mkdir(exist_ok=True)
    # Keep observations and one-step predictions on the same calendar for RL replay.
    frame[["actual", "ridge"]].to_csv(OUTPUT / "rl_inputs.csv", index_label="date")
    metrics.to_csv(OUTPUT / "accuracy.csv", float_format="%.2f")
    scenarios.to_csv(OUTPUT / "pricing.csv", index=False, float_format="%.3f")
    print(f"{len(y)} observations | {frame.index[0].date()} to {frame.index[-1].date()}")
    print(metrics.round(2))
    print(scenarios.round(2).to_string(index=False))
    plot(frame)


if __name__ == "__main__":
    main()
