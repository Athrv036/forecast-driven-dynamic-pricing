"""
prophet_forecaster.py
---------------------
Trains a Facebook Prophet model on Store 1 sales data,
evaluates performance, and saves predictions + plots.
"""

# ── 1. Imports ──────────────────────────────────────────────────────────────
from src.paths import ROOT
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (works everywhere)
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mean_absolute_percentage_error(y_true, y_pred):
    """Avoid division by zero by masking zero actuals."""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def main():
    # ── 2. Load processed dataset ─────────────────────────────────────────────────
    print("Loading processed features...")
    df = pd.read_csv(ROOT / "data/processed/features.csv", low_memory=False)

    # ── 3. Filter to Store 1 ─────────────────────────────────────────────────────
    df = df[df["Store"] == 1].copy()
    print(f"Store 1 rows: {len(df):,}")

    # ── 4. Keep only Date and Sales ───────────────────────────────────────────────
    df = df[["Date", "Sales"]].copy()

    # ── 5. Rename columns for Prophet ─────────────────────────────────────────────
    #  Prophet requires: ds (datetime) and y (target)
    df.rename(columns={"Date": "ds", "Sales": "y"}, inplace=True)
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)

    # ── 6. Train / Test split  (last 6 weeks -> test) ─────────────────────────────
    cutoff  = df["ds"].max() - pd.Timedelta(weeks=6)
    train   = df[df["ds"] <= cutoff].copy()
    test    = df[df["ds"] >  cutoff].copy()
    print(f"Train: {len(train):,} rows  |  Test: {len(test):,} rows")
    print(f"Train ends: {train['ds'].max().date()}  |  Test starts: {test['ds'].min().date()}")

    # ── 7. Train Prophet model ────────────────────────────────────────────────────
    print("\nFitting Prophet model...")
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",   # good for retail sales
    )
    model.fit(train)

    # ── 8. Predict on test period ─────────────────────────────────────────────────
    #  Create a future dataframe covering the test period dates
    future = df[["ds"]].copy()  # Trading days exclude closures, so use the observed dates.
    forecast = model.predict(future)

    # Align predictions with the test set
    pred_test = forecast[forecast["ds"].isin(test["ds"])][["ds", "yhat", "yhat_lower", "yhat_upper"]]
    merged    = test.merge(pred_test, on="ds", how="inner")

    import joblib

    y_true = merged["y"].values
    y_pred = merged["yhat"].values

    # INVERSE SCALE
    sales_scaler = joblib.load(ROOT / "models/sales_scaler.pkl")
    y_true = sales_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
    y_pred = sales_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

    # Also inverse scale the dataframes for plotting
    merged["y"] = sales_scaler.inverse_transform(merged["y"].values.reshape(-1, 1)).flatten()
    merged["yhat"] = sales_scaler.inverse_transform(merged["yhat"].values.reshape(-1, 1)).flatten()
    merged["yhat_lower"] = sales_scaler.inverse_transform(merged["yhat_lower"].values.reshape(-1, 1)).flatten()
    merged["yhat_upper"] = sales_scaler.inverse_transform(merged["yhat_upper"].values.reshape(-1, 1)).flatten()
    train["y"] = sales_scaler.inverse_transform(train["y"].values.reshape(-1, 1)).flatten()

    # Clip negative demand
    y_pred = np.maximum(y_pred, 0)
    merged["yhat"] = np.maximum(merged["yhat"], 0)
    merged["yhat_lower"] = np.maximum(merged["yhat_lower"], 0)
    # ── 9. Evaluation metrics ─────────────────────────────────────────────────────
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    print("\n" + "=" * 45)
    print("  EVALUATION METRICS (Store 1, last 6 weeks)")
    print("=" * 45)
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    print("=" * 45)

    # ── 10. Visualisations ────────────────────────────────────────────────────────
    os.makedirs(ROOT / "data/processed", exist_ok=True)

    # — Plot A: Actual vs Predicted Sales ————————————————————————————————————————
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train["ds"], train["y"], color="#4C72B0", linewidth=1,   label="Train (actual)")
    ax.plot(merged["ds"], merged["y"],    color="#55A868", linewidth=1.5, label="Test (actual)")
    ax.plot(merged["ds"], merged["yhat"], color="#C44E52", linewidth=1.5,
            linestyle="--", label="Prophet prediction")
    ax.fill_between(merged["ds"], merged["yhat_lower"], merged["yhat_upper"],
                    color="#C44E52", alpha=0.15, label="95% confidence interval")
    ax.set_title("Store 1 – Actual vs Predicted Sales (Prophet)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plot_path_a = ROOT / "data/processed/prophet_actual_vs_predicted.png"
    fig.savefig(plot_path_a, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot -> {plot_path_a}")

    # — Plot B: Prophet components (trend + seasonality) ─────────────────────────
    fig_comp = model.plot_components(forecast)
    comp_path = ROOT / "data/processed/prophet_components.png"
    fig_comp.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close(fig_comp)
    print(f"Saved plot -> {comp_path}")

    # ── 11. Save predictions ──────────────────────────────────────────────────────
    # Save the full forecast (train + test window) for reference
    out_df = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out_df["actual"] = df.set_index("ds").reindex(out_df["ds"])["y"].values

    # Inverse scale out_df components
    out_df["yhat"] = np.maximum(0, sales_scaler.inverse_transform(out_df["yhat"].values.reshape(-1, 1)).flatten())
    out_df["yhat_lower"] = np.maximum(0, sales_scaler.inverse_transform(out_df["yhat_lower"].values.reshape(-1, 1)).flatten())
    out_df["yhat_upper"] = np.maximum(0, sales_scaler.inverse_transform(out_df["yhat_upper"].values.reshape(-1, 1)).flatten())

    # Handle NaN in actuals safely
    actual_vals = out_df["actual"].values
    mask = ~np.isnan(actual_vals)
    if mask.any():
        out_df.loc[mask, "actual"] = sales_scaler.inverse_transform(actual_vals[mask].reshape(-1, 1)).flatten()

    out_path = ROOT / "data/processed/prophet_forecast.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved forecast -> {out_path}")
    print(f"\nRows: {len(out_df):,}  |  Columns: {out_df.shape[1]}")


if __name__ == "__main__":
    main()
