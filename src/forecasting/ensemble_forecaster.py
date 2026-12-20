"""
ensemble_forecaster.py
----------------------
Combines Prophet and LSTM predictions via three ensemble strategies,
picks the best method automatically, and saves the result.
"""

# ── 1. Imports ──────────────────────────────────────────────────────────────
from src.paths import ROOT
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mape(actual, predicted):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def evaluate(name, y_true, y_pred):
    mae_v  = mean_absolute_error(y_true, y_pred)
    mse_v  = mean_squared_error(y_true, y_pred)
    rmse_v = np.sqrt(mse_v)
    mape_v = mape(y_true, y_pred)
    return {"Model": name, "MAE": mae_v, "RMSE": rmse_v, "MAPE(%)": mape_v}


def main():
    # ══════════════════════════════════════════════════════════════════════════════
    # 2. Load forecast files
    # ══════════════════════════════════════════════════════════════════════════════
    print("Loading forecast files …")

    prophet_df = pd.read_csv(ROOT / "data/processed/prophet_forecast.csv", parse_dates=["ds"])
    lstm_df    = pd.read_csv(ROOT / "data/processed/lstm_forecast.csv")

    print(f"  Prophet forecast rows : {len(prophet_df):,}  cols: {list(prophet_df.columns)}")
    print(f"  LSTM    forecast rows : {len(lstm_df):,}  cols: {list(lstm_df.columns)}")


    # ══════════════════════════════════════════════════════════════════════════════
    # 3. Align predictions
    #
    #  • LSTM has 145 test-set rows (actual / predicted / error), no dates.
    #  • Prophet has 751 rows (full history + test), with 'actual' + 'yhat'.
    #
    #  Strategy: take the LAST 145 rows of the Prophet forecast that have a
    #  non-null 'actual' value — these correspond to the same sales days that
    #  the LSTM used as its test set.
    # ══════════════════════════════════════════════════════════════════════════════
    N_TEST = len(lstm_df)    # 145

    # Prophet: rows with real actuals (some late rows may be NaN in the future)
    prophet_with_actual = prophet_df[prophet_df["actual"].notna()].copy()
    prophet_test = prophet_with_actual.tail(N_TEST).reset_index(drop=True)

    # LSTM test rows — reset to align 1-to-1
    lstm_test = lstm_df.reset_index(drop=True)

    # Ground truth: use LSTM's actual (directly extracted from scaled Sales)
    y_true        = lstm_test["actual"].values
    pred_prophet  = prophet_test["yhat"].values
    pred_lstm     = lstm_test["predicted"].values
    dates         = prophet_test["ds"].values   # date axis for plots

    print(f"\nAligned test samples : {N_TEST}")
    print(f"  y_true       shape : {y_true.shape}")
    print(f"  pred_prophet shape : {pred_prophet.shape}")
    print(f"  pred_lstm    shape : {pred_lstm.shape}")


    # ══════════════════════════════════════════════════════════════════════════════
    # 4. Ensemble — Simple Average
    # ══════════════════════════════════════════════════════════════════════════════
    pred_simple_avg = (pred_prophet + pred_lstm) / 2.0
    pred_simple_avg = np.maximum(pred_simple_avg, 0)


    # ══════════════════════════════════════════════════════════════════════════════
    # 5. Ensemble — Weighted Average sweep (w_prophet from 0.1 -> 0.9)
    # ══════════════════════════════════════════════════════════════════════════════
    best_w_mae   = np.inf
    best_w       = None
    best_w_pred  = None
    weights      = np.arange(0.1, 1.0, 0.1)   # prophet weights

    print("\nWeighted-average sweep:")
    for w_p in weights:
        w_l = 1.0 - w_p
        pred_w = w_p * pred_prophet + w_l * pred_lstm
        m = mean_absolute_error(y_true, pred_w)
        print(f"  w_prophet={w_p:.1f}  w_lstm={w_l:.1f}  MAE={m:.6f}")
        if m < best_w_mae:
            best_w_mae  = m
            best_w      = w_p
            best_w_pred = pred_w

    best_w_lstm = 1.0 - best_w
    pred_weighted = np.maximum(best_w_pred, 0)
    print(f"\n  Best weights -> prophet={best_w:.1f}  lstm={best_w_lstm:.1f}  MAE={best_w_mae:.6f}")


    # ══════════════════════════════════════════════════════════════════════════════
    # 6. Ensemble — Inverse-Error Weighting
    #    Weight each model by 1/MAE so the better model gets more weight.
    # ══════════════════════════════════════════════════════════════════════════════
    mae_prophet = mean_absolute_error(y_true, pred_prophet)
    mae_lstm    = mean_absolute_error(y_true, pred_lstm)

    inv_prophet = 1.0 / max(mae_prophet, 1e-9)
    inv_lstm    = 1.0 / max(mae_lstm,    1e-9)
    total_inv   = inv_prophet + inv_lstm

    w_inv_prophet = inv_prophet / total_inv
    w_inv_lstm    = inv_lstm    / total_inv

    pred_inv_error = w_inv_prophet * pred_prophet + w_inv_lstm * pred_lstm
    pred_inv_error = np.maximum(pred_inv_error, 0)

    print(f"\nInverse-error weights -> prophet={w_inv_prophet:.4f}  lstm={w_inv_lstm:.4f}")


    # ══════════════════════════════════════════════════════════════════════════════
    # 7. Evaluate all methods
    # ══════════════════════════════════════════════════════════════════════════════

    results = [
        evaluate("Prophet only",             y_true, pred_prophet),
        evaluate("LSTM only",                y_true, pred_lstm),
        evaluate("Simple Average",           y_true, pred_simple_avg),
        evaluate(f"Weighted (p={best_w:.1f})", y_true, pred_weighted),
        evaluate("Inverse-Error Weight",     y_true, pred_inv_error),
    ]

    results_df = pd.DataFrame(results).set_index("Model")

    print("\n" + "=" * 60)
    print("  COMPARISON TABLE")
    print("=" * 60)
    print(results_df.to_string(float_format=lambda x: f"{x:.6f}"))
    print("=" * 60)

    # ── Auto-select best model (lowest MAE) ──────────────────────────────────────
    best_model_name = results_df["MAE"].idxmin()
    print(f"\n  >> Best model (lowest MAE): {best_model_name}")

    pred_map = {
        "Prophet only":                    pred_prophet,
        "LSTM only":                       pred_lstm,
        "Simple Average":                  pred_simple_avg,
        f"Weighted (p={best_w:.1f})":      pred_weighted,
        "Inverse-Error Weight":            pred_inv_error,
    }
    best_pred = pred_map[best_model_name]


    # ══════════════════════════════════════════════════════════════════════════════
    # 8. Visualization
    # ══════════════════════════════════════════════════════════════════════════════
    os.makedirs(ROOT / "data/processed", exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(15, 11))

    # — Plot A: All forecasts vs actual ──────────────────────────────────────────
    ax = axes[0]
    ax.plot(dates, y_true,           color="#2c3e50", linewidth=1.5, label="Actual")
    ax.plot(dates, pred_prophet,     color="#3498db", linewidth=1,   linestyle="--", label="Prophet")
    ax.plot(dates, pred_lstm,        color="#e74c3c", linewidth=1,   linestyle="--", label="LSTM")
    ax.plot(dates, pred_simple_avg,  color="#2ecc71", linewidth=1,   linestyle=":",  label="Simple Avg")
    ax.plot(dates, pred_inv_error,   color="#9b59b6", linewidth=1.5, label="Inv-Error Ensemble", alpha=0.85)
    ax.set_title("Ensemble Forecast — Actual vs All Models (Store 1 Test Set)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend(framealpha=0.9, ncol=3)
    ax.grid(True, linestyle="--", alpha=0.4)

    # — Plot B: Best ensemble vs actual ──────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(dates, y_true,      color="#2c3e50", linewidth=1.5, label="Actual")
    ax2.plot(dates, best_pred,   color="#e67e22", linewidth=1.5, linestyle="--",
             label=f"Best: {best_model_name}")
    ax2.fill_between(dates,
                     np.minimum(y_true, best_pred),
                     np.maximum(y_true, best_pred),
                     alpha=0.2, color="#e67e22", label="Error band")
    ax2.set_title(f"Best Ensemble — {best_model_name}", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Sales")
    ax2.legend(framealpha=0.9)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Add metric annotation
    best_row = results_df.loc[best_model_name]
    ax2.text(0.01, 0.96,
             f"MAE={best_row['MAE']:.4f}  RMSE={best_row['RMSE']:.4f}  MAPE={best_row['MAPE(%)']:.1f}%",
             transform=ax2.transAxes, fontsize=9, verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6))

    plt.tight_layout()
    plot_path = ROOT / "data/processed/ensemble_forecast.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot -> {plot_path}")


    # ══════════════════════════════════════════════════════════════════════════════
    # 9. Save best ensemble output
    # ══════════════════════════════════════════════════════════════════════════════
    """
    Why inverse scaling is necessary:
    During the forecasting stage, the raw sales data was scaled (e.g., using RobustScaler) 
    to help the neural networks (LSTM) train more stably and converge faster. 
    However, for the subsequent Reinforcement Learning stage, we need realistic unit 
    counts to calculate actual revenue (Revenue = Price * Units Sold). Leaving the 
    predictions in their scaled format would lead to meaningless revenue calculations.

    Why negative demand must be removed:
    Demand for a product cannot physically be negative (you can't sell less than 0 items). 
    Statistical models and scaling algorithms can sometimes output negative numbers, 
    so we must clip these to 0 (np.maximum(0)) to reflect physical reality.

    How scaled predictions affect RL training:
    If the RL agent receives scaled (often negative or fractional) demand forecasts, 
    it calculates revenue incorrectly. If it frequently sees negative demand, 
    it learns that selling items reduces revenue or generates 0 units sold, 
    destroying the agent's ability to learn an effective pricing strategy.
    """

    out_df = pd.DataFrame({
        "date":             dates,
        "actual":           y_true,
        "prophet_pred":     pred_prophet,
        "lstm_pred":        pred_lstm,
        "simple_avg":       pred_simple_avg,
        "weighted_avg":     pred_weighted,
        "inv_error_avg":    pred_inv_error,
        "best_ensemble":    best_pred,
        "best_model":       best_model_name,
    })

    csv_path = ROOT / "data/processed/ensemble_forecast.csv"
    out_df.to_csv(csv_path, index=False)
    print(f"Saved ensemble forecast -> {csv_path}")
    print(f"Rows: {len(out_df):,}  |  Columns: {out_df.shape[1]}")

    print("\n" + "=" * 45)
    print("  VALIDATION: Final Ensemble Forecast")
    print("=" * 45)
    print(f"Min:  {best_pred.min():.2f}")
    print(f"Max:  {best_pred.max():.2f}")
    print(f"Mean: {best_pred.mean():.2f}")
    print("=" * 45)


if __name__ == "__main__":
    main()
