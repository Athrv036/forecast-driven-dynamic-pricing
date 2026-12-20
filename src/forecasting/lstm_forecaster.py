"""
lstm_forecaster.py
------------------
Trains a 2-layer LSTM (PyTorch) on Store 1 sales data using a sliding-window
approach, evaluates on a held-out test set, and saves the model + predictions.
"""

# ── 1. Imports ──────────────────────────────────────────────────────────────
from src.paths import ROOT
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error


def make_sequences(data: np.ndarray, seq_len: int):
    """Return (X, y) arrays built as sliding windows over `data`."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class SalesDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,       # (batch, seq, feature)
        )
        self.fc = nn.Linear(hidden_size, 1)  # map last hidden -> single prediction

    def forward(self, x):
        # x: (batch, seq_len, 1)
        out, _ = self.lstm(x)        # out: (batch, seq_len, hidden)
        last   = out[:, -1, :]       # take last time-step: (batch, hidden)
        return self.fc(last)         # (batch, 1)


def mape(actual, predicted):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def main():
    # ── Reproducibility ──────────────────────────────────────────────────────────
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 2. Load dataset
    # ═══════════════════════════════════════════════════════════════════════════════
    print("\nLoading features.csv ...")
    df = pd.read_csv(ROOT / "data/processed/features.csv", low_memory=False)

    # ── 3. Filter Store 1 ─────────────────────────────────────────────────────────
    df = df[df["Store"] == 1].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    print(f"Store 1 rows: {len(df):,}")

    # ── 4. Extract Sales column ───────────────────────────────────────────────────
    # Sales is already scaled (RobustScaler) from feature_engineering.py
    sales = df["Sales"].values.astype(np.float32)
    print(f"Sales array shape: {sales.shape}  |  min={sales.min():.4f}  max={sales.max():.4f}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 5. Sliding-window sequence creator
    # ═══════════════════════════════════════════════════════════════════════════════
    SEQ_LEN = 30   # use 30 past days to predict the next day


    X_all, y_all = make_sequences(sales, SEQ_LEN)
    print(f"\nSequence shapes  ->  X: {X_all.shape}  y: {y_all.shape}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 6. Train / Test split
    # ═══════════════════════════════════════════════════════════════════════════════
    SPLIT = 0.80   # 80 % train, 20 % test
    n_train = int(len(X_all) * SPLIT)

    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_test,  y_test  = X_all[n_train:], y_all[n_train:]

    print(f"Train samples: {len(X_train):,}  |  Test samples: {len(X_test):,}")

    # Reshape to (samples, seq_len, features=1) for LSTM
    X_train_t = torch.tensor(X_train).unsqueeze(-1)   # (N, 30, 1)
    y_train_t = torch.tensor(y_train).unsqueeze(-1)   # (N, 1)
    X_test_t  = torch.tensor(X_test).unsqueeze(-1)
    y_test_t  = torch.tensor(y_test).unsqueeze(-1)

    print(f"\nTensor shapes:")
    print(f"  X_train: {X_train_t.shape}  y_train: {y_train_t.shape}")
    print(f"  X_test : {X_test_t.shape}   y_test : {y_test_t.shape}")


    # ── PyTorch Dataset ───────────────────────────────────────────────────────────

    BATCH = 32
    train_loader = DataLoader(SalesDataset(X_train_t, y_train_t), batch_size=BATCH, shuffle=True)
    test_loader  = DataLoader(SalesDataset(X_test_t,  y_test_t),  batch_size=BATCH, shuffle=False)


    # ═══════════════════════════════════════════════════════════════════════════════
    # 7. LSTM Model
    # ═══════════════════════════════════════════════════════════════════════════════


    model = LSTMForecaster(input_size=1, hidden_size=64, num_layers=2, dropout=0.2).to(DEVICE)
    print(f"\nModel architecture:\n{model}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 8. Training with early stopping
    # ═══════════════════════════════════════════════════════════════════════════════
    criterion  = nn.MSELoss()
    optimizer  = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    EPOCHS       = 100
    PATIENCE     = 10      # early stopping patience
    best_val_loss = float("inf")
    patience_ctr  = 0
    train_losses  = []
    val_losses    = []

    print("\n-- Training ------------------------------------")

    for epoch in range(1, EPOCHS + 1):

        # — Train ——————————————————————————————————————————
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * len(xb)
        train_loss = running_loss / len(train_loader.dataset)

        # — Validation ————————————————————————————————————
        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb)
                val_running += criterion(pred, yb).item() * len(xb)
        val_loss = val_running / len(test_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        # — Log every 10 epochs ——————————————————————————
        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  lr={lr_now:.2e}")

        # — Early stopping ————————————————————————————————
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            # Save best weights in memory
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n  Early stopping triggered at epoch {epoch}.")
                break

    # Restore best weights
    model.load_state_dict(best_state)
    print(f"\nBest val_loss: {best_val_loss:.6f}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 9. Predictions on test set
    # ═══════════════════════════════════════════════════════════════════════════════
    model.eval()
    preds_list  = []
    actual_list = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            pred = model(xb).cpu().numpy().flatten()
            preds_list.extend(pred)
            actual_list.extend(yb.numpy().flatten())

    y_pred = np.array(preds_list)
    y_true = np.array(actual_list)

    import joblib
    sales_scaler = joblib.load(ROOT / "models/sales_scaler.pkl")
    y_pred = sales_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    y_true = sales_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()

    # Remove negative demand
    y_pred = np.maximum(y_pred, 0)

    print(f"\nPrediction array shapes  ->  y_true: {y_true.shape}  y_pred: {y_pred.shape}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 10. Evaluation metrics
    # ═══════════════════════════════════════════════════════════════════════════════

    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape_val = mape(y_true, y_pred)

    print("\n" + "=" * 45)
    print("  EVALUATION METRICS - LSTM (Store 1)")
    print("=" * 45)
    print(f"  MAE  : {mae:.6f}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  RMSE : {rmse:.6f}")
    print(f"  MAPE : {mape_val:.2f}%")
    print("=" * 45)


    # ═══════════════════════════════════════════════════════════════════════════════
    # 11. Visualization
    # ═══════════════════════════════════════════════════════════════════════════════
    os.makedirs(ROOT / "data/processed", exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # — Plot A: Actual vs Predicted —————————————————————————————————————
    ax = axes[0]
    ax.plot(y_true,  color="#4C72B0", linewidth=1,   label="Actual",    alpha=0.85)
    ax.plot(y_pred,  color="#C44E52", linewidth=1,   label="Predicted", alpha=0.85, linestyle="--")
    ax.set_title("Store 1 – Actual vs LSTM Predicted Sales (test set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Test sample index")
    ax.set_ylabel("Sales")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.text(0.01, 0.95,
            f"MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape_val:.1f}%",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # — Plot B: Training loss curve ——————————————————————————————————————
    ax2 = axes[1]
    ax2.plot(train_losses, label="Train loss", color="#4C72B0")
    ax2.plot(val_losses,   label="Val loss",   color="#C44E52", linestyle="--")
    ax2.set_title("Training & Validation Loss (MSE)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE Loss")
    ax2.legend(framealpha=0.9)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plot_path = ROOT / "data/processed/lstm_actual_vs_predicted.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot -> {plot_path}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 12. Save model
    # ═══════════════════════════════════════════════════════════════════════════════
    os.makedirs(ROOT / "models", exist_ok=True)
    model_path = ROOT / "models/lstm_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved model -> {model_path}")


    # ═══════════════════════════════════════════════════════════════════════════════
    # 13. Save predictions
    # ═══════════════════════════════════════════════════════════════════════════════
    forecast_df = pd.DataFrame({
        "actual":    y_true,
        "predicted": y_pred,
        "error":     y_true - y_pred,
    })
    csv_path = ROOT / "data/processed/lstm_forecast.csv"
    forecast_df.to_csv(csv_path, index=False)
    print(f"Saved predictions -> {csv_path}")
    print(f"\nRows: {len(forecast_df):,}  |  Columns: {forecast_df.shape[1]}")


if __name__ == "__main__":
    main()
