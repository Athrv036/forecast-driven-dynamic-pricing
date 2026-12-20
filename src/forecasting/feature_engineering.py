"""
feature_engineering.py
-----------------------
Prepares a cleaned and feature-engineered dataset from the Rossmann Store Sales
raw data. Output is saved to data/processed/features.csv.
"""

# ── 1. Imports ──────────────────────────────────────────────────────────────
from src.paths import ROOT
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler


def main():
    # ── 2. Load raw data ─────────────────────────────────────────────────────────
    print("Loading data...")
    train  = pd.read_csv(ROOT / "data/raw/train.csv", low_memory=False)
    store  = pd.read_csv(ROOT / "data/raw/store.csv")


    # ── 3. Merge on Store ─────────────────────────────────────────────────────────
    df = pd.merge(train, store, on="Store", how="left")
    print(f"Merged shape: {df.shape}")


    # ── 4. Convert Date to datetime ───────────────────────────────────────────────
    df["Date"] = pd.to_datetime(df["Date"])


    # ── 5. Filter: keep only open days ───────────────────────────────────────────
    df = df[df["Open"] == 1].copy()
    print(f"After open-filter shape: {df.shape}")


    # ── 6. Sort by Store and Date ─────────────────────────────────────────────────
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)


    # ── 7. Time-based features ────────────────────────────────────────────────────
    df["day_of_week"]  = df["Date"].dt.dayofweek          # 0 = Monday
    df["month"]        = df["Date"].dt.month
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)


    # ── 8. Lag features (per Store) ───────────────────────────────────────────────
    # Shift Sales within each Store group so we don't bleed across stores.
    print("Creating lag features...")
    for lag in [1, 7, 30]:
        df[f"lag_{lag}"] = df.groupby("Store")["Sales"].shift(lag)


    # ── 9. Rolling statistics (per Store) ────────────────────────────────────────
    print("Creating rolling features...")
    for window in [7, 30]:
        # min_periods=1 avoids NaN for the first few rows of each store, but we
        # will still drop rows produced by the lag features below.
        grp = df.groupby("Store")["Sales"]
        df[f"rolling_mean_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )


    # ── 10. Handle missing values ─────────────────────────────────────────────────
    # Lag features introduce NaN at the start of each store's history.
    # Drop those rows so every row is complete.
    lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("rolling_")]
    before   = len(df)
    df.dropna(subset=lag_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Dropped {before - len(df):,} rows with NaN in lag/rolling columns.")


    # ── 11. Scale numeric columns (except Store and Date) ────────────────────────
    import joblib

    exclude     = {"Store", "Date"}
    num_cols    = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_scale = [c for c in num_cols if c not in exclude]

    # Scale Sales separately and save the scaler
    sales_scaler = RobustScaler()
    df[["Sales"]] = sales_scaler.fit_transform(df[["Sales"]])

    os.makedirs(ROOT / "models", exist_ok=True)
    joblib.dump(sales_scaler, ROOT / "models/sales_scaler.pkl")
    print("Saved sales_scaler.pkl")

    # Scale other columns
    other_cols = [c for c in cols_to_scale if c != "Sales"]
    if other_cols:
        scaler = RobustScaler()
        df[other_cols] = scaler.fit_transform(df[other_cols])

    print(f"Scaled Sales and {len(other_cols)} other numeric columns with RobustScaler.")


    # ── 12. Save output ───────────────────────────────────────────────────────────
    os.makedirs(ROOT / "data/processed", exist_ok=True)
    out_path = ROOT / "data/processed/features.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved processed dataset -> {out_path}")


    # ── 13. Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*45}")
    print(f"  Rows    : {len(df):,}")
    print(f"  Columns : {df.shape[1]}")
    print(f"  Memory  : {df.memory_usage(deep=True).sum() / 1_048_576:.2f} MB")
    print(f"{'='*45}")


if __name__ == "__main__":
    main()
