import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_RESULTS_FILE = os.path.join(BASE_DIR, "reports", "final_results_summary.csv")
BACKTEST_FILE = os.path.join(BASE_DIR, "data", "processed", "backtest_results.csv")
EXTERNAL_VAL_FILE = os.path.join(BASE_DIR, "reports", "external_validation_results.csv")

def get_project_metrics():
    try:
        metrics = {
            "forecast_mae": 0.0,
            "forecast_rmse": 0.0,
            "revenue_lift": 0.0,
            "total_revenue": 0.0,
            "best_multiplier": 1.2  # Placeholder default
        }
        
        # Try to read final_results_summary.csv first
        if os.path.exists(FINAL_RESULTS_FILE):
            df = pd.read_csv(FINAL_RESULTS_FILE)
            if not df.empty and 'Metric' in df.columns and 'Value' in df.columns:
                metrics_dict = dict(zip(df['Metric'], df['Value']))
                
                def parse_number(val):
                    if isinstance(val, str):
                        # Remove $, %, and commas
                        val = val.replace('$', '').replace(',', '').replace('%', '').strip()
                        # Extract the first float-like substring if there is extra text (like "Dynamic (Avg: 0.95x)")
                        import re
                        match = re.search(r"[-+]?\d*\.\d+|\d+", val)
                        if match:
                            return float(match.group())
                    try:
                        return float(val)
                    except (ValueError, TypeError):
                        return 0.0

                metrics["forecast_mae"] = parse_number(metrics_dict.get('Forecast MAE', 0.0))
                metrics["forecast_rmse"] = parse_number(metrics_dict.get('Forecast RMSE', 0.0))
                metrics["revenue_lift"] = parse_number(metrics_dict.get('Revenue Lift %', 0.0))  # Corrected key to match CSV
                metrics["total_revenue"] = parse_number(metrics_dict.get('Total Revenue', 0.0))
                metrics["best_multiplier"] = parse_number(metrics_dict.get('Best Multiplier', 1.2))
                return metrics
                
        # Fallback to piecing it together from other files
        if os.path.exists(BACKTEST_FILE):
            df_b = pd.read_csv(BACKTEST_FILE)
            dqn_row = df_b[df_b['Strategy'].str.contains('DQN', na=False, case=False)]
            if not dqn_row.empty:
                metrics["total_revenue"] = float(dqn_row['Total_Revenue'].values[0])
                lift_col = next((col for col in df_b.columns if 'lift' in col.lower()), None)
                if lift_col:
                    metrics["revenue_lift"] = float(dqn_row[lift_col].values[0])
        
        if os.path.exists(EXTERNAL_VAL_FILE):
            df_v = pd.read_csv(EXTERNAL_VAL_FILE)
            if not df_v.empty:
                metrics["forecast_mae"] = float(df_v['MAE'].values[0])
                metrics["forecast_rmse"] = float(df_v['RMSE'].values[0])
                
        return metrics
    except Exception as e:
        print(f"Error getting project metrics: {e}")
        return {"error": str(e)}
