import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKTEST_FILE = os.path.join(BASE_DIR, "data", "processed", "backtest_results.csv")

def get_backtest_summary():
    try:
        if not os.path.exists(BACKTEST_FILE):
            return {"error": "File not found"}
            
        df = pd.read_csv(BACKTEST_FILE)
        dqn_row = df[df['Strategy'].str.contains('DQN', na=False, case=False)]
        static_row = df[df['Strategy'] == 'Static (1.0x)']
        
        dqn_revenue = dqn_row['Total_Revenue'].values[0] if not dqn_row.empty else 0
        static_revenue = static_row['Total_Revenue'].values[0] if not static_row.empty else 0
        
        # Look for the exact column name 'Revenue_Lift_%_vs_Static' or similar
        lift_col = next((col for col in df.columns if 'lift' in col.lower()), None)
        revenue_lift = dqn_row[lift_col].values[0] if not dqn_row.empty and lift_col else 0
        
        return {
            "dqn_revenue": float(dqn_revenue),
            "static_revenue": float(static_revenue),
            "revenue_lift_percentage": float(revenue_lift)
        }
    except Exception as e:
        print(f"Error reading backtest file: {e}")
        return {"error": str(e)}
