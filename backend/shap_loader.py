import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAP_FILE = os.path.join(BASE_DIR, "reports", "shap", "feature_importance.csv")

def get_shap_summary():
    try:
        if not os.path.exists(SHAP_FILE):
            return []
        df = pd.read_csv(SHAP_FILE)
        return df.to_dict(orient="records")
    except Exception as e:
        print(f"Error reading SHAP file: {e}")
        return []
