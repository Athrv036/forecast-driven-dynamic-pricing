import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_FILE = os.path.join(BASE_DIR, "reports", "external_dataset_summary.csv")

def get_validation_summary():
    try:
        if not os.path.exists(VALIDATION_FILE):
            return {"error": "File not found"}
            
        import numpy as np
        df = pd.read_csv(VALIDATION_FILE)
        df = df.replace({np.nan: None})
        # Using the exact Dataset names from the CSV
        retail = df[df['Dataset'].str.contains('Retail', na=False, case=False)].to_dict(orient="records")
        instacart = df[df['Dataset'].str.contains('Instacart', na=False, case=False)].to_dict(orient="records")
        
        return {
            "retail_metrics": retail[0] if retail else {},
            "instacart_metrics": instacart[0] if instacart else {}
        }
    except Exception as e:
        print(f"Error reading validation file: {e}")
        return {"error": str(e)}
