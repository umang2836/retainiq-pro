"""Read the original CC BY 4.0 UCI data; no synthetic customers."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SOURCE="https://doi.org/10.24432/C5JW3Z"
FEATURES=["call_failures","complaints","tenure_months","charge_band","seconds_used",
          "call_count","sms_count","distinct_numbers","tariff_plan"]
TARGET="churn"
def load_data():
    raw=pd.read_csv(ROOT/"data/Customer Churn.csv")
    raw.columns=["call_failures","complaints","tenure_months","charge_band","seconds_used",
                 "call_count","sms_count","distinct_numbers","age_group","tariff_plan",
                 "status","age","customer_value","churn"]
    if raw.isna().any().any(): raise ValueError("Unexpected missing values")
    raw.insert(0,"record_id",[f"UCI-{i+1:05d}" for i in range(len(raw))])
    return raw
