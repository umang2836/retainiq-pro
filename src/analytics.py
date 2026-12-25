import sqlite3,pandas as pd
from contextlib import closing
from src.dataset import ROOT
def load_portfolio():
    with closing(sqlite3.connect(ROOT/"artifacts/retainiq.db")) as db:
        return pd.read_sql_query("SELECT * FROM holdout_scores",db)
def scenario(df,threshold=.5,capacity=100,prevention=.2):
    if not (0<=threshold<=1 and capacity>=0 and 0<=prevention<=1):raise ValueError("Invalid scenario inputs")
    eligible=df[df.churn_probability>=threshold]
    selected=eligible.sort_values(["expected_value_at_risk","record_id"],ascending=[False,True]).head(int(capacity))
    return selected,len(eligible),float(selected.expected_value_at_risk.sum()*prevention)
