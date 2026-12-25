from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel,Field
from typing import Literal
import pandas as pd,joblib
from src.dataset import ROOT,FEATURES
from src.analytics import load_portfolio
from src.intelligence import explain_prediction,evidence,executive_report
import json
app=FastAPI(title="RetainIQ AI 4.0",version="4.0")
class Customer(BaseModel):
    call_failures:int=Field(ge=0,le=36)
    complaints:Literal[0,1]
    tenure_months:int=Field(ge=3,le=47)
    charge_band:int=Field(ge=0,le=10)
    seconds_used:int=Field(ge=0,le=17090)
    call_count:int=Field(ge=0,le=255)
    sms_count:int=Field(ge=0,le=522)
    distinct_numbers:int=Field(ge=0,le=97)
    tariff_plan:Literal[1,2]
class Batch(BaseModel):
    customers:list[Customer]=Field(min_length=1,max_length=1000)
@lru_cache
def model():return joblib.load(ROOT/"artifacts/model.joblib")
def probabilities(customers):
    frame=pd.DataFrame([x.model_dump() for x in customers])[FEATURES]
    return model().predict_proba(frame)[:,1].tolist()
@app.get("/health")
def health():return {"status":"ok"}
@app.post("/predict")
def score(c:Customer):return {"churn_probability":probabilities([c])[0]}
@app.post("/batch")
def batch(b:Batch):return {"probabilities":probabilities(b.customers)}

@app.post("/explain")
def explain(c:Customer):
    return explain_prediction(model(),pd.DataFrame([c.model_dump()]))
@app.get("/executive-report")
def brief():
    # Local-only deterministic reporting endpoint; paid Gemini calls intentionally not exposed.
    report=json.loads((ROOT/"artifacts/metrics.json").read_text())
    snap=evidence(load_portfolio(),report)
    return {"evidence":snap,"report_markdown":executive_report(snap)}
