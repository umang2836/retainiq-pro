from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel,Field
from typing import Literal
import pandas as pd,joblib
from src.dataset import ROOT,FEATURES
app=FastAPI(title="RetainIQ Pro",version="3.0")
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
