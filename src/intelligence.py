"""Deterministic evidence and decision support; no network calls."""
import json
from functools import lru_cache
import pandas as pd
from src.dataset import ROOT,FEATURES,load_data
from src.analytics import scenario

MIN_SEGMENT=5
@lru_cache(maxsize=1)
def reference_values():
    # Use only the original train+validation profiles, excluding held-out records.
    from src.train import split
    d=load_data()
    tr,val,_=split(d)
    ref=d.iloc[list(tr)+list(val)][FEATURES]
    return {f:int(ref[f].mode().iloc[0]) if f in {"tariff_plan","complaints"} else int(ref[f].median()) for f in FEATURES}

def explain_prediction(model,row):
    """One-feature-at-a-time sensitivity to a reference profile. Not SHAP or causal."""
    x=row[FEATURES].iloc[[0]].copy()
    baseline=float(model.predict_proba(x)[0,1])
    ref=reference_values()
    variants=pd.concat([x.assign(**{f:ref[f]}) for f in FEATURES],ignore_index=True)
    probabilities=model.predict_proba(variants[FEATURES])[:,1]
    items=[]
    for f,p in zip(FEATURES,probabilities):
        items.append({"feature":f,"input":int(x[f].iloc[0]),"reference":ref[f],
                      "reference_probability":float(p),"risk_change_pp":100*(baseline-float(p))})
    return {"probability":baseline,"reference_method":"Train+validation median or binary mode; replace one feature, keep others fixed",
            "limitations":"Sensitivity only; not additive, not causal, not a treatment recommendation. Reference combinations may be unrealistic.",
            "features":sorted(items,key=lambda a:abs(a["risk_change_pp"]),reverse=True)}

def evidence(df,report,threshold=.5,capacity=100,prevention=.2):
    """Build a bounded aggregate snapshot. No raw customers, age, record IDs or individual predictions."""
    if df.empty: return None
    n=len(df)
    selected,eligible,preserved=scenario(df,threshold,capacity,prevention)
    by=[]
    for (tariff,complaint),g in df.groupby(["tariff_plan","complaints"],sort=True):
        if len(g)<MIN_SEGMENT:continue
        by.append({"id":f"S{int(tariff)}{int(complaint)}","tariff":"Pay as you go" if tariff==1 else "Contractual",
                   "complaints":"Complaint" if complaint==1 else "No complaint","records":len(g),
                   "observed_churn_rate":round(float(g.churn.mean()),6),"mean_predicted_risk":round(float(g.churn_probability.mean()),6),
                   "value_at_risk_units":round(float(g.expected_value_at_risk.sum()),2)})
    by.sort(key=lambda x:x["value_at_risk_units"],reverse=True)
    model=report["test"]
    return {"scope":"Filtered historical held-out records; test model results are global, not filter-specific",
            "portfolio":{"id":"P1","records":n,"observed_churn_rate":round(float(df.churn.mean()),6),
                         "mean_predicted_risk":round(float(df.churn_probability.mean()),6),
                         "customer_value_units":round(float(df.customer_value.sum()),2),
                         "value_at_risk_units":round(float(df.expected_value_at_risk.sum()),2)},
            "segments":by,"suppressed_segments":int(df.groupby(["tariff_plan","complaints"]).ngroups-len(by)),
            "scenario":{"id":"Q1","threshold":float(threshold),"capacity":int(capacity),"assumed_prevention_fraction":float(prevention),
                        "eligible":eligible,"selected":len(selected),"selected_value_at_risk_units":round(float(selected.expected_value_at_risk.sum()),2),
                        "hypothetical_value_preserved_units":round(preserved,2)},
            "model":{"id":"M1","name":report["selected_model"],"test_records":report["split"]["test"],
                     "roc_auc":round(model["roc_auc"],6),"accuracy":round(model["accuracy"],6),
                     "precision_at_0_5":round(model["precision"],6),"recall_at_0_5":round(model["recall"],6)},
            "limits":["Value units have no documented currency; not revenue or MRR.",
                      "Scenario prevention fraction is an assumption, not observed treatment lift.",
                      "Historical grouped holdout results are not future production accuracy.",
                      "Segments with fewer than five records are suppressed; associations are not causal."]}

def recommendations(snapshot):
    if snapshot is None:return []
    segments=snapshot["segments"]
    out=[]
    if segments:
        top=segments[0]
        out.append({"priority":"High","evidence":top["id"],"finding":f"{top['tariff']} / {top['complaints']}: {top['value_at_risk_units']:,.2f} expected value units at risk across {top['records']} records.",
                    "action":"Review high-risk cases in this segment first; test a targeted service outreach against a holdout group."})
        complaint=[x for x in segments if x["complaints"]=="Complaint"]
        if complaint:
            c=max(complaint,key=lambda x:x["mean_predicted_risk"])
            out.append({"priority":"Investigate","evidence":c["id"],"finding":f"Mean predicted churn risk {c['mean_predicted_risk']:.1%} among {c['records']} complaint records.",
                        "action":"Investigate complaint resolution and repeat-contact friction; measure outcomes in a controlled pilot."})
    q=snapshot["scenario"]
    out.append({"priority":"Capacity","evidence":"Q1","finding":f"{q['selected']} selected out of {q['eligible']} eligible under probability threshold {q['threshold']:.0%}.",
                "action":"Pilot the prioritized queue; log contact cost and actual retention before scaling."})
    return out

def executive_report(snapshot):
    if snapshot is None:return "No records match the current filters."
    p,q,m=snapshot["portfolio"],snapshot["scenario"],snapshot["model"]
    lines=["# RetainIQ AI 4.0 — Executive Brief","Historical filtered holdout • value units, not revenue","",
           "## Portfolio [P1]",f"- Records: {p['records']:,}",f"- Observed churn: {p['observed_churn_rate']:.1%}",
           f"- Mean predicted churn risk: {p['mean_predicted_risk']:.1%}",f"- Expected customer value at risk: {p['value_at_risk_units']:,.2f} units",
           "","## Retention pilot [Q1]",f"- Selected / eligible: {q['selected']} / {q['eligible']}",f"- Assumed prevention: {q['assumed_prevention_fraction']:.0%}",
           f"- Hypothetical value preserved: {q['hypothetical_value_preserved_units']:,.2f} units","",
           "## Evidence-based recommendations"]
    for r in recommendations(snapshot):lines.append(f"- [{r['evidence']}] {r['finding']} {r['action']}")
    lines.extend(["","## Global model evaluation [M1]",f"- {m['name']}, {m['test_records']} test records",f"- ROC-AUC: {m['roc_auc']:.3f}; accuracy: {m['accuracy']:.2%}; recall: {m['recall_at_0_5']:.1%}","","## Limitations",*["- "+x for x in snapshot["limits"]]])
    return "\n".join(lines)

def offline_answer(question,snapshot):
    """Useful deterministic fallback, not a language model."""
    if snapshot is None:return "No records match the current filters."
    q=question.lower();p=snapshot["portfolio"];m=snapshot["model"];s=snapshot["scenario"]
    if any(x in q for x in ("accuracy","model","roc","recall","precision")):
        return f"[M1] {m['name']} test ROC-AUC {m['roc_auc']:.3f}, accuracy {m['accuracy']:.2%}, recall {m['recall_at_0_5']:.1%} on {m['test_records']} historical records."
    if any(x in q for x in ("recommend","strategy","action","segment","retention","priority")):
        return "\n".join(f"[{x['evidence']}] {x['finding']} {x['action']}" for x in recommendations(snapshot))
    if any(x in q for x in ("save","preserv","scenario","outreach","eligible")):
        return f"[Q1] {s['selected']} of {s['eligible']} eligible selected; {s['hypothetical_value_preserved_units']:,.2f} value units hypothetically preserved at an assumed {s['assumed_prevention_fraction']:.0%}. This is not measured lift."
    if any(x in q for x in ("churn","risk","value","record","overview","summary","portfolio")):
        return f"[P1] {p['records']} records, observed churn {p['observed_churn_rate']:.1%}, mean predicted probability {p['mean_predicted_risk']:.1%}, expected value at risk {p['value_at_risk_units']:,.2f} units (not currency)."
    return "Offline mode understands portfolio, churn, model quality, recommended actions and outreach scenarios. For other questions use Gemini, if configured."
