import json
import joblib
import pandas as pd
import streamlit as st
import altair as alt
from src.dataset import ROOT,FEATURES,SOURCE
from src.analytics import load_portfolio,scenario

st.set_page_config(page_title="RetainIQ | Real Telecom Churn",page_icon="◉",layout="wide")
st.title("RetainIQ")
st.caption("Real telecom customer churn & value-risk intelligence")
st.info("Historical UCI Iranian Churn dataset • 3,150 records. Customer value is a calculated measure with unspecified units, not currency or monthly revenue. Predictions and outreach scenarios are not measured retention outcomes.")
st.markdown(f"[Dataset: UCI Iranian Churn]({SOURCE}) · CC BY 4.0")
@st.cache_data
def get_data():return load_portfolio()
@st.cache_data
def get_report():return json.loads((ROOT/"artifacts/metrics.json").read_text())
@st.cache_resource
def get_model():return joblib.load(ROOT/"artifacts/model.joblib")
data=get_data(); report=get_report()
data["plan"]=data.tariff_plan.map({1:"Pay as you go",2:"Contractual"})
data["complaint"]=data.complaints.map({0:"No complaint",1:"Complaint"})
st.sidebar.header("Portfolio filters")
plans=st.sidebar.multiselect("Tariff plan",sorted(data.plan.unique()),default=sorted(data.plan.unique()))
complaints=st.sidebar.multiselect("Complaint history",sorted(data.complaint.unique()),default=sorted(data.complaint.unique()))
d=data[data.plan.isin(plans)&data.complaint.isin(complaints)]
p,q,m,s=st.tabs(["Portfolio","Retention queue","Model evaluation","Score a customer"])
def units(x):return f"{x:,.1f}"
with p:
    if d.empty:st.warning("No records match the filters.")
    else:
        a,b,c,e=st.columns(4)
        a.metric("Holdout records",f"{len(d):,}")
        b.metric("Customer value (units)",units(d.customer_value.sum()))
        c.metric("Observed churn",f"{d.churn.mean():.1%}")
        e.metric("Expected value at risk",units(d.expected_value_at_risk.sum()))
        l,r=st.columns(2)
        with l:
            st.subheader("Value exposure by tariff")
            g=d.groupby("plan",as_index=False).expected_value_at_risk.sum()
            st.altair_chart(alt.Chart(g).mark_bar(color="#126E65").encode(x=alt.X("plan:N",title=None,axis=alt.Axis(labelAngle=0)),y=alt.Y("expected_value_at_risk:Q",title="Value units",axis=alt.Axis(format=",.0f")),tooltip=["plan",alt.Tooltip("expected_value_at_risk:Q",format=",.1f")]).properties(height=260),width="stretch")
        with r:
            st.subheader("Observed vs predicted churn")
            g=d.groupby("plan",as_index=False).agg(Observed=("churn","mean"),Predicted=("churn_probability","mean")).melt(id_vars="plan",var_name="Measure",value_name="Rate")
            st.altair_chart(alt.Chart(g).mark_bar().encode(x=alt.X("plan:N",title=None,axis=alt.Axis(labelAngle=0)),xOffset="Measure:N",y=alt.Y("Rate:Q",axis=alt.Axis(format="%")),color="Measure:N",tooltip=["plan","Measure",alt.Tooltip("Rate:Q",format=".1%")]).properties(height=260),width="stretch")
        st.subheader("Segment performance")
        g=d.groupby(["plan","complaint"],as_index=False).agg(Records=("record_id","size"),Actual_churn=("churn","mean"),Predicted_churn=("churn_probability","mean"),Value_units=("customer_value","sum"),Value_at_risk=("expected_value_at_risk","sum"))
        st.dataframe(g,hide_index=True,column_config={"Actual_churn":st.column_config.NumberColumn(format="percent"),"Predicted_churn":st.column_config.NumberColumn(format="percent"),"Value_units":st.column_config.NumberColumn(format="localized"),"Value_at_risk":st.column_config.NumberColumn(format="localized")})
with q:
    st.subheader("Prioritize retention outreach")
    threshold=st.slider("Minimum probability",0.,1.,.5,.05)
    capacity=st.number_input("Maximum outreach records",0,len(data),100)
    prevent=st.slider("Assumed fraction of expected churn prevented",0.,1.,.2,.05)
    selected,eligible,preserved=scenario(d,threshold,capacity,prevent)
    a,b,c=st.columns(3)
    a.metric("Selected / eligible",f"{len(selected)} / {eligible}")
    b.metric("Expected value at risk (units)",units(selected.expected_value_at_risk.sum()))
    c.metric("Scenario value preserved (units)",units(preserved))
    st.caption("Value units are not dollars. Preservation is hypothetical and assumes a uniform intervention effect, not observed causal lift.")
    cols=["record_id","plan","complaint","customer_value","churn_probability","expected_value_at_risk"]
    st.dataframe(selected[cols],hide_index=True)
    st.download_button("Download outreach queue",selected[cols].to_csv(index=False),"retention_queue.csv","text/csv")
with m:
    st.subheader(report["selected_model"])
    st.caption("Model selected by validation ROC-AUC; repeated feature profiles grouped into the same split. Global model results do not change with portfolio filters.")
    t=report["test"]
    a,b,c,e=st.columns(4)
    a.metric("ROC-AUC",f"{t['roc_auc']:.3f}");b.metric("Average precision",f"{t['average_precision']:.3f}")
    c.metric("Precision @ 0.50",f"{t['precision']:.1%}");e.metric("Recall @ 0.50",f"{t['recall']:.1%}")
    st.write(f"Accuracy {t['accuracy']:.1%} • F1 {t['f1']:.3f} • Brier score {t['brier']:.3f}")
    st.write("Split:",report["split"])
    st.dataframe(pd.DataFrame(report["validation"]).T.drop(columns="confusion_matrix").round(3))
    l,r=st.columns(2)
    with l:
        st.subheader("ROC curve")
        st.line_chart(pd.read_csv(ROOT/"artifacts/roc.csv"),x="false_positive_rate",y="true_positive_rate")
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(t["confusion_matrix"],index=["Actual retained","Actual churn"],columns=["Predicted retained","Predicted churn"]))
    with r:
        st.subheader("Precision-recall curve")
        st.line_chart(pd.read_csv(ROOT/"artifacts/pr.csv").sort_values("recall"),x="recall",y="precision")
        st.subheader("Permutation importance")
        st.bar_chart(pd.read_csv(ROOT/"artifacts/importance.csv").set_index("feature").mean_auc_drop)
    st.caption("Age, age group, prior status and calculated customer value are excluded from training. Feature importance is an association, not causal evidence.")
with s:
    st.subheader("Score a hypothetical telecom customer")
    with st.form("score"):
        a,b,c=st.columns(3)
        with a:
            failures=st.number_input("Call failures",0,36,8)
            complaint=st.checkbox("Complaint filed",False)
            tenure=st.number_input("Subscription length (months)",3,47,32)
        with b:
            charge=st.number_input("Charge band (ordinal)",0,10,1)
            seconds=st.number_input("Call seconds",0,17090,4000)
            calls=st.number_input("Number of calls",0,255,70)
        with c:
            sms=st.number_input("Number of SMS",0,522,40)
            distinct=st.number_input("Distinct called numbers",0,97,20)
            plan=st.selectbox("Tariff plan",["Pay as you go","Contractual"])
        submitted=st.form_submit_button("Calculate churn risk")
    if submitted:
        row=pd.DataFrame([[failures,int(complaint),tenure,charge,seconds,calls,sms,distinct,1 if plan=="Pay as you go" else 2]],columns=FEATURES)
        probability=float(get_model().predict_proba(row)[0,1])
        st.metric("Predicted churn probability",f"{probability:.1%}")
        st.progress(probability)
        st.caption("Uses the historical three-month planning gap specified by UCI; not a live production prediction.")
