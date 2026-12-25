import json
import os
import joblib
import pandas as pd
import streamlit as st
import altair as alt
from src.dataset import ROOT,FEATURES,SOURCE
from src.analytics import load_portfolio,scenario
from src.intelligence import evidence,recommendations,executive_report,explain_prediction,offline_answer
from src.gemini import ask_gemini,DEFAULT_MODEL

st.set_page_config(page_title="RetainIQ AI 4.0 | Telecom Intelligence",page_icon="◉",layout="wide")
st.title("RetainIQ AI 4.0")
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
p,q,m,s,advisor,brief=st.tabs(["Portfolio","Retention queue","Model evaluation","Score a customer","AI analyst","Executive brief"])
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
        explanation=explain_prediction(get_model(),row)
        probability=explanation["probability"]
        st.metric("Predicted churn probability",f"{probability:.1%}")
        st.progress(probability)
        st.caption("Uses the historical three-month planning gap specified by UCI; not a live production prediction.")

        st.subheader("Explain this prediction")
        st.caption(explanation["reference_method"]+". "+explanation["limitations"])
        ex=pd.DataFrame(explanation["features"])
        st.bar_chart(ex.set_index("feature").risk_change_pp)
        st.caption("Positive bars: replacing this input with the reference lowers predicted risk. Negative bars: it raises predicted risk. Units: percentage points.")
        st.dataframe(ex,hide_index=True,column_config={"reference_probability":st.column_config.NumberColumn(format="percent"),"risk_change_pp":st.column_config.NumberColumn(format="%.2f")})
snapshot=evidence(d,report,threshold,capacity,prevent)
with advisor:
    st.subheader("Conversational business analyst")
    st.caption("Grounded in the current filtered portfolio, retention settings and global held-out model metrics.")
    if snapshot is None:
        st.warning("No records match the filters. Select records before asking questions.")
    else:
        mode=st.radio("Analysis mode",["Offline evidence","Gemini AI"],horizontal=True)
        api_key=""; model=DEFAULT_MODEL; consent=False
        if mode=="Gemini AI":
            st.warning("Gemini receives the current aggregate evidence and your question. Do not enter private information in prompts. Generated answers need review. API usage may incur charges.")
            # Prefer a session key on a public app. Server key is an explicit operator configuration.
            key_input=st.text_input("Gemini API key (session only)",type="password",key="gemini_session_key")
            api_key=key_input or os.environ.get("GEMINI_API_KEY","")
            model=st.text_input("Gemini model",value=os.environ.get("GEMINI_MODEL",DEFAULT_MODEL))
            consent=st.checkbox("I agree to send aggregate evidence and my questions to Gemini")
        current_scope=json.dumps(snapshot,sort_keys=True)
        if st.session_state.get("advisor_scope")!=current_scope:
            st.session_state["advisor_scope"]=current_scope
            st.session_state["advisor_history"]=[]
        history=st.session_state.setdefault("advisor_history",[])
        with st.form("advisor_question",clear_on_submit=True):
            question=st.text_input("Ask about churn, high-risk segments, outreach or model performance",max_chars=1000)
            ask=st.form_submit_button("Ask analyst")
        if ask:
            if not question.strip():st.warning("Enter a question.")
            elif mode=="Gemini AI" and (not api_key or not consent):
                st.warning("Configure a Gemini key and consent, or use Offline evidence.")
            else:
                try:
                    if mode=="Gemini AI":
                        answer=ask_gemini(question,snapshot,api_key,model,[x["question"] for x in history])
                        origin="Gemini-generated • verify against evidence"
                    else:
                        answer=offline_answer(question,snapshot);origin="Deterministic offline evidence"
                    history.append({"question":question,"answer":answer,"origin":origin})
                    st.session_state["advisor_history"]=history[-10:]
                except (ValueError,RuntimeError) as exc:
                    st.warning(str(exc))
                    if mode=="Gemini AI":
                        history.append({"question":question,"answer":offline_answer(question,snapshot),
                                        "origin":"Offline fallback • Gemini did not complete the request"})
                        st.session_state["advisor_history"]=history[-10:]
        for item in st.session_state["advisor_history"]:
            with st.chat_message("user"):st.text(item["question"])
            with st.chat_message("assistant"):
                st.caption(item["origin"]);st.text(item["answer"])
        with st.expander("Evidence sent to Gemini (aggregate only)"):st.json(snapshot)
with brief:
    st.subheader("Executive report & retention recommendations")
    if snapshot is None:st.warning("No records match the filters.")
    else:
        st.caption("Actions are evidence-based proposals for controlled pilots, not measured interventions.")
        for rec in recommendations(snapshot):
            with st.container(border=True):
                st.markdown(f"**{rec['priority']} · [{rec['evidence']}]**")
                st.write(rec["finding"]);st.write(rec["action"])
        report_text=executive_report(snapshot)
        st.markdown(report_text)
        st.download_button("Download executive brief",report_text,"retainiq_executive_brief.md","text/markdown")
