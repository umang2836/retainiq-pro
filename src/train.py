import json,sqlite3
from contextlib import closing
import joblib,pandas as pd,numpy as np,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,brier_score_loss,roc_curve,precision_recall_curve
from sklearn.inspection import permutation_importance
from src.dataset import ROOT,FEATURES,TARGET,SOURCE,load_data

def split(data):
    # Same feature profiles stay in the same fold, including repeated rows.
    groups=pd.util.hash_pandas_object(data[FEATURES],index=False)
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(data,data[TARGET],groups))
    test=folds[0][1]; val=folds[1][1]
    tr=np.setdiff1d(np.arange(len(data)),np.r_[test,val])
    return tr,val,test

def evaluate(y,p):
    c=p>=.5
    return dict(roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),accuracy=float(accuracy_score(y,c)),precision=float(precision_score(y,c,zero_division=0)),recall=float(recall_score(y,c,zero_division=0)),f1=float(f1_score(y,c,zero_division=0)),brier=float(brier_score_loss(y,p)),confusion_matrix=confusion_matrix(y,c,labels=[0,1]).tolist())

def train():
    d=load_data()
    tr,val,test=split(d)
    models={"Logistic regression":LogisticRegression(max_iter=2000,random_state=42),
            "Random forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=5,n_jobs=2,random_state=42)}
    def fit(name,idx):
        return Pipeline([("scale",StandardScaler()),("model",models[name])]).fit(d.iloc[idx][FEATURES],d.iloc[idx][TARGET])
    comparison={name:evaluate(d.iloc[val][TARGET],fit(name,tr).predict_proba(d.iloc[val][FEATURES])[:,1]) for name in models}
    winner=max(comparison,key=lambda n:comparison[n]["roc_auc"])
    model=fit(winner,np.r_[tr,val])
    held=d.iloc[test].copy()
    p=model.predict_proba(held[FEATURES])[:,1]
    held["churn_probability"]=p
    held["expected_value_at_risk"]=held.customer_value*p
    report={"data_origin":"UCI Iranian Churn (real historical telecom records)","source":SOURCE,
            "rows":len(d),"seed":42,"sklearn_version":sklearn.__version__,"selected_model":winner,
            "split":{"train":len(tr),"validation":len(val),"test":len(test)},
            "observed_test_churn_rate":float(held[TARGET].mean()),"validation":comparison,
            "test":evaluate(held[TARGET],p),"threshold":.5,"features":FEATURES,
            "excluded_features":["age","age_group","status","customer_value"],
            "identical_full_rows_after_first":int(d.drop(columns="record_id").duplicated().sum())}
    out=ROOT/"artifacts";out.mkdir(exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    joblib.dump(model,out/"model.joblib")
    held.to_csv(out/"holdout_scores.csv",index=False)
    fpr,tpr,_=roc_curve(held[TARGET],p)
    pd.DataFrame(dict(false_positive_rate=fpr,true_positive_rate=tpr)).to_csv(out/"roc.csv",index=False)
    pr,rec,_=precision_recall_curve(held[TARGET],p)
    pd.DataFrame(dict(recall=rec,precision=pr)).to_csv(out/"pr.csv",index=False)
    imp=permutation_importance(model,held[FEATURES],held[TARGET],scoring="roc_auc",n_repeats=5,random_state=42,n_jobs=2)
    pd.DataFrame(dict(feature=FEATURES,mean_auc_drop=imp.importances_mean,std_auc_drop=imp.importances_std)).sort_values("mean_auc_drop",ascending=False).to_csv(out/"importance.csv",index=False)
    with closing(sqlite3.connect(out/"retainiq.db")) as db, db:
        d.to_sql("customers",db,if_exists="replace",index=False)
        held.to_sql("holdout_scores",db,if_exists="replace",index=False)
        db.executescript((ROOT/"sql/schema.sql").read_text())
    print(json.dumps(report,indent=2))
if __name__=="__main__":train()
