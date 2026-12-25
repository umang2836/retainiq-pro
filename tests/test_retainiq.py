import unittest,json,sqlite3
from contextlib import closing
import pandas as pd,numpy as np,joblib
from sklearn.metrics import roc_auc_score
from src.dataset import ROOT,FEATURES,TARGET,load_data
from src.train import split
from src.analytics import load_portfolio,scenario
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=load_data();cls.h=load_portfolio();cls.report=json.loads((ROOT/"artifacts/metrics.json").read_text())
    def test_real_data_integrity(self):
        self.assertEqual(len(self.d),3150);self.assertEqual(int(self.d.churn.sum()),495)
        self.assertFalse(self.d.isna().any().any());self.assertTrue(self.d.record_id.is_unique)
    def test_grouped_splits(self):
        tr,va,te=split(self.d);g=pd.util.hash_pandas_object(self.d[FEATURES],index=False)
        self.assertEqual(len(set(tr)|set(va)|set(te)),3150)
        self.assertFalse(set(g.iloc[tr])&set(g.iloc[va]));self.assertFalse(set(g.iloc[tr])&set(g.iloc[te]));self.assertFalse(set(g.iloc[va])&set(g.iloc[te]))
        self.assertEqual(set(self.d.iloc[te].record_id),set(self.h.record_id))
    def test_excluded_fields(self):
        self.assertFalse(set([TARGET,"record_id","age","age_group","status","customer_value"])&set(FEATURES))
    def test_model_and_metrics(self):
        model=joblib.load(ROOT/"artifacts/model.joblib")
        p=model.predict_proba(self.h[FEATURES])[:,1]
        np.testing.assert_allclose(p,self.h.churn_probability)
        self.assertAlmostEqual(roc_auc_score(self.h.churn,p),self.report["test"]["roc_auc"])
    def test_value_units(self):
        np.testing.assert_allclose(self.h.expected_value_at_risk,self.h.customer_value*self.h.churn_probability)
    def test_queue(self):
        q,n,v=scenario(self.h,.5,10,.2)
        self.assertLessEqual(len(q),10);self.assertTrue((q.churn_probability>=.5).all())
        self.assertTrue(q.expected_value_at_risk.is_monotonic_decreasing)
        self.assertAlmostEqual(v,q.expected_value_at_risk.sum()*.2)
        self.assertEqual(scenario(self.h.iloc[:0])[2],0)
    def test_sql(self):
        with closing(sqlite3.connect(ROOT/"artifacts/retainiq.db")) as db:
            self.assertEqual(db.execute("SELECT SUM(records) FROM segment_risk").fetchone()[0],len(self.h))
            for q in (ROOT/"sql/analysis.sql").read_text().split(";"):
                if q.strip():db.execute(q).fetchall()
    def test_dashboard(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertEqual(len(app.exception),0)
        app.button[0].click().run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any(x.label=="Predicted churn probability" for x in app.metric))
    def test_dashboard_empty(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.multiselect[0].set_value([]).run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any("No records" in x.value for x in app.warning))
