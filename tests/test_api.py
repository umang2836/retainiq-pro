import unittest
from fastapi.testclient import TestClient
from api import app
X=dict(call_failures=8,complaints=0,tenure_months=32,charge_band=1,seconds_used=4000,call_count=70,sms_count=40,distinct_numbers=20,tariff_plan=1)
class TestApi(unittest.TestCase):
    def test_scoring(self):
        c=TestClient(app);r=c.post("/predict",json=X)
        self.assertEqual(r.status_code,200);p=r.json()["churn_probability"];self.assertTrue(0<=p<=1)
        batch=c.post("/batch",json={"customers":[X,X]})
        self.assertEqual(batch.status_code,200)
        values=batch.json()["probabilities"]
        self.assertEqual(len(values),2)
        for value in values:self.assertAlmostEqual(value,p,places=12)
    def test_validation(self):
        self.assertEqual(TestClient(app).post("/predict",json={**X,"charge_band":99}).status_code,422)
