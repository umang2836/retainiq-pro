import io,json,unittest
from unittest.mock import patch,MagicMock
import pandas as pd,joblib
from src.dataset import ROOT,FEATURES
from src.analytics import load_portfolio,scenario
from src.intelligence import evidence,recommendations,executive_report,explain_prediction,offline_answer
from src.gemini import ask_gemini
from fastapi.testclient import TestClient
from api import app
class TestIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=load_portfolio()
        cls.report=json.loads((ROOT/"artifacts/metrics.json").read_text())
        cls.snap=evidence(cls.d,cls.report)
    def test_evidence(self):
        p=self.snap["portfolio"]
        self.assertEqual(p["records"],635)
        self.assertAlmostEqual(p["value_at_risk_units"],self.d.expected_value_at_risk.sum(),places=2)
        self.assertNotIn("record_id",json.dumps(self.snap))
        self.assertNotIn("UCI-",json.dumps(self.snap))
        self.assertEqual(evidence(self.d.iloc[:0],self.report),None)
    def test_segments_and_scenario(self):
        q,n,v=scenario(self.d,.5,100,.2)
        s=self.snap["scenario"]
        self.assertEqual(s["selected"],len(q));self.assertEqual(s["eligible"],n)
        self.assertAlmostEqual(s["hypothetical_value_preserved_units"],v,places=2)
        self.assertTrue(all(x["records"]>=5 for x in self.snap["segments"]))
    def test_report(self):
        report=executive_report(self.snap)
        self.assertIn("635",report);self.assertIn("not revenue",report)
        ids={"Q1",*[x["id"] for x in self.snap["segments"]]}
        self.assertTrue(all(x["evidence"] in ids for x in recommendations(self.snap)))
    def test_explanation(self):
        model=joblib.load(ROOT/"artifacts/model.joblib")
        x=self.d[FEATURES].iloc[[0]]
        result=explain_prediction(model,x)
        self.assertAlmostEqual(result["probability"],model.predict_proba(x)[0,1])
        self.assertEqual({a["feature"] for a in result["features"]},set(FEATURES))
        for a in result["features"]:
            variant=x.assign(**{a["feature"]:a["reference"]})
            self.assertAlmostEqual(a["risk_change_pp"],100*(result["probability"]-model.predict_proba(variant)[0,1]),places=9)
    def test_offline(self):
        self.assertIn("[P1]",offline_answer("portfolio risk",self.snap))
        self.assertIn("[M1]",offline_answer("model accuracy",self.snap))
        self.assertIn("[Q1]",offline_answer("outreach scenario",self.snap))
        self.assertIn("No records",offline_answer("churn",None))
    def test_gemini_mock(self):
        response=MagicMock();response.__enter__.return_value=io.BytesIO(json.dumps({"candidates":[{"content":{"parts":[{"text":"[P1] Historical records only."}]}}]}).encode())
        with patch("urllib.request.urlopen",return_value=response) as call:
            answer=ask_gemini("Summarize portfolio",self.snap,"unit-test-placeholder",previous_questions=["What is churn?"])
            req=call.call_args.args[0]
            self.assertIn("[P1]",answer)
            self.assertIn("generateContent",req.full_url)
            self.assertNotIn("unit-test-placeholder",req.full_url)
            self.assertNotIn("unit-test-placeholder",req.data.decode())
            self.assertNotIn("record_id",req.data.decode())
    def test_gemini_errors(self):
        with self.assertRaises(ValueError):ask_gemini("Question",self.snap,"")
        with self.assertRaises(ValueError):ask_gemini("Question",self.snap,"test","../../invalid")
        with patch("urllib.request.urlopen",side_effect=TimeoutError("secret")):
            with self.assertRaisesRegex(RuntimeError,"Offline analytics"):ask_gemini("Question",self.snap,"test")
    def test_gemini_thinking_config(self):
        response=MagicMock()
        response.__enter__.return_value=io.BytesIO(json.dumps({"candidates":[{"finishReason":"STOP","content":{"parts":[{"thought":True,"text":"internal"},{"text":"[P1] Portfolio evidence."}]}}]}).encode())
        with patch("urllib.request.urlopen",return_value=response) as call:
            self.assertEqual(ask_gemini("Summarize",self.snap,"test"),"[P1] Portfolio evidence.")
            config=json.loads(call.call_args.args[0].data)["generationConfig"]
            self.assertEqual(config["thinkingConfig"]["thinkingLevel"],"LOW")
            self.assertGreaterEqual(config["maxOutputTokens"],8192)
            self.assertEqual(call.call_args.kwargs["timeout"],90)
    def test_gemini_incomplete_and_blocked(self):
        cases=[
            ({"candidates":[{"finishReason":"MAX_TOKENS"}]},"output token limit"),
            ({"candidates":[{"finishReason":"MAX_TOKENS","content":{"parts":[{"text":"incomplete answer"}]}}]},"output token limit"),
            ({"promptFeedback":{"blockReason":"SAFETY"}},"blocked the prompt"),
            ({"candidates":[{"finishReason":"SAFETY"}]},"blocked the response"),
            ({"candidates":[{"finishReason":"STOP","content":{"parts":[{"thought":True,"text":"internal"}]}}]},"no final text"),
        ]
        for payload,expected in cases:
            with self.subTest(expected=expected):
                response=MagicMock()
                response.__enter__.return_value=io.BytesIO(json.dumps(payload).encode())
                with patch("urllib.request.urlopen",return_value=response):
                    with self.assertRaisesRegex(RuntimeError,expected):
                        ask_gemini("Summarize",self.snap,"test")
    def test_api(self):
        c=TestClient(app);r=c.get("/executive-report")
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()["evidence"]["portfolio"]["records"],635)
        x={k:int(self.d[k].iloc[0]) for k in FEATURES}
        response=c.post("/explain",json=x)
        self.assertEqual(response.status_code,200);self.assertEqual(len(response.json()["features"]),len(FEATURES))
    def test_dashboard_offline_chat(self):
        from streamlit.testing.v1 import AppTest
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        a.text_input[0].set_value("portfolio risk")
        a.button[1].click().run()
        self.assertEqual(len(a.exception),0)
        self.assertTrue(any("[P1]" in item.value for item in a.text))

    def test_dashboard_gemini_fallback(self):
        from streamlit.testing.v1 import AppTest
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        a.radio[0].set_value("Gemini AI").run()
        a.text_input[0].set_value("unit-test-placeholder")
        a.text_input[2].set_value("portfolio risk")
        a.checkbox[-1].set_value(True)
        with patch("urllib.request.urlopen",side_effect=TimeoutError("secret")):
            a.button[1].click().run()
        self.assertEqual(len(a.exception),0)
        self.assertTrue(any("timed out" in item.value for item in a.warning))
        self.assertTrue(any("[P1]" in item.value for item in a.text))
        self.assertTrue(any("Offline fallback" in item.value for item in a.caption))
