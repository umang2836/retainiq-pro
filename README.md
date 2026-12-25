# RetainIQ AI 4.0 — Telecom Churn & Value-Risk Intelligence

A real-data successor to the synthetic RetainIQ MVP. Uses 3,150 historical records collected from a telecom company's database, as documented by UCI. The original synthetic version is separate.

## Run (Python 3.12)
From this project folder:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Use the local address printed in your terminal. The trained pipeline, original data, SQL database and evaluation artifacts are bundled.
Retrain and test:
```bash
python -m src.train
python -m unittest discover -s tests -v
```

## AI 4.0: conversational decision support
- **AI analyst:** ask about churn, value exposure, tariff/complaint segments, outreach scenarios and model accuracy. Offline mode uses deterministic calculations; Gemini mode generates an answer from the same aggregate evidence snapshot.
- **Evidence:** P1 = filtered portfolio; Sxx = eligible aggregate segments (minimum five records per segment); Q1 = outreach scenario under the selected assumptions; M1 = global held-out model metrics. The evidence panel lets you inspect the inputs behind an answer. The conversation resets when the evidence changes.
- **Executive brief:** download a Markdown report with portfolio KPIs, model limitations, prioritized retention proposals and scenario assumptions. Recommendations are hypotheses to test, not observed savings or causal effects.
- **Explainability:** the scoring tab and API compare the original prediction with predictions after replacing one feature at a time by its training/validation median or binary mode. These are sensitivity estimates, not additive SHAP attributions or causal effects.
- **REST API:** the existing scoring endpoints remain available. The new endpoints are `POST /explain` (same feature payload as `/predict`) and `GET /executive-report` (full holdout portfolio, default scenario). Open the interactive documentation with `python -m uvicorn api:app --reload` at http://localhost:8000/docs.

### Enable Gemini locally (optional)
1. Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. In Streamlit, open **AI analyst → Gemini AI**, enter the key in the password field, select an available model, and consent to the request. Alternatively use an environment variable in your own terminal. PowerShell:
   ```powershell
   $env:GEMINI_API_KEY = "YOUR_KEY"
   $env:GEMINI_MODEL = "gemini-3.8-flash"
   python -m streamlit run app.py
   ```
   The model setting is optional; select a model available to your account.
3. Try “Which tariff segments should we prioritize for outreach?” or “Explain the model's precision and recall.”

The key is sent only in the API authentication header and is never saved by the application. Do not commit a key, put it in a URL, share it in a prompt, or set a shared paid key on a public app without access controls and quota management. Offline mode requires no account, key or network. Gemini receives the aggregate snapshot and the current question plus up to three previous questions, not model inputs at individual-record level. Do not include personal information in questions. Responses may still be incorrect; verify evidence IDs and numbers before making decisions. The default Gemini model uses low thinking and an 8,192-token output limit to reduce truncated responses. If Gemini cannot complete a request, the analyst shows an explicit diagnostic and a labeled offline answer. Integration tests mock the Gemini endpoint; live API access and account-specific model availability are not verified.

## Dataset and attribution
Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z.
Source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
Original CSV: https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip
Licensed CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
The original CSV is included unchanged in data/Customer Churn.csv. The modeling pipeline renames columns, adds a locally assigned row identifier, and creates derived scores; these are adaptations.
UCI documents nine months of features and a churn label at month 12 (a three-month planning gap). 3,150 records, 495 observed churn events. The source has 300 exact repeated rows after the first occurrence. They are retained as records (no verified customer IDs to prove duplication), but identical model-feature profiles are grouped during splitting so they cannot cross train/validation/test. Age, age group, prior status and customer value are excluded from the predictive model to avoid direct demographic inputs and overly dependent proxy features. This does not establish fairness. Charge amount is ordinal; the actual CSV includes 0–10, despite the repository's 0–9 description. No exact monthly fee or currency is provided.

## Architecture
Original CSV → group-aware train/validation/test split → preprocessing and candidate selection → test holdout scores → SQLite → Streamlit portfolio, outreach queue, evaluation, scoring.

Training 1,888 / validation 627 / test 635. Logistic regression and random forest compared on validation ROC-AUC (0.94165 and 0.96918 respectively). Random forest selected and refit on training + validation. Test evaluated once for reporting.

| Test metric | Result |
|---|---:|
| ROC-AUC | 0.9818 |
| Average precision | 0.9224 |
| Accuracy | 94.02% |
| Precision @ 0.50 | 90.91% |
| Recall @ 0.50 | 69.31% |
| F1 @ 0.50 | 0.7865 |
| Brier | 0.0408 |

Confusion matrix [[527,7],[31,70]]; 101 positive records in 635 test records.
Metrics are computed in artifacts/metrics.json. This random group-based evaluation is historical and not a temporal external validation or proof of production performance. No deployment or realized retention impact is claimed.

## Business interpretation
The dataset's calculated customer value has unspecified units; it is not observed revenue, monthly recurring revenue, currency or profit. RetainIQ uses expected value at risk = customer value × predicted churn probability. The outreach queue sorts eligible records by this measure and caps outreach by capacity. Hypothetical preservation multiplies selected expected exposure by an assumed prevention fraction. It cannot be interpreted as causal lift or actual financial savings. An authorized billing dataset would be necessary for monetary MRR analytics.

## SQL and tests
The SQLite database contains original normalized records and holdout scores, with a segment view. See sql/analysis.sql for portfolio, segment and outreach queries. The dashboard uses holdout records rather than in-sample predictions. Automated tests verify integrity, group separation, model scores, value arithmetic, SQL, dashboard rendering and scoring.

## GitHub and deployment
Existing clone: run `git pull origin main`, install requirements, run the tests, then launch Streamlit. The original dataset, model, SQLite artifact and evaluation results are preserved in AI 4.0; retraining is optional. Streamlit Community Cloud can host this app, but no live deployment is claimed. Never commit secret configuration files.

## Resume entry (after personal review and testing)
**RetainIQ AI 4.0 — Telecom Churn & Customer Value Intelligence** | Python, SQL, Scikit-learn, Streamlit, FastAPI, Gemini API
- Built an AI-assisted churn analytics MVP using 3,150 historical telecom records from UCI; selected a random forest classifier using group-aware validation.
- Achieved 0.982 ROC-AUC and 94.02% accuracy on 635 held-out records; implemented SQL-backed segment analytics, customer scoring and value-risk outreach prioritization.
- Extended the system with evidence-grounded conversational analytics, explainable predictions and downloadable executive reports; Gemini integration is optional.

## V3 portfolio upgrade: inference API
The original real-data model and analytics remain intact. A typed FastAPI microservice now supports /predict and /batch (up to 1,000 feature vectors), input validation and a health endpoint. It uses only the documented historical model feature ranges and does not return customer data. Run `python -m uvicorn api:app --reload` and open /docs. No public hosting or production monitoring claimed.
