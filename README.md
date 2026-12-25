# RetainIQ — Real Telecom Customer Churn & Value-Risk Intelligence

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
Create an empty GitHub repository; from this folder `git init`, `git add .`, `git commit -m "Upgrade RetainIQ to real telecom data"`, set branch main, add your repository remote and push. Optionally use Streamlit Community Cloud with Python 3.12 and app.py. Upload/deploy only after local verification. No public deployment has been completed here.

## Resume entry (after personal review and testing)
**RetainIQ — Telecom Churn & Customer Value Intelligence** | Python, SQL, Scikit-learn, Streamlit
- Built an AI-assisted churn analytics MVP using 3,150 historical telecom records from UCI; selected a random forest classifier using group-aware validation.
- Achieved 0.982 ROC-AUC and 94.02% accuracy on 635 held-out records; implemented SQL-backed segment analytics, customer scoring and value-risk outreach prioritization.

## V3 portfolio upgrade: inference API
The original real-data model and analytics remain intact. A typed FastAPI microservice now supports /predict and /batch (up to 1,000 feature vectors), input validation and a health endpoint. It uses only the documented historical model feature ranges and does not return customer data. Run `python -m uvicorn api:app --reload` and open /docs. No public hosting or production monitoring claimed.
