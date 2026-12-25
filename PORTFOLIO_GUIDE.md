# Umang Kumar Sharma — Advanced Portfolio
Four independently runnable repositories. Unzip, enter an individual directory, and use Python 3.12.
 
| Directory | Features | Local automated tests |
|---|---|---|
| retainiq-pro | Real UCI churn data, group-aware evaluation, dashboard, SQL, single/batch inference API | 11 passed |
| zippto-night-owl | Existing assignment-based analysis, dashboards and Gemini integration; added aggregate read-only API | 23 passed |
| civicpulse-pro | Fresh original rebuild: text ML triage, map, workflow, SLA, image evidence hashing, optional Gemini image suggestion | 6 passed |
| enterprise-agent-system | Fresh original rebuild: specialist file parsers, evidence retrieval, metadata history, REST API, optional Together LLM | 7 passed |

47 tests passed. Tests include mocked external providers where applicable, not verified live provider calls. Dockerfiles and CI configurations are included, but no Docker build or GitHub Actions run is claimed.
 
## Run a project
From its folder:
```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```
Optional, in a second terminal: `python -m uvicorn api:app --reload --port 8000`; visit http://localhost:8000/docs.
 
## GitHub: create three new empty repositories first
Use https://github.com/new while signed in to umang2836:
- retainiq-pro
- civicpulse-pro
- enterprise-agent-system

Start private while reviewing, then make the repos public if appropriate. Avoid uploading real civic reports, enterprise documents, API keys or local databases. RetainIQ contains the publicly licensed UCI data with attribution.
 
In each extracted folder, run:
```powershell
git init
git add .
git status
git commit -m "Build advanced portfolio MVP"
git branch -M main
git remote add origin https://github.com/umang2836/REPO-NAME.git
git push -u origin main
```
Replace REPO-NAME with the actual repository name. Git may request sign-in in your browser. Do not share your credentials or put keys into files. Repeat for each new repo.
 
## Zippto: existing repository
Do not force push or initialize an unrelated repository over the existing GitHub history. Clone https://github.com/umang2836/zippto-night-owl.git into a separate folder, create a branch with `git switch -c portfolio-upgrade`, review and selectively copy new api.py, tests/test_api.py, Dockerfile, .dockerignore, .github/workflows/ci.yml and relevant requirements/README additions. Run tests, commit, push the branch and open a pull request. Confirm permission to publish the assignment data: the recovered SQLite database includes pseudonymous order/customer/rider IDs. Do not add or disclose the database or assignment reports publicly without permission. Consider using a private repo if authorization is unclear. No raw input files are in the archive.
 
## Resume honesty
These are AI-assisted upgrades, and CivicPulse and Enterprise are new original rebuilds rather than modifications of recovered old code. Review, run and understand each before adding new claims. Optional external integrations need your provider account and live verification. CivicPulse text model uses a small authored dataset; image suggestions need Gemini configuration. Enterprise defaults to offline evidence retrieval, not an autonomous production LLM. Do not claim public deployment or measured business improvements.
