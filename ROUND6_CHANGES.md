# Round 6 — integration and handoff

Added POST /match-job, request validation, JSON size errors, cleanup on database save failure, and disabled debug mode for local startup. The endpoint consumes the profile returned by /upload-resume, avoiding unauthenticated candidate-ID lookup and database loss of project descriptions. It does not persist matching requests. No database schema changes. Existing upload still stores personal information; use only locally with consent. Do not expose this development server publicly without authentication, authorization, retention/deletion controls and deployment hardening.

## Verification
- `cd JobAI && python -m pytest -q`: 64 passed, 1 skipped (Flask API test module, containing three tests).
- From repository root: `python -m pytest -q src/models/test_optimize_fraud.py`: 2 passed.
- Flask installation attempted but unavailable in this environment. HTTP integration is implemented but not executed here. Run the three API tests in a fully installed environment before merging.
- Fraud optimization remains exploratory; original V2 datasets and model are missing. No production fraud endpoint or ghost-job validation is claimed.
- Matching is lexical and heuristic, requires structured job requirements, and is not a hiring probability. Experience and degree completion are caller-confirmed, not independently verified. Scanned PDFs, multiple education entries and broad resume accuracy remain limitations.

## Local setup (Python 3.11 recommended)
From repository root:
```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r JobAI/requirements.txt
python -m pytest -q src/models/test_optimize_fraud.py
cd JobAI
python -m pytest -q
python app.py
```
Windows activation: `.venv\Scripts\activate`.

In a second terminal, from JobAI, upload a consented text PDF:
```sh
curl -F 'resume=@sample_resume.pdf' http://127.0.0.1:5000/upload-resume
```
Copy the returned `profile` object into the JSON request below (example uses a synthetic profile):
```sh
curl -H 'Content-Type: application/json' -d '{"profile":{"skills":["ML","SQL"]},"job":{"required_skills":["Machine Learning","SQL"],"minimum_years":2},"verified_years":1}' http://127.0.0.1:5000/match-job
```
Expected score 88.46, experience below requirement, review required. Omitted requirements are excluded from the denominator; unknown evidence earns zero. Do not send real personal data to public test servers.

## GitHub handoff
Download and unzip the final archive. On a computer, clone the current group repository, then create a branch (`git switch -c jobai-round6`). Compare the archive with the current branch; copy only reviewed changed source, tests and documentation, preserving teammates' newer changes. Do not copy .git, databases, uploads, secrets or personal resumes. Review `git status` and `git diff`; stage specific reviewed files, commit, and push `git push -u origin jobai-round6`. Open a pull request on GitHub and request group review. On iPad, a GitHub Codespace can perform the same steps using its browser editor and terminal if enabled; alternatively share the ZIP with a teammate. No changes have been pushed by ChatGPT.

Before merging: run all tests with Flask installed, exercise upload and matching with representative consented resumes, obtain V2 train/val/test files and validate fraud candidates on the original split, and review privacy/security. Earlier round notes document cumulative changes.
