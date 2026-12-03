# Development notes

Notes from the six rounds of changes to the JobAI app (parser, skills, fraud tuning, strict matcher, API).

## Round 1

Original tests: 12 passed, 1 skipped. Both supplied PDFs raised NameError.
Changes: conservative column detection with lossless fallback; close PDF on errors; remove unused pypdf import; declare PyMuPDF dependency; recognize additional headings; combine skill sections; reject bullet job headers; random upload filenames and reject unreadable or textless PDFs. Existing profile schema preserved.
Tests: 17 passed. Both supplied PDFs parse without exception. The more complex two_column_resume.pdf still has poor field extraction (zero skills and experience, excessive project/certification items); no accuracy claim. Flask/DB integration not run because Flask is unavailable in the test environment. No OCR, multi-degree schema change, fraud retraining or GitHub push performed. Column detection remains heuristic. Review on a separate branch before merging.
Run from JobAI: pip install -r requirements.txt; python -m pytest -q.

## Round 2

Added asymmetric multi-page column detection, visual block ordering, heading aliases, company-first dated employment parsing, dated project titles, wrapped certifications and school-first education parsing. Preserved existing profile schema. Added real complex PDF regression. Limitations: heuristic layout and skill parsing, only two bundled real resumes, single education entry, no OCR, no full API validation. Fraud model unchanged.

## Round 3

Built from Round 2. Added JobAI/ai/skill_normalizer.py and integrated it into CandidateProfile construction. Exact case-insensitive aliases, whitespace cleanup, ordered deduplication, unknown skill preservation. Raw parser output and profile schema remain unchanged. No new dependencies. Added 17 test cases including both bundled PDFs; 35 tests passed (18 previous + 17 new).

Limitations: curated aliases are not a comprehensive taxonomy; abbreviations may be ambiguous across industries. No inference from descriptions, proficiency extraction, or fuzzy matching. Existing persisted profiles are not migrated. Fraud and job matching models unchanged; full Flask/database integration not tested. Run `python -m pytest -q` from JobAI to reproduce.

## Round 4

Added validation-only hyperparameter and threshold selection in src/models/optimize_fraud.py. Original pipeline unchanged. Run from repository root: python src/models/optimize_fraud.py --data data/processed/v2. Exploratory run: python src/models/optimize_fraud.py --archive data/v1/Dataset1.zip. Results in reports/fraud_tuning_v1_sample. Archive DS1 sample is not representative of original V2 and may overlap historical V2 data; test is held out only within this experiment. Exact deduplication and company-text grouping used; near duplicates may remain. Candidate C=10 improves average precision slightly but reduces F1 at validation-selected F1 threshold; do not promote. Recall-oriented policy reduces false positives at equal recall in this sample. No production model exported for archive run. V2 files and original fitted model missing; obtain original splits before final comparison. Scores are not calibrated probabilities or proof of fraud. No ghost-job validation.

## Round 5

Added JobAI/ai/job_matcher.py and 17 tests. Structured requirements are caller-supplied; no automatic job description extraction. Scores use applicable weights (50 required, 15 preferred, 15 experience, 10 education, 10 lexical relevance), normalized to 100. Unknown experience or degree earns no points and triggers review; verified relevant years and degree completion must be supplied explicitly. Skill gaps mean not evidenced, not necessarily absent. No semantic embeddings, degree subject equivalence, calibrated hiring probabilities or validated ranking accuracy. No Flask endpoint yet; original application and fraud pipeline unchanged. 52 application tests and 2 fraud tests passed. Intended for applicant guidance, not automated hiring decisions.

## Round 6

Added POST /match-job, request validation, JSON size errors, cleanup on database save failure, and disabled debug mode for local startup. The endpoint consumes the profile returned by /upload-resume, avoiding unauthenticated candidate-ID lookup and database loss of project descriptions. It does not persist matching requests. No database schema changes. Existing upload still stores personal information; use only locally with consent. Do not expose this development server publicly without authentication, authorization, retention/deletion controls and deployment hardening.

### Verification
- `cd JobAI && python -m pytest -q`: 64 passed, 1 skipped (Flask API test module, containing three tests).
- From repository root: `python -m pytest -q src/models/test_optimize_fraud.py`: 2 passed.
- Flask installation attempted but unavailable in this environment. HTTP integration is implemented but not executed here. Run the three API tests in a fully installed environment before merging.
- Fraud optimization remains exploratory; original V2 datasets and model are missing. No production fraud endpoint or ghost-job validation is claimed.
- Matching is lexical and heuristic, requires structured job requirements, and is not a hiring probability. Experience and degree completion are caller-confirmed, not independently verified. Scanned PDFs, multiple education entries and broad resume accuracy remain limitations.

### Local setup (Python 3.11 recommended)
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

### GitHub handoff
Download and unzip the final archive. On a computer, clone the current group repository, then create a branch (`git switch -c jobai-round6`). Compare the archive with the current branch; copy only reviewed changed source, tests and documentation, preserving teammates' newer changes. Do not copy .git, databases, uploads, secrets or personal resumes. Review `git status` and `git diff`; stage specific reviewed files, commit, and push `git push -u origin jobai-round6`. Open a pull request on GitHub and request group review. On iPad, a GitHub Codespace can perform the same steps using its browser editor and terminal if enabled; alternatively share the ZIP with a teammate. No changes have been pushed by ChatGPT.

Before merging: run all tests with Flask installed, exercise upload and matching with representative consented resumes, obtain V2 train/val/test files and validate fraud candidates on the original split, and review privacy/security. Earlier round notes document cumulative changes.
