# JobAI app

Takes a resume and a list of job postings, screens out likely scams and ghost jobs, scores how
well the resume fits each posting, and fills in application forms for the user to review.
It never submits an application.

## Pipeline

```
resume (.pdf/.txt)
  -> ai/resume_parser.py      text + sections (name, email, skills, education, experience)
                              handles one/two-column and sidebar layouts (Yannik)
  -> ai/candidate_profile.py  CandidateProfile, skill names normalized (ai/skill_normalizer.py)
  -> ai/autofill.py           applicant_data(): values forms ask for (first name, school, ...)

each posting (link, dict or text)
  -> ai/job_fetch.py          job link -> posting (page job data, LinkedIn, headless browser)
  -> ai/job_parser.py         required / preferred skills, min years, min degree
  -> ai/screening.py          fraud model + ghost model + plain-English red flags
                              verdict: ok | caution (ghost risk) | blocked (likely fraud)
  -> ai/matcher.py            0-100 match score with reasons, missing skills, review flag
  (or ai/job_matcher.py)      strict matcher for typed-in requirements (Yannik, /match-job)

chosen posting + application form
  -> ai/autofill.py           fill plan: fill / upload / review / sensitive / skip
  -> ai/browser_agent.py      fills a live page with Playwright, highlights the rest, no submit

ai/pipeline.py ties it together; run_pipeline.py is the command line; app.py is the web app.
ai/skills.py is the one skill vocabulary used for both resumes and postings.
ai/posting_features.py is the feature code shared by training (src/) and the app.
```

## Setup

```bash
conda create -n jobai python=3.11 && conda activate jobai
pip install -r requirements.txt
playwright install chromium      # only needed for filling live pages
```

The app needs the trained models in `../models/` (`tfidf_lr_baseline.joblib`,
`ghost_model.joblib`, `match_tfidf.joblib`). Get them from the team Google Drive or rebuild
them (see the main README). Without them, screening is skipped and the matcher falls back to a
simpler text similarity, but everything still runs.

## Try it

```bash
# command line: screen + rank the sample postings, then fill the sample form for the best match
python run_pipeline.py --resume tests/fixtures/resumes/data_scientist.txt \
    --jobs tests/fixtures/sample_jobs.json \
    --form tests/fixtures/sample_application_form.html

# rank a random 300 LinkedIn postings for your own resume
python run_pipeline.py --resume path/to/resume.pdf --jobs ../data/raw/linkedin/postings.csv --sample 300

# fill a live application page and save a screenshot (does not submit)
python run_pipeline.py --resume path/to/resume.pdf --jobs tests/fixtures/sample_jobs.json \
    --apply-url "file://$PWD/tests/fixtures/sample_application_form.html"
```

Web app:

```bash
python app.py        # then open http://127.0.0.1:5000
```

Upload a resume, then add jobs with the title / company / description fields ("Add job"),
or open "Paste several jobs at once" and paste postings in plain text:

```
Data Analyst
Company: Numero Data
Location: Herndon, VA
Salary: $75,000/yr
...rest of the posting...
---
Next job title
Company: ...
```

Or paste a job link and press "Get job": the fields fill in from the page (schema.org job
data that most career sites include, LinkedIn's public job page for LinkedIn links, a headless
browser for pages built with JavaScript, or the page's main text). Check them, then press
"Add job". Sites that need a login or block automated visits (often Indeed) won't load; paste
the description for those. How long a posting has been up (from its posting date) counts as
ghost-job evidence after 60 days.

"Use sample jobs" loads 10 demo postings. Press "Check and rank jobs", pick a job, then
"Fill in the application", paste the application form's HTML and press "Fill in the form"
("Use sample form" loads a demo form with that job's name).

On a Mac, port 5000 is taken by AirPlay Receiver. If http://127.0.0.1:5000 says you are not
authorized, turn off AirPlay Receiver (System Settings > General > AirDrop & Handoff) or run
`python -c "from app import app; from database.database import init_db; init_db(); app.run(port=5001)"`.

API endpoints: `POST /upload-resume`, `POST /screen-job`, `POST /fetch-job`, `POST /match`, `POST /match-job`,
`POST /prepare-application` (see docstrings in `app.py`). Run locally only: there is no login
and uploaded resumes contain personal data.

## Two matchers, on purpose

| | `ai/matcher.py` (`/match`, pipeline) | `ai/job_matcher.py` (`/match-job`) |
|---|---|---|
| Job input | raw posting text, parsed automatically | structured requirements typed in |
| Skills on the resume | found anywhere in the resume text | only the Skills list counts |
| Years / degree | estimated from job dates and degree text | only if the user confirms them |
| Unknown evidence | part is dropped from the score | earns 0 points |
| Best for | ranking many postings | a careful check of one job |

Both return a score, missing required skills, `requires_review` and `evidence_coverage`.

Scores from `ai/matcher.py`: 75+ strong match, 55-74 good, 35-54 partial, under 35 weak. A
realistic best fit shows around 85-95 (see the calibration note in `ai/matcher.py`).
`ai.job_parser.to_requirements()` turns a parsed posting into the strict matcher's input, so
one posting can be scored both ways.

## Tests

```bash
pytest
```

`tests/fixtures/` has six test resumes (data scientist, nurse, accountant, truck driver,
software engineer, marketing coordinator; all made up), ten real postings
(`sample_jobs.json`: eight LinkedIn postings and two labeled scams from the fraud test set) and
a sample application form.

## What autofill will and won't do

- Fills: name, email, phone, city/location, school, degree (picks the closest dropdown option),
  major, graduation year, current title and company, years of experience, skills, LinkedIn/GitHub
  when they are on the resume, and attaches the resume file.
- Leaves for the user (yellow): anything not on the resume (cover letter, "how did you hear
  about us", open-ended questions, LinkedIn if missing).
- Never fills (red): salary, work authorization / sponsorship, gender, race, veteran and
  disability status, date of birth, SSN or other ID numbers, criminal history, passwords,
  signatures and consent boxes.
- Never clicks submit, and refuses to prepare applications for postings flagged as likely fraud.

## Known limitations

- Resume section detection needs clear headings ("Skills", "Education", "Experience", "Work
  History", "Core Competencies", ...).
  The matcher reads skills and dates from the whole resume text, so it still works when
  sections are missed, but autofill values like current title come from the parsed sections.
- Only the first education entry is used.
- Years of experience come from the parsed jobs' date ranges ("Jan 2020 - Present",
  "05/2024 - 08/2026"), so internships count the same as full-time jobs. If no job dates are
  parsed, every date range on the resume is used, which can include school dates.
- The skill vocabulary is about 150 skills (360+ aliases), grouped like O*NET's categories. If
  O*NET's `Technology Skills.txt` is put in `data/raw/onet/`, its hot technologies are added.
- Live-page filling works on standard HTML forms. Sites that build forms from custom widgets
  (some Workday pages) or need a login will leave more fields for the user.
