# JobAI app

Takes a resume and a list of job postings, screens out likely scams and ghost jobs, scores how
well the resume fits each posting, and fills in application forms for the user to review.
It never submits an application.

## Pipeline

```
resume (.pdf/.txt)
  -> ai/resume_parser.py      text + sections (name, email, skills, education, experience)
  -> ai/candidate_profile.py  CandidateProfile
  -> ai/autofill.py           applicant_data(): values forms ask for (first name, school, ...)

each posting (dict or text)
  -> ai/job_parser.py         required / preferred skills, min years, min degree
  -> ai/screening.py          fraud model + ghost model + plain-English red flags
                              verdict: ok | caution (ghost risk) | blocked (likely fraud)
  -> ai/matcher.py            0-100 match score with reasons and missing skills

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

Upload a resume, paste postings (separate them with a line of `---`, or paste a JSON list),
pick one, paste the application form HTML and press "Fill form for review".

API endpoints: `POST /upload-resume`, `POST /screen-job`, `POST /match`,
`POST /prepare-application` (see docstrings in `app.py`).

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

- Resume section detection needs clear headings ("Skills", "Education", "Experience", ...).
  The matcher reads skills and dates from the whole resume text, so it still works when
  sections are missed, but autofill values like current title come from the parsed sections.
- Only the first education entry is used.
- Years of experience come from date ranges on the resume ("Jan 2020 - Present"), so
  internships count the same as full-time jobs.
- The skill vocabulary is about 150 skills (360+ aliases), grouped like O*NET's categories. If
  O*NET's `Technology Skills.txt` is put in `data/raw/onet/`, its hot technologies are added.
- Live-page filling works on standard HTML forms. Sites that build forms from custom widgets
  (some Workday pages) or need a login will leave more fields for the user.
