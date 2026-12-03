# JobAI: Automated Job Application System

Capstone project (Yannik Alinyoh, Christo Antony, Doron Yospa, Anuraag Dasari).

JobAI reads a user's resume, screens out fraudulent and likely ghost job postings, ranks jobs by
how well they match the resume, and fills in applications, with the user reviewing everything
before it is submitted.

```
resume ─> profile ──────────────────────────────┐
postings ─> parse ─> fraud + ghost screening ─> match score ─> ranked list
                                                  chosen job + form ─> autofill (user submits)
```

## Where things are

```
├── README.md                  this file
├── requirements.txt           packages for the data + model code (includes JobAI/requirements.txt)
├── data/
│   ├── README.md              where to get the raw data, links to the processed data
│   └── v1/                    first merged dataset (Doron), kept for reference
├── models/                    trained models: fraud, ghost job, match-score word weights
├── src/
│   ├── data/
│   │   ├── flatten_techmap.py       Techmap 4.4 GB JSON -> flat CSV
│   │   ├── merge_linkedin_tables.py LinkedIn postings + lookup tables -> one table
│   │   ├── build_dataset.py         builds the v2 ML-ready fraud dataset
│   │   └── build_ghost_dataset.py   builds the ghost-job dataset (weak labels from activity)
│   ├── models/
│   │   ├── train_baseline.py        fraud models + metrics, logged to Weights & Biases
│   │   ├── optimize_fraud.py        fraud hyperparameter + threshold search (Yannik)
│   │   ├── train_ghost.py           ghost-job models + metrics, logged to Weights & Biases
│   │   ├── build_match_index.py     TF-IDF vocabulary for resume/job similarity
│   │   └── eval_matcher.py          ranking test for the match score
│   └── v1/                    first pipeline (merge, balance, clean), kept for reference
├── notebooks/
│   ├── 01_eda_checkpoint1.ipynb     EDA on raw LinkedIn + Techmap data
│   ├── 02_eda_v2.ipynb              EDA on the v2 fraud dataset
│   └── build_eda_v2.py              regenerates 02_eda_v2.ipynb
├── reports/
│   ├── eda_v2.pdf                   full EDA report with dataset card (Checkpoint 2)
│   ├── baseline_results.csv         fraud model metrics
│   ├── ghost_results.csv, ghost_summary.json     ghost model metrics, CV, feature importance
│   ├── matcher_eval.csv, matcher_eval.json       match score ranking test
│   ├── fraud_tuning_v2/             optimize_fraud.py run on the real V2 splits
│   ├── round4/                      optimize_fraud.py exploratory run on a V1 sample
│   ├── figures/checkpoint1/, figures/v2/, figures/ghost/
│   └── v1_eda/                      charts from the first pipeline
├── docs/
│   ├── dataset_card.md              fraud dataset
│   └── ghost_dataset_card.md        ghost-job dataset
├── ROUND1-6_CHANGES.md        Yannik's notes on his six rounds of JobAI changes
└── JobAI/                     the app: resume parser, job parser, screening, two matchers,
                               autofill, browser agent, Flask app (see JobAI/README.md)
```

## Data

| Dataset | Use | Source |
|---|---|---|
| Fake job postings (`fake_job_postings.csv`) | Labeled real/fraud postings, the fraud target | Kaggle: shivamb/real-or-fake-fake-jobposting-prediction |
| LinkedIn Job Postings 2023-24 | Extra real postings, Checkpoint 1 EDA | Kaggle: arshkon/linkedin-job-postings |
| US Job Postings 2023-05-05 | Extra real postings, Checkpoint 1 EDA | Kaggle: techmap/us-job-postings-from-2023-05-05 |
| Synthetic `Fake_Postings.csv` | Not used for training (one repeated template); comparison only | Kaggle: srisaisuhassanisetty/fake-job-postings/data |

Raw files are not stored in git. See `data/README.md`.

## Run the pipeline

```
conda create -n jobai python=3.11 && conda activate jobai
pip install -r requirements.txt

# 1. put raw files in data/raw/ (see data/README.md), then:
python src/data/flatten_techmap.py --zip data/raw/us_jobpostings_kaggle.zip --out data/raw
python src/data/build_dataset.py --with-synthetic     # fraud dataset, about 2 min
python src/data/build_ghost_dataset.py                # ghost dataset, about 1.5 min

# 2. train and evaluate
python src/models/train_baseline.py                   # fraud model, about 2.5 min
python src/models/train_ghost.py                      # ghost model, about 15 min (CV included)
python src/models/build_match_index.py                # matcher vocabulary, under 1 min
python src/models/eval_matcher.py                     # match score ranking test, about 4 min

# 3. upload logged runs to Weights & Biases
wandb login
wandb sync reports/wandb/offline-run-*

# 4. run the app (see JobAI/README.md)
cd JobAI
python run_pipeline.py --resume tests/fixtures/resumes/data_scientist.txt \
    --jobs tests/fixtures/sample_jobs.json --form tests/fixtures/sample_application_form.html
python app.py                                         # web app at http://127.0.0.1:5000
```

The trained models are in `models/` (in git, about 5 MB), so the app runs right after cloning.

## Results

### 1. Fraud filter (Checkpoint 2)

v2 dataset: 20,288 postings, 681 fraud (3.4%), split 70/15/15 by company.
Scores below are on the real labeled test postings.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Always "real" (96% accuracy) | 0 | 0 | 0 | 0.04 |
| Rule: no company or has email | 0.12 | 0.64 | 0.20 | 0.09 |
| TF-IDF + logistic regression (cutoff 0.73) | 0.87 | 0.73 | 0.79 | 0.83 |
| Same model trained with synthetic data | 0.89 | 0.50 | 0.64 | 0.81 |

Details: `reports/baseline_results.csv`, `reports/eda_v2.pdf`.

Tuning check (`src/models/optimize_fraud.py` on the V2 splits, `reports/fraud_tuning_v2/`):
six settings of C and n-gram range picked on validation. The best one (C=3, 1-3 grams) was a
little better on validation (PR-AUC 0.788 vs 0.779) but a little worse on test (F1 0.76 vs
0.78, PR-AUC 0.820 vs 0.823), so we kept the original model. A cutoff tuned for 85% recall on
validation catches 93% of test scams but with precision 0.22 (317 false alarms in 2,898
postings), too noisy for a default.

### 2. Ghost-job filter

There is no public dataset of confirmed ghost jobs, so we built weak labels from LinkedIn
activity: a posting is a likely ghost if it was reposted 7+ days after it was first listed,
its listing window runs past 60 days, or the same company posted the same title in the same
location more than once. That gives 84,540 postings (capped at 30 per company), 11.8% labeled
ghost, split 70/15/15 by company. The models only get what is visible when a posting first goes
up (text, salary shown or not, company size, apply type, experience level, ...), never the
activity used to make the labels. See `docs/ghost_dataset_card.md`.

| Model (test set, unseen companies) | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Always "not ghost" | 0 | 0 | 0 | 0.12 | 0.50 |
| Rule: "talent pool" wording or no salary | 0.12 | 0.68 | 0.20 | 0.12 | 0.49 |
| TF-IDF + logistic regression (C=0.3) | 0.34 | 0.40 | 0.37 | 0.29 | 0.70 |
| **Gradient boosting on non-text features (saved)** | 0.41 | 0.35 | 0.38 | 0.32 | 0.70 |

Grouped 5-fold CV on train+val: PR-AUC 0.31 ± 0.01 (rule: 0.12, base rate 0.12).

What we learned:
- The model beats the baseline but is weak. It catches 75% of long-open postings but only 3%
  of reposts and 12% of duplicates, so those two can't really be predicted from the posting
  itself.
- The strongest features are experience level (mostly whether it is missing), company
  follower count and company size. Long-open postings are concentrated in postings with no
  experience level (16% vs under 1%), which looks like how some postings are fed into LinkedIn,
  not employer intent.
- First version had one company with 1,044 of the 2,079 ghost postings in the test split, which
  inflated test PR-AUC to 0.62. Capping postings per company fixed that.
- Because of this, the app treats the model score as a weak signal and shows a ghost warning
  mainly when it sees direct evidence: a repost gap, a long listing window, duplicate postings
  or talent-pool wording.
- For postings a user pastes in (no LinkedIn experience level, apply type or company size),
  the model is skipped: missing fields are what it learned to treat as a ghost sign, so it
  flagged almost every pasted posting. Only direct evidence triggers a warning there.

![Ghost PR curve](reports/figures/ghost/pr_curve_test.png)

### 3. Resume-to-job match score

Raw score = 0.40 required skills + 0.25 text similarity + 0.15 experience + 0.10 education
+ 0.10 preferred skills. Parts a posting does not ask about are dropped and the rest rescaled.
The raw score is then calibrated to the 0-100 score users see: 100 x (1 - e^(-raw/24)). On
the ranking test the best fits for each resume had raw scores of 45-55, which now show as
85-90. Unrelated jobs come out 90% "weak" (under 35) and never "strong" (75+); jobs in the
resume's own field are 71% "good" (55+) or "strong". Calibration never changes the order.
Skills come from one vocabulary of about 150 skills (360+ aliases) grouped like O*NET's
categories, used on both resumes and postings. Skill shares are shrunk for postings that list
few skills, and years/degree only count as much as the job is related to the resume. Soft
skills are shown but not scored.

Ranking test (`src/models/eval_matcher.py`): six test resumes (data scientist, nurse,
accountant, truck driver, software engineer, marketing coordinator) each ranked 3,000 LinkedIn
postings, 150 per occupation. Relevant = posting title is in the resume's occupation.

| Score used for ranking | Precision@10 | Precision@20 |
|---|---|---|
| Random | 0.05 | 0.05 |
| Required skills only | 0.87 | 0.76 |
| Text similarity only | 0.93 | 0.94 |
| First version of full score | 0.75 | 0.66 |
| **Full score (final)** | **0.93** | **0.89** |

The first version gave full credit to a posting that listed 2 skills you have, and gave
credit for meeting the years asked even on unrelated jobs. Fixing both took precision@20 from
0.66 to 0.89. The full score ranks about as well as text similarity alone but also says why:
missing skills, years and degree.

**Test on real resumes** (`src/models/eval_matcher_resumes.py`, Kaggle "Resume Dataset" by
snehaanbhawal, `data/raw/resumes/Resume.csv`): 2,045 real resumes in 18 job categories each
ranked the same 3,785 LinkedIn postings (about 100 per category plus 2,000 others). Six
categories were left out because they mix unrelated jobs under one label (Advocate, Arts,
Agriculture, Apparel, Automobile, BPO). A batch version of the scorer was checked against the
real matcher on 300 random pairs (identical scores).

| Score used for ranking (real resumes) | Precision@10 | Precision@20 |
|---|---|---|
| Random | 0.03 | 0.03 |
| Required skills only | 0.14 | 0.13 |
| **Full score** | **0.35** | **0.33** |
| Text similarity only | 0.43 | 0.42 |

What this shows:
- The full score ranks 12 times better than random, and the top match is in the resume's own
  category 40% of the time. It works best for clear occupations (Chef 0.68, Teacher 0.64,
  Accountant 0.55, PR 0.51) and is near random for broad labels (Consultant 0.04, Engineering
  0.10, Healthcare 0.12), where one category covers very different jobs.
- The six-resume test above (0.89) was too optimistic: those resumes were written by us and
  were clean and clearly in one field.
- The test is strict. Many misses are near misses (Finance resumes matched to Accountant jobs,
  Business Development to Sales, Digital Media to PR) or relevant jobs whose titles the
  category rules don't catch.
- On real resumes, text similarity alone ranks better than the full score, and required
  skills alone are weak. The skill vocabulary is strongest for tech and data jobs, so for many
  occupations the skills part adds noise to ranking. It is still useful for explaining fit
  (which required skills are missing).

![Match score on real resumes](reports/figures/matcher_eval_resumes.png)

There is also a strict matcher from PR #4 (`JobAI/ai/job_matcher.py`, endpoint `/match-job`)
for a careful check of one job: requirements are typed in, only the resume's Skills list
counts, and years/degree only count if the user confirms them. Both matchers return
`requires_review` and `evidence_coverage`. See `JobAI/README.md` for when to use which.

Job parser coverage on 3,000 LinkedIn postings: 82% have 3+ skills found, 38% state a years
requirement.

### 4. Autofill

On the sample application form (`JobAI/tests/fixtures/sample_application_form.html`, 21
fields), the agent fills 12 fields and attaches the resume. It leaves 4 for the user (cover
letter, LinkedIn not on the resume, "how did you hear", an open question) and refuses 4
sensitive ones (salary, sponsorship, gender, veteran status). It works on static HTML and on
live pages through Playwright, and never clicks submit.

### 5. Resume parser

Main fix from PR #4 (Yannik): finds the gap between columns from text blocks, so two-column
and sidebar resumes come out in reading order, and knows more headings ("Work History",
"Core Competencies", ...). On Doron's two-column resume the earlier parser found no skills, no
jobs, the wrong school and 26 junk projects. The combined parser gets all 3 jobs with dates,
3 projects, 3 certifications and the right education.

## Progress

| Checkpoint | Done |
|---|---|
| 1 | Project plan, tool setup, EDA on LinkedIn + Techmap (`notebooks/01_eda_checkpoint1.ipynb`) |
| 2 | ML-ready fraud dataset, EDA PDF + dataset card, baseline model with W&B tracking |
| 3 | Ghost-job dataset + model, job parser, skill vocabulary, match score + ranking test, autofill + browser agent, end-to-end pipeline, Flask app (PR #5); resume parser rewrite, strict matcher + `/match-job`, API hardening, fraud tuning (PR #4); combined, 96 tests passing |

## Team workflow

- Work on a branch, open a pull request, have one teammate review.
- Keep data files out of git (`.gitignore` handles this); share them on Google Drive.
  The small trained models in `models/` are the exception and are committed.
- Write Google-style docstrings for every function.

## Round 6 integration
See [ROUND6_CHANGES.md](ROUND6_CHANGES.md) for Yannik's API notes. Since then, PR #4 and PR #5
were combined: the V2 fraud check he asked for was run (results above), and the API tests
run with Flask installed.
