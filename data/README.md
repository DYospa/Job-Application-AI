# Data

Raw and processed data are not stored in git (too large). Put files here locally.

## Raw files (`data/raw/`)

| File | Download from |
|---|---|
| `fake_job_postings.csv` | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction |
| `Fake_Postings.csv` | https://www.kaggle.com/datasets/srisaisuhassanisetty/fake-job-postings/data |
| `linkedin/postings.csv` | https://www.kaggle.com/datasets/arshkon/linkedin-job-postings (unzip into `linkedin/`) |
| `us_jobpostings_kaggle.zip` | https://www.kaggle.com/datasets/techmap/us-job-postings-from-2023-05-05 |

Then run `python src/data/flatten_techmap.py --zip data/raw/us_jobpostings_kaggle.zip --out data/raw`
to create `techmap_flat.csv` and `techmap_text.jsonl`.

## Processed data (`data/processed/v2/`)

Created by `python src/data/build_dataset.py`. Shared copy: **[add Google Drive link]**

| File | Rows | Fraud |
|---|---|---|
| train.csv | 14,492 | 487 |
| val.csv | 2,898 | 97 |
| test.csv | 2,898 | 97 |
| train_with_synthetic.csv | train + 10,000 synthetic | comparison only |
| build_log.json | counts at each build step | |

## Ghost-job data (`data/processed/ghost/`)

Created by `python src/data/build_ghost_dataset.py` (needs `linkedin/postings.csv` and
`linkedin/companies/employee_counts.csv`). See `docs/ghost_dataset_card.md`.

| File | Rows | Likely ghost |
|---|---|---|
| train.csv | 60,387 | 11.8% |
| val.csv | 12,079 | 11.8% |
| test.csv | 12,074 | 11.8% |
| build_log.json | counts at each build step | |

## Resumes (`data/raw/resumes/`)

Kaggle "Resume Dataset" (snehaanbhawal): put `Resume/Resume.csv` here as
`data/raw/resumes/Resume.csv`. 2,484 resumes from livecareer.com with a job category label
(24 categories). Used by `src/models/eval_matcher_resumes.py` to test the match score.

## O*NET (optional, `data/raw/onet/`)

Put O*NET's `Technology Skills.txt` here (https://www.onetcenter.org/database.html, text
format) and the skill vocabulary in `JobAI/ai/skills.py` adds O*NET's hot technologies on load.

## Models (`models/`, in git)

| File | What it is | Made by |
|---|---|---|
| tfidf_lr_baseline.joblib | fraud model | src/models/train_baseline.py |
| ghost_model.joblib | ghost-job model + threshold | src/models/train_ghost.py |
| match_tfidf.joblib | word weights for the match score's text similarity | src/models/build_match_index.py |

About 5 MB together. Saved with scikit-learn 1.9; an older version may print warnings when
loading them. Retraining overwrites these files; commit the new ones with the code change
that produced them. Only load .joblib files from this repo: loading one can run code.

## v1 (`data/v1/`)

First merged dataset from `src/v1/` (four sources, balanced 50/50). Kept for reference. Not used
for training: 94% of its fraud rows came from the synthetic file. See `reports/eda_v2.pdf`, section 10.
