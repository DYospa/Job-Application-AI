# Dataset card: JobAI ghost-job postings

## Summary
LinkedIn job postings with a weak label for "likely ghost job" (a posting the company may not
really be filling), built to train the JobAI ghost warning. 84,540 postings, 11.8% labeled
likely ghost. Split 70/15/15 into train/val/test, grouped by company.

Built by `src/data/build_ghost_dataset.py` from Kaggle "LinkedIn Job Postings 2023-24"
(arshkon): `postings.csv` plus `companies/employee_counts.csv`.

## How the label is made
No public dataset has confirmed ghost jobs, so the label comes from posting activity. A posting
is labeled 1 if any of these hold:

| Signal | Rule | Share of postings |
|---|---|---|
| reposted | `listed_time` is 7+ days after `original_listed_time` | 1.6% |
| long_open | `expiry - listed_time` is over 60 days (LinkedIn default is 30) | 4.6% |
| duplicate | same company, same normalized title, same location, posted 2+ times | 6.0% |
| **ghost (any of the above)** | | **11.8%** |

These are signs of a posting kept up for a long time or used to collect applicants, not proof.
A company can repost a real job it is struggling to fill, and a staffing agency can post the
same title many times for real openings.

## Lineage
1. Load postings, attach each company's latest employee and follower count.
2. Compute the three signals and the label.
3. Build the model features (below), drop descriptions under 10 words.
4. Drop exact duplicate text within a company (keep one copy, so the same text can't be in two
   splits).
5. Cap each company at 30 postings (random, seed 42). Without the cap one company had 1,044 of
   the 2,079 ghost postings in the test split.
6. Split 70/15/15 with StratifiedGroupKFold by company (no company in two splits). Seed 42.

## Fields
| Field | Meaning |
|---|---|
| job_id, company_id | LinkedIn ids |
| ghost | Target: 1 = likely ghost |
| sig_reposted, sig_long_open, sig_duplicate | The three signals (labels only, not model inputs) |
| views, applies | Activity counts (not model inputs) |
| text | Cleaned title + description |
| has_salary, has_experience_level, has_skills_desc | Field is filled in |
| remote_allowed, sponsored | 0/1 from LinkedIn |
| log_employees, log_followers | log(1 + company size / followers), NaN if unknown |
| desc_words, title_words | Word counts |
| pool_phrase | "talent pool", "future openings", "always accepting" style wording |
| vague_words | Count of vague phrases ("multiple openings", "self-starter", ...) |
| application_type, work_type, experience_level | LinkedIn categories ("unknown" if missing) |

Model inputs are only fields visible when a posting first goes up. Feature code is shared with
the app in `JobAI/ai/posting_features.py`.

## Known issues and limitations
- Weak labels: some labeled ghosts are real jobs, and many real ghost jobs show none of the
  three signals during the short collection window.
- The collection window is short (most postings listed March to April 2024), so long-term
  reposting is mostly not visible.
- long_open is concentrated in postings with no experience level (16% vs under 1%), which looks
  like a posting-channel effect. The model leans on this.
- Company size and followers help the model, so it partly learns which kinds of companies
  post this way, not only which postings are ghosts.
- English, US postings only.

## Intended use
Training and evaluating the JobAI ghost warning, shown to users as "possible ghost job" with
reasons. Not for judging specific employers.

## License
Follows the Kaggle license of the LinkedIn dataset (check the dataset page before sharing).
