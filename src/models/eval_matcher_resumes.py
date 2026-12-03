"""Evaluate the match score on a labeled resume dataset.

Data: Kaggle "Resume Dataset" (snehaanbhawal), Resume/Resume.csv: 2,484 real
resumes from livecareer.com, each labeled with one of 24 job categories.

Test: every resume ranks the same pool of LinkedIn postings. A posting is
relevant when its title belongs to the resume's category (title rules below).
We report precision@10 and @20 per resume, averaged per category, for the full
score and for single parts (ablation), against a random baseline.

Six categories are left out because they mix unrelated jobs under one label
(ADVOCATE: patient, victim and customer advocates; ARTS, AGRICULTURE, APPAREL,
AUTOMOBILE, BPO: mostly other occupations), so "relevant" can't be defined
from a job title.

Scoring is done in batch (all resumes x all postings) for speed. Before any
results are written, a random sample of pairs is checked against
``ai.matcher.match`` and the script stops if any raw score differs.

Example:
    python src/models/eval_matcher_resumes.py --resumes data/raw/resumes/Resume.csv
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "JobAI"))
from ai.job_parser import EDU_LEVELS, parse_job  # noqa: E402
from ai.matcher import (SIM_FULL_CREDIT, SKILL_PRIOR, WEIGHTS, _vectorizer, candidate_skills,  # noqa: E402
                        candidate_years, education_level, match)
from ai.pipeline import load_candidate  # noqa: E402
from ai.skills import SOFT  # noqa: E402

SEED = 42
PER_FAMILY = 100
OTHER = 2000
# resume category -> LinkedIn job titles that belong to it (a title must match exactly one)
FAMILIES = {
    "ACCOUNTANT": r"accountant|accounting|bookkeep|auditor|accounts (?:payable|receivable)",
    "AVIATION": r"aviation|aircraft|avionics|airframe|\ba&p\b|\bpilot\b|flight (?:attendant|instructor)",
    "BANKING": r"\bbank|banker|teller|loan officer|loan processor|credit analyst",
    "BUSINESS-DEVELOPMENT": r"business development|\bbdr\b",
    "CHEF": r"\bchef|\bcook\b|culinary|kitchen manager",
    "CONSTRUCTION": r"construction|superintendent|carpenter|\bestimator|foreman",
    "CONSULTANT": r"consultant",
    "DESIGNER": r"designer|graphic design",
    "DIGITAL-MEDIA": r"digital marketing|social media|digital media|content (?:creator|strategist|specialist)|\bseo\b",
    "ENGINEERING": r"\bengineer|engineering",
    "FINANCE": r"\bfinance|financial analyst|\bfp&a\b|treasury|financial (?:manager|director|planning)",
    "FITNESS": r"fitness|personal trainer|\byoga\b|pilates|\bgym\b|strength coach",
    "HEALTHCARE": r"\bnurse|\brn\b|medical|clinical|patient|health ?care|physician|therapist|pharmac|caregiver|\bcna\b",
    "HR": r"\bhr\b|human resources|recruit|talent acquisition|payroll|benefits (?:specialist|administrator)",
    "INFORMATION-TECHNOLOGY": r"information technology|\bit (?:specialist|manager|support|director|technician|analyst|administrator)|help ?desk|desktop support|systems administrator|network administrator|technical support",
    "PUBLIC-RELATIONS": r"public relations|\bpr (?:manager|specialist|coordinator)|communications (?:manager|specialist|coordinator|director)|media relations",
    "SALES": r"\bsales\b|account executive",
    "TEACHER": r"teacher|teaching|\btutor|educator|preschool|kindergarten",
}
EXCLUDED = ["ADVOCATE", "AGRICULTURE", "APPAREL", "ARTS", "AUTOMOBILE", "BPO"]
PARTS = ["required_skills", "preferred_skills", "text_similarity", "experience", "education"]


def family_of(title):
    t = str(title).lower()
    hits = [f for f, pat in FAMILIES.items() if re.search(pat, t)]
    return hits[0] if len(hits) == 1 else ("ambiguous" if hits else "other")


def build_pool(raw):
    d = pd.read_csv(raw / "linkedin" / "postings.csv",
                    usecols=["title", "company_name", "description"]).dropna(subset=["description"])
    d["family"] = d["title"].map(family_of)
    parts = []
    for f in FAMILIES:
        g = d[d.family == f]
        parts.append(g.sample(min(PER_FAMILY, len(g)), random_state=SEED))
    parts.append(d[d.family == "other"].sample(OTHER, random_state=SEED))
    return pd.concat(parts, ignore_index=True)


class JobMatrix:
    """Job-side features for batch scoring (same rules as ai.matcher.match)."""

    def __init__(self, jobs):
        self.jobs = jobs
        req = [[s.lower() for s in j.required_skills if s not in SOFT] for j in jobs]
        pref = [[s.lower() for s in j.preferred_skills if s not in SOFT] for j in jobs]
        vocab = sorted({s for lst in req + pref for s in lst})
        self.index = {s: i for i, s in enumerate(vocab)}
        self.R = np.zeros((len(jobs), len(vocab)), dtype=np.float32)
        self.P = np.zeros_like(self.R)
        for i, (r, p) in enumerate(zip(req, pref)):
            for s in r:
                self.R[i, self.index[s]] = 1
            for s in p:
                self.P[i, self.index[s]] = 1
        self.n_req, self.n_pref = self.R.sum(1), self.P.sum(1)
        self.min_years = np.array([j.min_years for j in jobs], dtype=float)
        self.need = np.array([EDU_LEVELS.get(j.education_level, 0) for j in jobs], dtype=float)
        self.X = _vectorizer().transform([j.title + " . " + j.description for j in jobs])

    def parts(self, profile, text):
        """All five parts for one candidate against every job (NaN = part not used)."""
        cand = np.zeros(len(self.index), dtype=np.float32)
        for s in candidate_skills(profile, text):
            if s.lower() in self.index:
                cand[self.index[s.lower()]] = 1
        req = np.where(self.n_req > 0, (self.R @ cand) / (self.n_req + SKILL_PRIOR), np.nan)
        pref = np.where(self.n_pref > 0, (self.P @ cand) / (self.n_pref + SKILL_PRIOR), np.nan)
        vec = _vectorizer().transform([text])
        sim = np.asarray((self.X @ vec.T).todense()).ravel()
        txt = np.minimum(1.0, sim / SIM_FULL_CREDIT)
        years = candidate_years(profile, text)
        with np.errstate(divide="ignore", invalid="ignore"):
            exp = np.where(self.min_years > 0, np.minimum(1.0, years / self.min_years), np.nan)
        have = EDU_LEVELS[education_level(text, getattr(profile, "education", {}))]
        edu = np.where(self.need > 0,
                       np.where(have >= self.need, 1.0, np.where(have == self.need - 1, 0.5, 0.0)),
                       np.nan)
        exp, edu = exp * txt, edu * txt
        return {"required_skills": req, "preferred_skills": pref, "text_similarity": txt,
                "experience": exp, "education": edu}


def raw_score(parts):
    """Weighted average of the parts that are present (same as ai.matcher.match)."""
    num = np.zeros_like(parts["text_similarity"])
    den = np.zeros_like(num)
    for k in PARTS:
        v = parts[k]
        ok = ~np.isnan(v)
        num += np.where(ok, WEIGHTS[k] * v, 0)
        den += np.where(ok, WEIGHTS[k], 0)
    return 100 * num / np.where(den > 0, den, 1)


def precision(scores, fams, target, k, rng=None):
    # ties broken at random so constant scores don't get lucky ordering
    tieb = rng.random(len(scores)) if rng is not None else np.zeros(len(scores))
    order = np.lexsort((tieb, -scores))[:k]
    return float(np.mean(fams[order] == target))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--resumes", default=ROOT / "data/raw/resumes/Resume.csv", type=Path)
    ap.add_argument("--raw", default=ROOT / "data/raw", type=Path)
    ap.add_argument("--reports", default=ROOT / "reports", type=Path)
    ap.add_argument("--check-pairs", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()

    res = pd.read_csv(args.resumes)
    res = res[res.Category.isin(FAMILIES)].reset_index(drop=True)
    pool = build_pool(args.raw)
    jobs = [parse_job({"title": t, "company": c, "description": s})
            for t, c, s in zip(pool.title, pool.company_name, pool.description)]
    fams = pool["family"].to_numpy()
    jm = JobMatrix(jobs)
    print(f"{len(res)} resumes, {len(jobs)} postings, parsed in {time.time() - t0:.0f}s")

    rng = np.random.default_rng(SEED)
    cands, rows = [], []
    for rid, cat, text in zip(res.ID, res.Category, res.Resume_str):
        cand = load_candidate(str(text))
        cands.append(cand)
        parts = jm.parts(cand.profile, cand.resume_text)
        full = raw_score(parts)
        variants = {"full_score": full, "random": rng.random(len(jobs))}
        for k in ("required_skills", "text_similarity"):
            variants[f"only_{k}"] = np.nan_to_num(parts[k], nan=-1.0)
        row = {"id": rid, "category": cat}
        for name, sc in variants.items():
            row[f"{name}_p10"] = precision(sc, fams, cat, 10, rng)
            row[f"{name}_p20"] = precision(sc, fams, cat, 20, rng)
        row["top1_title"] = jobs[int(np.argmax(full))].title
        row["top1_family"] = fams[int(np.argmax(full))]
        rows.append(row)
    print(f"scored all pairs in {time.time() - t0:.0f}s")

    # the batch scores must equal the real matcher before we trust anything
    checker = random.Random(SEED)
    worst = 0.0
    for _ in range(args.check_pairs):
        i, j = checker.randrange(len(cands)), checker.randrange(len(jobs))
        c = cands[i]
        batch = round(float(raw_score(jm.parts(c.profile, c.resume_text))[j]), 1)
        real = match(c.profile, jobs[j], c.resume_text).raw_score
        worst = max(worst, abs(batch - real))
    if worst > 0.11:
        sys.exit(f"Batch scorer disagrees with ai.matcher.match (max diff {worst}); not writing results")
    print(f"checked {args.check_pairs} random pairs against ai.matcher.match: max diff {worst}")

    out = pd.DataFrame(rows)
    out.to_csv(args.reports / "matcher_eval_resumes.csv", index=False)
    metric_cols = [c for c in out.columns if c.endswith(("_p10", "_p20"))]
    per_cat = out.groupby("category")[metric_cols].mean()
    per_cat["resumes"] = out.groupby("category").size()
    per_cat["relevant_in_pool"] = [int((fams == c).sum()) for c in per_cat.index]
    overall_macro = per_cat[metric_cols].mean().round(3).to_dict()
    overall_micro = out[metric_cols].mean().round(3).to_dict()
    summary = {
        "resumes": len(out), "postings_in_pool": len(jobs),
        "categories_used": list(FAMILIES), "categories_excluded": EXCLUDED,
        "macro_avg_over_categories": overall_macro, "avg_over_resumes": overall_micro,
        "per_category_full_score": per_cat[["resumes", "relevant_in_pool", "full_score_p10",
                                            "full_score_p20", "random_p20"]].round(3)
        .reset_index().to_dict("records"),
        "batch_vs_matcher_max_diff": worst,
        "top1_in_own_category": float((out.top1_family == out.category).mean()),
    }
    (args.reports / "matcher_eval_resumes.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print(per_cat[["resumes", "relevant_in_pool", "full_score_p10", "full_score_p20",
                   "only_text_similarity_p20", "only_required_skills_p20", "random_p20"]]
          .round(2).sort_values("full_score_p20", ascending=False).to_string())
    print(json.dumps({k: summary[k] for k in ("macro_avg_over_categories", "avg_over_resumes",
                                              "top1_in_own_category")}, indent=2))


if __name__ == "__main__":
    main()
