"""Evaluate the resume-to-job matcher with a ranking test.

Six test resumes (JobAI/tests/fixtures/resumes/, one per occupation) are each
ranked against the same pool of LinkedIn postings. A posting counts as
relevant when its title belongs to the resume's occupation (title keyword
rules below). We report precision@10 and @20 for the full score and for each
part on its own (ablation), so we can see what each part adds.

The pool has 150 postings per occupation plus 2,100 postings from other
occupations (3,000 total), so a random ranking gets about 5% precision.

Example:
    python src/models/eval_matcher.py --raw data/raw
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "JobAI"))
from ai.candidate_profile import build_candidate_profile  # noqa: E402
from ai.job_parser import parse_job  # noqa: E402
from ai.matcher import WEIGHTS, match  # noqa: E402
from ai.resume_parser import parse_resume  # noqa: E402

SEED = 42
FAMILIES = {
    "data_scientist": r"data scien|data analyst|machine learning|analytics engineer|"
                      r"business intelligence|bi analyst|statistician",
    "registered_nurse": r"registered nurse|\brn\b|nurse",
    "accountant": r"accountant|accounting|bookkeep|auditor|controller",
    "truck_driver": r"truck driver|cdl|driver.*class a|otr|delivery driver|tractor",
    "software_engineer": r"software (?:engineer|developer)|full[- ]stack|back[- ]end|"
                         r"front[- ]end|java developer|web developer",
    "marketing_coordinator": r"marketing|social media|seo|brand|content",
}
PER_FAMILY = 150
OTHER = 2100


def family_of(title):
    t = str(title).lower()
    hits = [f for f, pat in FAMILIES.items() if re.search(pat, t)]
    return hits[0] if len(hits) == 1 else ("ambiguous" if hits else "other")


def precision_at(ranked_fams, fam, k):
    return float(np.mean([f == fam for f in ranked_fams[:k]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default=ROOT / "data/raw", type=Path)
    ap.add_argument("--reports", default=ROOT / "reports", type=Path)
    args = ap.parse_args()

    d = pd.read_csv(args.raw / "linkedin" / "postings.csv",
                    usecols=["job_id", "title", "company_name", "description"])
    d = d.dropna(subset=["description"])
    d["family"] = d["title"].map(family_of)
    parts = [d[d.family == f].sample(PER_FAMILY, random_state=SEED) for f in FAMILIES]
    parts.append(d[d.family == "other"].sample(OTHER, random_state=SEED))
    pool = pd.concat(parts, ignore_index=True)
    jobs = [parse_job({"title": t, "company": c, "description": s})
            for t, c, s in zip(pool.title, pool.company_name, pool.description)]
    fams = pool["family"].tolist()

    rows, examples = [], {}
    for fam in FAMILIES:
        path = ROOT / "JobAI" / "tests" / "fixtures" / "resumes" / f"{fam}.txt"
        parsed = parse_resume(str(path))
        profile = build_candidate_profile(parsed)
        results = [match(profile, j, parsed["raw_text"]) for j in jobs]
        variants = {"full_score": [r.score for r in results]}
        for part in WEIGHTS:
            variants[f"only_{part}"] = [(r.parts.get(part) if r.parts.get(part) is not None
                                         else -1) for r in results]
        for name, scores in variants.items():
            order = np.argsort(-np.array(scores), kind="stable")
            ranked = [fams[i] for i in order]
            rows.append({"resume": fam, "variant": name,
                         "p_at_10": precision_at(ranked, fam, 10),
                         "p_at_20": precision_at(ranked, fam, 20)})
        order = np.argsort(-np.array(variants["full_score"]), kind="stable")[:5]
        examples[fam] = [{"title": jobs[i].title, "score": results[i].score} for i in order]

    res = pd.DataFrame(rows)
    res.to_csv(args.reports / "matcher_eval.csv", index=False)
    summary = res.groupby("variant")[["p_at_10", "p_at_20"]].mean().round(3)
    summary["random_baseline"] = round(PER_FAMILY / len(pool), 3)
    out = {"pool_size": len(pool), "summary": summary.reset_index().to_dict("records"),
           "per_resume_full_score": res[res.variant == "full_score"]
           .drop(columns="variant").to_dict("records"),
           "top5_examples": examples}
    (args.reports / "matcher_eval.json").write_text(json.dumps(out, indent=2))
    pd.set_option("display.width", 200)
    print(summary.to_string())
    print(res[res.variant == "full_score"].to_string(index=False))
    for fam, ex in examples.items():
        print(fam, [f"{e['title']} ({e['score']})" for e in ex])


if __name__ == "__main__":
    main()
