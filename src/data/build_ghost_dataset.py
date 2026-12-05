"""Build the ghost-job dataset from LinkedIn postings.

There is no public dataset of confirmed ghost jobs, so labels are weak labels
built from posting activity. A posting is labeled a likely ghost (1) when any
of these hold:

    * reposted: relisted 7+ days after it was first listed
    * long_open: the listing window runs past 60 days (LinkedIn default is 30)
    * duplicate: the same company has the same title in the same location
      posted more than once at the same time

These signals only show up after a posting has been live for a while, so they
are NOT used as model inputs. The model gets only what is visible the moment a
posting goes up (text, salary disclosure, company size, apply type, ...), see
``JobAI/ai/posting_features.py``. Splits are grouped by company so no company
appears in two splits, and each company is capped at 30 postings.

Example:
    python src/data/build_ghost_dataset.py --raw data/raw --out data/processed/ghost
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "JobAI"))
from ai.posting_features import (  # noqa: E402
    GHOST_CAT_COLS,
    GHOST_NUM_COLS,
    ghost_frame,
)

SEED = 42
REPOST_DAYS = 7
LONG_OPEN_DAYS = 60
MIN_WORDS = 10
# cap postings per company so a few huge posters (one company had 1,000+
# duplicate postings) cannot dominate training or the test metrics
MAX_PER_COMPANY = 30


def load_postings(raw):
    """Load LinkedIn postings and attach the latest company size/follower count."""
    cols = [
        "job_id",
        "company_id",
        "company_name",
        "title",
        "description",
        "location",
        "normalized_salary",
        "formatted_experience_level",
        "remote_allowed",
        "sponsored",
        "application_type",
        "work_type",
        "skills_desc",
        "views",
        "applies",
        "original_listed_time",
        "listed_time",
        "expiry",
    ]
    d = pd.read_csv(raw / "linkedin" / "postings.csv", usecols=cols)
    emp = pd.read_csv(raw / "linkedin" / "companies" / "employee_counts.csv")
    emp = emp.sort_values("time_recorded").drop_duplicates("company_id", keep="last")
    d = d.merge(
        emp[["company_id", "employee_count", "follower_count"]],
        on="company_id",
        how="left",
    )
    return d.rename(
        columns={
            "normalized_salary": "salary",
            "formatted_experience_level": "experience_level",
        }
    )


def add_labels(d):
    """Add the three activity signals and the combined weak label."""
    d = d.copy()
    d["repost_days"] = (d["listed_time"] - d["original_listed_time"]) / 864e5
    d["open_days"] = (d["expiry"] - d["listed_time"]) / 864e5
    tnorm = (
        d["title"]
        .fillna("")
        .str.lower()
        .str.replace(r"[^a-z ]", " ", regex=True)
        .str.split()
        .str.join(" ")
    )
    key = (
        d["company_id"].fillna(-1).astype(str)
        + "|"
        + tnorm
        + "|"
        + d["location"].fillna("")
    )
    d["dup_count"] = key.map(key.value_counts())
    d["sig_reposted"] = (d["repost_days"] >= REPOST_DAYS).astype(int)
    d["sig_long_open"] = (d["open_days"] > LONG_OPEN_DAYS).astype(int)
    d["sig_duplicate"] = ((d["dup_count"] >= 2) & d["company_id"].notna()).astype(int)
    d["ghost"] = d[["sig_reposted", "sig_long_open", "sig_duplicate"]].max(axis=1)
    return d


def split(df, seed=SEED):
    """70/15/15 split, stratified by label and grouped by company."""
    groups = (
        df["company_id"]
        .fillna(-1)
        .astype(str)
        .where(df["company_id"].notna(), "none_" + df["job_id"].astype(str))
    )
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, df["ghost"], groups))
    rest, g_rest = df.iloc[rest_idx], groups.iloc[rest_idx]
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(inner.split(rest, rest["ghost"], g_rest))
    return rest.iloc[tr_idx], rest.iloc[va_idx], df.iloc[test_idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw", type=Path)
    ap.add_argument("--out", default="data/processed/ghost", type=Path)
    args = ap.parse_args()
    log = {}

    d = add_labels(load_postings(args.raw))
    log["raw_rows"] = len(d)
    feats = ghost_frame(d)
    # keep only id/label/activity columns from the raw frame, then add features
    d = d[
        [
            "job_id",
            "company_id",
            "ghost",
            "sig_reposted",
            "sig_long_open",
            "sig_duplicate",
            "views",
            "applies",
        ]
    ].join(feats)
    del feats
    d = d[d["desc_words"] >= MIN_WORDS]
    log["after_short_drop"] = len(d)
    # drop exact text duplicates *within* a duplicate group only after labeling,
    # keeping one copy so the model does not see the same text in two splits
    d = d.drop_duplicates(subset=["company_id", "text"])
    log["after_text_dedupe"] = len(d)
    has_co = d["company_id"].notna()
    capped = (
        d[has_co]
        .sample(frac=1, random_state=SEED)
        .groupby("company_id", group_keys=False)
        .head(MAX_PER_COMPANY)
    )
    d = pd.concat([capped, d[~has_co]]).sort_index()
    log["after_company_cap"] = len(d)
    log["signal_rates"] = {
        c: float(d[c].mean())
        for c in ["sig_reposted", "sig_long_open", "sig_duplicate", "ghost"]
    }

    train, val, test = split(d)
    keep = (
        [
            "job_id",
            "company_id",
            "ghost",
            "sig_reposted",
            "sig_long_open",
            "sig_duplicate",
            "views",
            "applies",
        ]
        + ["text"]
        + GHOST_NUM_COLS
        + GHOST_CAT_COLS
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[keep].to_csv(args.out / f"{name}.csv", index=False)
        log[f"{name}_rows"] = len(part)
        log[f"{name}_ghost_rate"] = float(part["ghost"].mean())
    log["company_overlap_train_test"] = len(
        set(train.company_id.dropna()) & set(test.company_id.dropna())
    )
    log["company_overlap_train_val"] = len(
        set(train.company_id.dropna()) & set(val.company_id.dropna())
    )

    log["company_overlap_val_test"] = len(
        set(val.company_id.dropna()) & set(test.company_id.dropna())
    )
    (args.out / "build_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
