"""Fit the TF-IDF vectorizer the matcher uses for resume vs posting similarity.

IDF weights come from LinkedIn postings, so common job-ad words ("team",
"opportunity") count for little and specific words ("phlebotomy", "pyspark")
count for a lot.

Example:
    python src/models/build_match_index.py --raw data/raw --out models/match_tfidf.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "JobAI"))
from ai.posting_features import clean_text  # noqa: E402

SEED = 42


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw", type=Path)
    ap.add_argument("--out", default="models/match_tfidf.joblib", type=Path)
    ap.add_argument("--n", type=int, default=30000, help="postings to fit on")
    args = ap.parse_args()

    d = pd.read_csv(args.raw / "linkedin" / "postings.csv", usecols=["title", "description"])
    d = d.dropna(subset=["description"]).sample(min(args.n, len(d)), random_state=SEED)
    texts = (d["title"].fillna("") + " . " + d["description"]).map(clean_text)
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=5, max_df=0.5,
                          max_features=40000, ngram_range=(1, 1))
    vec.fit(texts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, args.out)
    print(f"fit on {len(texts):,} postings, vocab {len(vec.vocabulary_):,} -> {args.out}")


if __name__ == "__main__":
    main()
