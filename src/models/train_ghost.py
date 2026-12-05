"""Train and evaluate the ghost-job classifier.

Labels are weak labels from posting activity (see src/data/build_ghost_dataset.py).
The models only see what is visible when a posting first goes up.

Models:
    * majority   - predicts the training ghost rate for everyone
    * rule       - flags "talent pool" wording or no salary listed
    * meta_hgb   - gradient boosting on the non-text features only
    * tfidf_lr   - TF-IDF (title + description) + non-text features,
                   logistic regression with balanced class weights (small C sweep)

The best model by validation PR-AUC is saved to models/ghost_model.joblib along
with the decision threshold picked on validation. Runs are logged to Weights &
Biases (offline) unless --no-wandb is passed.

Example:
    python src/models/train_ghost.py --data data/processed/ghost
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "JobAI"))
from ai.posting_features import GHOST_CAT_COLS, GHOST_NUM_COLS  # noqa: E402

SEED = 42
SIGNALS = ["sig_reposted", "sig_long_open", "sig_duplicate"]


def load(path):
    """Read one split."""
    return pd.read_csv(path, low_memory=False)


def tfidf_lr(C=1.0, ngram=(1, 2)):
    """TF-IDF on text + imputed/scaled numeric + one-hot categorical -> LR.

    Args:
        C: Inverse regularization strength.
        ngram: Word n-gram range for TF-IDF.

    Returns:
        Unfitted sklearn Pipeline.
    """
    num = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    features = ColumnTransformer(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram,
                    min_df=5,
                    max_features=60000,
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "text",
            ),
            ("num", num, GHOST_NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                GHOST_CAT_COLS,
            ),
        ]
    )
    clf = LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=3000,
        solver="liblinear",
        random_state=SEED,
    )
    return Pipeline([("features", features), ("clf", clf)])


def meta_hgb():
    """Gradient boosting on the non-text features (handles NaN natively)."""
    features = ColumnTransformer(
        [
            ("num", "passthrough", GHOST_NUM_COLS),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                GHOST_CAT_COLS,
            ),
        ]
    )
    n_num = len(GHOST_NUM_COLS)
    cat_mask = [False] * n_num + [True] * len(GHOST_CAT_COLS)
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        categorical_features=cat_mask,
        class_weight="balanced",
        random_state=SEED,
    )
    return Pipeline([("features", features), ("clf", clf)])


def rule_scores(df):
    """Rule baseline: talent-pool wording or no salary listed."""
    return ((df["pool_phrase"] == 1) | (df["has_salary"] == 0)).astype(float).values


def metrics(y, p, threshold):
    """Precision, recall, F1, PR-AUC and ROC-AUC at a threshold."""
    pred = (p >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "flagged_share": float(pred.mean()),
    }


def best_threshold(y, p):
    """Threshold that maximizes F1 on validation."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


def pr_plot(y, scores, path):
    """Precision-recall chart. Yes/no scorers (the rule) are drawn as a single point."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, s in scores.items():
        if len(np.unique(s)) <= 2:
            pred = s >= 0.5
            ax.plot(
                recall_score(y, pred),
                precision_score(y, pred, zero_division=0),
                "o",
                ms=8,
                label=f"{label} (single cutoff)",
            )
            continue
        prec, rec, _ = precision_recall_curve(y, s)
        ax.plot(
            rec,
            prec,
            lw=2,
            label=f"{label} (PR-AUC {average_precision_score(y, s):.2f})",
        )
    ax.axhline(
        y.mean(), color="#9a998f", ls="--", lw=1, label=f"random guess ({y.mean():.2f})"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Ghost-job model, test postings (unseen companies)", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/ghost", type=Path)
    ap.add_argument("--reports", default="reports", type=Path)
    ap.add_argument("--models", default="models", type=Path)
    ap.add_argument("--project", default="jobai-ghost")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("WANDB_MODE", "offline")
    (args.reports / "figures" / "ghost").mkdir(parents=True, exist_ok=True)
    args.models.mkdir(exist_ok=True)

    train, val, test = (load(args.data / f"{s}.csv") for s in ("train", "val", "test"))
    for d in (train, val, test):
        d["text"] = d["text"].fillna("")
    ytr, yva, yte = train["ghost"].values, val["ghost"].values, test["ghost"].values
    rows, scores_test = [], {}

    def log_run(name, config, m_val, m_test, secs=None):
        rows.append(
            {
                "model": name,
                **config,
                "fit_seconds": secs,
                **{f"val_{k}": v for k, v in m_val.items()},
                **{f"test_{k}": v for k, v in m_test.items()},
            }
        )
        if args.no_wandb:
            return
        import wandb

        run = wandb.init(
            project=args.project,
            name=name,
            config=config,
            reinit="finish_previous",
            dir=str(args.reports),
        )
        run.log(
            {
                **{f"val/{k}": v for k, v in m_val.items()},
                **{f"test/{k}": v for k, v in m_test.items()},
                "fit_seconds": secs,
            }
        )
        run.finish()

    # baselines
    prior = ytr.mean()
    p = lambda d: np.full(len(d), prior)
    log_run("majority", {}, metrics(yva, p(val), 0.5), metrics(yte, p(test), 0.5))
    log_run(
        "rule",
        {},
        metrics(yva, rule_scores(val), 0.5),
        metrics(yte, rule_scores(test), 0.5),
    )
    scores_test["Rule (pool wording or no salary)"] = rule_scores(test)

    candidates = {}
    # non-text model
    pipe = meta_hgb()
    t0 = time.perf_counter()
    pipe.fit(train, ytr)
    secs = time.perf_counter() - t0
    pv, pt = pipe.predict_proba(val)[:, 1], pipe.predict_proba(test)[:, 1]
    thr = best_threshold(yva, pv)
    log_run(
        "meta_hgb",
        {"threshold": thr},
        metrics(yva, pv, thr),
        metrics(yte, pt, thr),
        secs,
    )
    candidates["meta_hgb"] = (pipe, thr, average_precision_score(yva, pv), pt)
    scores_test["Gradient boosting, no text"] = pt
    print(f"meta_hgb: val PR-AUC {candidates['meta_hgb'][2]:.3f}  fit {secs:.1f}s")

    # text + meta, small sweep on C
    for C in (0.3, 1.0, 3.0):
        pipe = tfidf_lr(C=C)
        t0 = time.perf_counter()
        pipe.fit(train, ytr)
        secs = time.perf_counter() - t0
        pv, pt = pipe.predict_proba(val)[:, 1], pipe.predict_proba(test)[:, 1]
        thr = best_threshold(yva, pv)
        name = f"tfidf_lr_C{C}"
        log_run(
            name,
            {"C": C, "threshold": thr},
            metrics(yva, pv, thr),
            metrics(yte, pt, thr),
            secs,
        )
        candidates[name] = (pipe, thr, average_precision_score(yva, pv), pt)
        print(f"{name}: val PR-AUC {candidates[name][2]:.3f}  fit {secs:.1f}s")

    best_name = max(candidates, key=lambda k: candidates[k][2])
    best_pipe, best_thr, _, best_pt = candidates[best_name]
    joblib.dump(
        {
            "model": best_pipe,
            "threshold": best_thr,
            "name": best_name,
            "label": "weak label: reposted 7d+, open 60d+, or duplicate posting",
        },
        args.models / "ghost_model.joblib",
    )

    # recall of the saved model on each activity signal (test)
    pred = best_pt >= best_thr
    by_signal = {s: float(pred[test[s] == 1].mean()) for s in SIGNALS}
    by_signal["no_signal_flagged_share"] = float(pred[test["ghost"] == 0].mean())

    # grouped 5-fold CV on train+val for steadier estimates than one split
    both = pd.concat([train, val], ignore_index=True)
    groups = (
        both["company_id"]
        .fillna(-1)
        .astype(str)
        .where(both["company_id"].notna(), "none_" + both["job_id"].astype(str))
    )
    cv = {"rule": [], "meta_hgb": []}
    for tr_i, te_i in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        both, both["ghost"], groups
    ):
        a, b = both.iloc[tr_i], both.iloc[te_i]
        m = meta_hgb().fit(a, a["ghost"])
        cv["meta_hgb"].append(
            average_precision_score(b["ghost"], m.predict_proba(b)[:, 1])
        )
        cv["rule"].append(average_precision_score(b["ghost"], rule_scores(b)))
    cv_summary = {
        k: {"pr_auc_mean": float(np.mean(v)), "pr_auc_sd": float(np.std(v))}
        for k, v in cv.items()
    }
    cv_summary["base_rate"] = float(both["ghost"].mean())

    # which features the boosting model leans on (permutation importance on val)
    from sklearn.inspection import permutation_importance

    hgb = candidates["meta_hgb"][0]
    cols = GHOST_NUM_COLS + GHOST_CAT_COLS
    pi = permutation_importance(
        hgb, val[cols], yva, scoring="average_precision", n_repeats=3, random_state=SEED
    )
    importance = (
        pd.Series(pi.importances_mean, index=cols)
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    # tables
    res = pd.DataFrame(rows)
    res.to_csv(args.reports / "ghost_results.csv", index=False)

    # PR curve (text model added for comparison even when it is not the saved one)
    best_tfidf = max(
        (k for k in candidates if k.startswith("tfidf")), key=lambda k: candidates[k][2]
    )
    scores_test[f"TF-IDF + LR ({best_tfidf})"] = candidates[best_tfidf][3]
    pr_plot(yte, scores_test, args.reports / "figures" / "ghost" / "pr_curve_test.png")

    # top features of the text model (for interpretation)
    if best_name.startswith("tfidf"):
        names = best_pipe.named_steps["features"].get_feature_names_out()
        coefs = best_pipe.named_steps["clf"].coef_[0]
        order = np.argsort(coefs)
        pd.DataFrame(
            {"toward_ghost": names[order[::-1][:25]], "toward_real": names[order[:25]]}
        ).to_csv(args.reports / "ghost_top_features.csv", index=False)

    summary = {
        "best_model": best_name,
        "threshold_from_val": best_thr,
        "train_rows": len(train),
        "train_ghost_rate": float(prior),
        "test_recall_by_signal": by_signal,
        "grouped_5fold_cv": cv_summary,
        "meta_hgb_permutation_importance_val": importance,
    }
    (args.reports / "ghost_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 220)
    cols = [
        "model",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_pr_auc",
        "test_roc_auc",
        "test_flagged_share",
    ]
    print(res[cols].round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
