"""Screen a job posting for fraud and ghost-job risk.

Loads the trained models from ``models/``:
    * tfidf_lr_baseline.joblib  fraud model (src/models/train_baseline.py);
      threshold read from reports/baseline_summary.json
    * ghost_model.joblib        ghost model + threshold (src/models/train_ghost.py)

Each result comes with plain-English red flags so the user can see why a
posting was flagged. If a model file is missing, that check is skipped and the
result says so (the app still runs).
"""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ai.posting_features import (MONEY_RE, POOL_RE, clean_text, fraud_features,
                                 ghost_frame)

ROOT = Path(__file__).resolve().parents[2]
FRAUD_MODEL = ROOT / "models" / "tfidf_lr_baseline.joblib"
FRAUD_SUMMARY = ROOT / "reports" / "baseline_summary.json"
GHOST_MODEL = ROOT / "models" / "ghost_model.joblib"
DEFAULT_FRAUD_THRESHOLD = 0.73
GHOST_META = ("experience_level", "application_type", "employee_count", "follower_count")


@dataclass
class ScreenResult:
    fraud_prob: float = None
    fraud_flag: bool = False
    ghost_prob: float = None
    ghost_flag: bool = False
    verdict: str = "ok"            # ok | caution | blocked
    red_flags: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@lru_cache(maxsize=1)
def _fraud():
    if not FRAUD_MODEL.exists():
        return None, None
    import joblib
    thr = DEFAULT_FRAUD_THRESHOLD
    if FRAUD_SUMMARY.exists():
        thr = json.loads(FRAUD_SUMMARY.read_text()).get("threshold_from_val", thr)
    return joblib.load(FRAUD_MODEL), float(thr)


@lru_cache(maxsize=1)
def _ghost():
    if not GHOST_MODEL.exists():
        return None, None
    import joblib
    bundle = joblib.load(GHOST_MODEL)
    return bundle["model"], float(bundle["threshold"])


def _to_days(value):
    """Timestamp (ms epoch, s epoch or ISO date string) -> days since 1970; None if missing."""
    if value is None or value == "" or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        v = float(value)
        return (v / 1000 if v > 1e11 else v) / 86400
    except (TypeError, ValueError):
        try:
            ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.timestamp() / 86400


def fraud_red_flags(posting):
    """Readable reasons a posting looks like a scam (rules, shown next to the model score)."""
    desc = clean_text(posting.get("description"))
    flags = []
    if not str(posting.get("company") or "").strip():
        flags.append("No company name given")
    if "emailtoken" in desc:
        flags.append("Asks you to reply to an email address in the posting")
    if "phonetoken" in desc:
        flags.append("Gives a phone number to text or call instead of an application")
    if MONEY_RE.search(desc):
        flags.append("Talks up pay or quick money ('earn', '$ per week', 'cash')")
    if re.search(r"no experience (?:needed|required)|work from home.{0,40}(?:\$|earn)|"
                 r"wire transfer|gift card|check (?:deposit|cashing)|bank details|"
                 r"pay (?:for|a fee)|training fee|starter kit", desc, re.I):
        flags.append("Mentions fees, payments, check deposits or 'no experience' easy money")
    if len(desc.split()) < 60:
        flags.append("Very short description")
    return flags


def ghost_red_flags(posting):
    """Readable reasons a posting may be a ghost job, including activity info if given."""
    desc = clean_text(posting.get("description"))
    flags = []
    if POOL_RE.search(desc):
        flags.append("Wording suggests a talent pool / future openings, not a current role")
    if not str(posting.get("salary") or "").strip():
        flags.append("No salary listed")
    first = _to_days(posting.get("original_listed_time") or posting.get("first_posted"))
    last = _to_days(posting.get("listed_time") or posting.get("posted"))
    expiry = _to_days(posting.get("expiry"))
    if first is not None and last is not None and last - first >= 7:
        flags.append(f"Reposted {last - first:.0f} days after it was first listed")
    if last is not None and expiry is not None and expiry - last > 60:
        flags.append(f"Listing set to stay open {expiry - last:.0f} days (usual is 30)")
    days_open = posting.get("days_open")
    if days_open not in (None, "") and float(days_open) > 60:
        flags.append(f"Has been open for {float(days_open):.0f} days")
    if int(posting.get("duplicate_count") or 0) >= 2:
        flags.append("Same title posted more than once by this company at this location")
    return flags


def screen(posting):
    """Run the fraud and ghost checks on one posting.

    Args:
        posting: Dict with title, description, company, location,
            employment_type, salary, experience/experience_level and any
            optional extras (employee_count, application_type, listed_time, ...).

    Returns:
        ScreenResult.
    """
    res = ScreenResult()
    fraud_model, fraud_thr = _fraud()
    if fraud_model is not None:
        res.fraud_prob = round(float(fraud_model.predict_proba(fraud_features(posting))[:, 1][0]),
                               3)
        res.fraud_flag = res.fraud_prob >= fraud_thr
    else:
        res.notes.append("Fraud model not found: run src/models/train_baseline.py")

    ghost_model, ghost_thr = _ghost()
    # The ghost model leans on LinkedIn-only fields (experience level, apply
    # type, company size). A posting pasted by a user has none of them, and
    # "missing" is exactly what the model learned to treat as a ghost sign, so
    # for those postings the model is skipped and only direct evidence counts.
    has_meta = any(str(posting.get(k) or "").strip() for k in GHOST_META)
    if ghost_model is not None and not has_meta:
        res.notes.append("Ghost model skipped: posting has no LinkedIn details "
                         "(experience level, apply type, company size)")
    elif ghost_model is not None:
        row = dict(posting)
        row.setdefault("experience_level", posting.get("experience"))
        res.ghost_prob = round(float(ghost_model.predict_proba(
            ghost_frame(pd.DataFrame([row])))[:, 1][0]), 3)
        res.ghost_flag = res.ghost_prob >= ghost_thr
    else:
        res.notes.append("Ghost model not found: run src/models/train_ghost.py")

    f_flags, g_flags = fraud_red_flags(posting), ghost_red_flags(posting)
    # activity signals and talent-pool wording are strong enough to warn on their own
    observed_ghost = any(f.startswith(("Reposted", "Listing set", "Has been open", "Same title",
                                       "Wording suggests")) for f in g_flags)
    if res.fraud_flag:
        res.verdict = "blocked"
        res.red_flags = f_flags or ["Fraud model score is high"]
    elif res.ghost_flag or observed_ghost:
        res.verdict = "caution"
        res.red_flags = g_flags or ["Ghost model score is high"]
    # ok postings get no warnings: the rule hints alone (e.g. a "$" salary) are too noisy
    return res
