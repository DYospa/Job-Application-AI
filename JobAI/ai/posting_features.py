"""Shared feature code for job postings.

The training scripts in ``src/`` and the app in ``JobAI/`` both import from
here, so a posting is turned into model features the same way at training time
and when a user runs the app.

Two feature sets:
    * fraud features: mirror ``src/data/build_dataset.py`` (v2 fraud dataset)
    * ghost features: content and company info visible the moment a posting
      goes up (the ghost *labels* come from activity that is only visible later)
"""

import html
import re

import numpy as np
import pandas as pd

URL_RE = re.compile(r"(#URL_[0-9a-f]+#|https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"(#EMAIL_[0-9a-f]+#|[\w.+-]+@[\w-]+\.[\w.]+)", re.I)
PHONE_RE = re.compile(r"(#PHONE_[0-9a-f]+#|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4})", re.I)
TAG_RE = re.compile(r"<[^>]+>")
MONEY_RE = re.compile(r"(?:\$\s?\d|earn\b|per week|/week|weekly pay|cash)", re.I)

# phrases companies use when a posting is for a talent pool, not a real opening
POOL_RE = re.compile(
    r"talent (?:pool|community|pipeline)|future (?:openings|opportunities|needs)"
    r"|always (?:looking|accepting|hiring)|evergreen|pipeline of|general application"
    r"|not (?:an|a) (?:active|current) (?:opening|position)|upcoming (?:openings|needs)", re.I)
# vague "we'll find a role for you" wording
VAGUE_RE = re.compile(r"various (?:roles|positions)|multiple (?:openings|positions|roles)"
                      r"|fast[- ]paced|rockstar|ninja|self[- ]starter|other duties as assigned", re.I)

FRAUD_NUM_COLS = ["has_company", "has_location", "has_salary", "has_experience",
                  "has_employment_type", "has_url", "has_email", "has_phone",
                  "money_words", "title_all_caps", "desc_words", "title_words"]
FRAUD_CAT_COLS = ["employment_type"]

GHOST_NUM_COLS = ["has_salary", "has_experience_level", "remote_allowed", "sponsored",
                  "log_employees", "log_followers", "desc_words", "title_words",
                  "pool_phrase", "vague_words", "has_skills_desc"]
GHOST_CAT_COLS = ["application_type", "work_type", "experience_level"]


def clean_text(text):
    """Normalize posting text (same steps as the v2 dataset build).

    Unescapes HTML, strips tags, swaps URLs/emails/phones for plain tokens,
    splits glued words (``programSupport`` -> ``program Support``) and
    collapses whitespace.

    Args:
        text: Raw description or title (may be NaN or None).

    Returns:
        Cleaned string ("" for missing input).
    """
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = TAG_RE.sub(" ", t)
    t = URL_RE.sub(" urltoken ", t)
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = PHONE_RE.sub(" phonetoken ", t)
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_employment(value):
    """Map employment-type spellings to one small label set."""
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    v = value.lower()
    if "full" in v and "part" in v:
        return "full_or_part_time"
    if "full" in v or "permanent" in v:
        return "full_time"
    if "part" in v:
        return "part_time"
    if "contract" in v or "temp" in v:
        return "contract_temp"
    if "intern" in v:
        return "internship"
    return "other"


def _present(value):
    """1 if a field has a real (non-empty) value, else 0."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    s = str(value).strip()
    return int(s != "" and s.lower() != "nan")


def _title_all_caps(title):
    letters = re.sub(r"[^A-Za-z]", "", title)
    return int(len(letters) > 3 and letters.isupper())


def fraud_features(posting):
    """Turn one posting dict into the one-row frame the fraud model expects.

    Args:
        posting: Dict with any of: title, description, company, location,
            employment_type, experience, salary.

    Returns:
        pandas DataFrame with one row (``text`` + fraud feature columns).
    """
    title = clean_text(posting.get("title"))
    desc = clean_text(posting.get("description"))
    row = {
        "title": title, "description": desc,
        "employment_type": norm_employment(posting.get("employment_type")),
        "has_company": _present(posting.get("company")),
        "has_location": _present(posting.get("location")),
        "has_salary": _present(posting.get("salary")),
        "has_experience": _present(posting.get("experience")),
        "desc_words": len(desc.split()), "title_words": len(title.split()),
        "has_url": int("urltoken" in desc), "has_email": int("emailtoken" in desc),
        "has_phone": int("phonetoken" in desc),
        "money_words": int(bool(MONEY_RE.search(desc))),
        "title_all_caps": _title_all_caps(title),
    }
    row["has_employment_type"] = int(row["employment_type"] != "unknown")
    row["text"] = title + " . " + desc
    return pd.DataFrame([row])


def ghost_frame(df):
    """Build ghost-model features for a frame of postings.

    Expected columns (missing ones are treated as unknown): title, description,
    salary, experience_level, remote_allowed, sponsored, employee_count,
    follower_count, application_type, work_type, skills_desc.

    Args:
        df: DataFrame of postings.

    Returns:
        DataFrame with ``text`` plus GHOST_NUM_COLS and GHOST_CAT_COLS.
    """
    def col(name):
        return df[name] if name in df else pd.Series([np.nan] * len(df), index=df.index)

    title = col("title").map(clean_text)
    desc = col("description").map(clean_text)
    out = pd.DataFrame(index=df.index)
    out["text"] = title + " . " + desc
    out["has_salary"] = col("salary").map(_present)
    exp = col("experience_level").astype("string").str.strip().str.lower()
    out["has_experience_level"] = exp.notna().astype(int)
    out["experience_level"] = exp.fillna("unknown")
    out["remote_allowed"] = pd.to_numeric(col("remote_allowed"), errors="coerce").fillna(0).clip(0, 1)
    out["sponsored"] = pd.to_numeric(col("sponsored"), errors="coerce").fillna(0).clip(0, 1)
    # company size is often unknown for a new posting: NaN is imputed in the model
    out["log_employees"] = np.log1p(pd.to_numeric(col("employee_count"), errors="coerce"))
    out["log_followers"] = np.log1p(pd.to_numeric(col("follower_count"), errors="coerce"))
    # count words without building a list per posting (keeps memory low on 120k rows)
    out["desc_words"] = desc.str.count(r"\S+").fillna(0)
    out["title_words"] = title.str.count(r"\S+").fillna(0)
    out["pool_phrase"] = desc.str.contains(POOL_RE).astype(int)
    out["vague_words"] = desc.str.count(VAGUE_RE)
    out["has_skills_desc"] = col("skills_desc").map(_present)
    out["application_type"] = col("application_type").fillna("unknown").astype(str)
    out["work_type"] = col("work_type").fillna("unknown").astype(str).str.upper()
    return out
