"""Resume-to-job match score.

Scores how well a candidate fits a posting on a 0-100 scale. A raw score is
built from five parts, then calibrated (``display_score``) so a realistic best
fit shows around 85-95. Calibration never changes the order of jobs.

    part              weight  what it measures
    required skills    0.40   share of the posting's required skills the resume has
    text similarity    0.25   TF-IDF cosine between resume text and posting text
    experience         0.15   candidate years vs the posting's minimum years
    education          0.10   candidate degree level vs the posting's minimum
    preferred skills   0.10   share of "nice to have" skills the resume has

If a posting gives no info for a part (no years asked, no preferred skills,
...), that part is dropped and the other weights are rescaled, so a posting is
not penalized for leaving something out.

Experience and education are multiplied by the text-similarity part, so
meeting the years/degree asked only counts for jobs related to the resume.

Skill shares are shrunk toward zero for postings that list only a few skills:
share = matched / (listed + 3). A posting naming 2 skills you have is weaker
evidence of fit than one naming 10 you have. (Ranking test in
src/models/eval_matcher.py: precision@20 went from 0.66 to about 0.87.)

The TF-IDF vocabulary/IDF comes from LinkedIn postings
(``src/models/build_match_index.py`` -> ``models/match_tfidf.joblib``). If that
file is missing, a vectorizer is fit on the resume + posting pair instead.
"""

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from ai.job_parser import EDU_LEVELS, EDU_PATTERNS
from ai.skills import SOFT, extract_skills, normalize_skill_list

WEIGHTS = {"required_skills": 0.40, "text_similarity": 0.25, "experience": 0.15,
           "education": 0.10, "preferred_skills": 0.10}
# cosine values above this already mean "very similar" for resume vs posting text
SIM_FULL_CREDIT = 0.35
# pseudo-count added to the number of listed skills (see module docstring)
SKILL_PRIOR = 3
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "match_tfidf.joblib"

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+"
# "Jan 2020 - Present", "2019 - 2021", "05/2024 - 08/2026", "08/2025 - Current"
DATE_RANGE_RE = re.compile(
    r"(?:(?P<m1>" + _MON + r")|(?P<n1>\d{1,2})/)?(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?P<present>present|current|now|today)|"
    r"(?:(?P<m2>" + _MON + r")|(?P<n2>\d{1,2})/)?(?P<y2>(?:19|20)\d{2}))", re.I)


@dataclass
class MatchResult:
    score: float          # 0-100 shown to users (calibrated, see display_score)
    parts: dict
    matched_skills: list = field(default_factory=list)
    missing_required: list = field(default_factory=list)
    missing_preferred: list = field(default_factory=list)
    candidate_years: float = 0.0
    reasons: list = field(default_factory=list)
    # from the strict matcher: flag anything the user should look at before applying,
    # and how much of the full weight the posting gave us something to check
    requires_review: bool = False
    evidence_coverage: float = 0.0
    raw_score: float = 0.0  # weighted sum before calibration

    def to_dict(self):
        return asdict(self)


def _month(m, default):
    return MONTHS.get(m[:3].lower(), default) if m else default


def estimate_years(text, today=None):
    """Estimate total years of experience from date ranges in resume text.

    Overlapping ranges are merged so two jobs held at once are not double
    counted. Ranges longer than 45 years are ignored.

    Args:
        text: Resume text.
        today: Date used for "Present" (defaults to today).

    Returns:
        Years of experience, rounded to one decimal.
    """
    today = today or date.today()
    spans = []
    for m in DATE_RANGE_RE.finditer(text or ""):
        m1 = int(m["n1"]) if m["n1"] and 1 <= int(m["n1"]) <= 12 else _month(m["m1"], 1)
        start = int(m["y1"]) * 12 + m1
        if m["present"]:
            end = today.year * 12 + today.month
        else:
            m2 = int(m["n2"]) if m["n2"] and 1 <= int(m["n2"]) <= 12 else \
                _month(m["m2"], 12 if not m["m2"] else 1)
            end = int(m["y2"]) * 12 + m2
        if 0 < end - start <= 45 * 12:
            spans.append((start, end))
    if not spans:
        return 0.0
    spans.sort()
    total, cur_s, cur_e = 0, *spans[0]
    for s, e in spans[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return round(total / 12, 1)


def candidate_years(profile, resume_text=""):
    """Years of experience, from the parsed jobs' dates when available.

    Using only the Experience section's dates keeps school dates
    ("08/2022 - 05/2026" under Education) from counting as work. Falls back to
    every date range in the resume when no job dates were parsed.
    """
    job_dates = " \n".join(str(e.get("dates", "")) for e in
                           (getattr(profile, "experience", []) or []) if isinstance(e, dict))
    years = estimate_years(job_dates) if job_dates.strip() else 0.0
    return years or estimate_years(resume_text)


def education_level(text, education=None):
    """Highest degree level found in resume text and the parsed education dict."""
    blob = (text or "") + " " + " ".join(str(v) for v in (education or {}).values())
    found = [lvl for lvl, pat in EDU_PATTERNS if re.search(pat, blob, re.I)]
    return max(found, key=lambda lvl: EDU_LEVELS[lvl]) if found else "none"


@lru_cache(maxsize=1)
def _vectorizer():
    if MODEL_PATH.exists():
        import joblib
        return joblib.load(MODEL_PATH)
    return None


@lru_cache(maxsize=64)
def _vector(text):
    """TF-IDF vector for a text (cached: the same resume is compared to many postings)."""
    return _vectorizer().transform([text])


def text_similarity(resume_text, job_text):
    """TF-IDF cosine similarity between resume and posting text (0-1)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not resume_text.strip() or not job_text.strip():
        return 0.0
    if _vectorizer() is None:
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(
            [resume_text, job_text])
        m = vec.transform([resume_text, job_text])
        return float(cosine_similarity(m[0], m[1])[0, 0])
    return float(cosine_similarity(_vector(resume_text),
                                   _vectorizer().transform([job_text]))[0, 0])


def candidate_skills(profile, resume_text=""):
    """Canonical skills for a candidate: parsed Skills section + skills found anywhere in the text."""
    listed = normalize_skill_list(getattr(profile, "skills", []) or [])
    return sorted(set(listed) | set(extract_skills(resume_text)))


def match(profile, job, resume_text=""):
    """Score how well a candidate fits a job.

    Args:
        profile: CandidateProfile (skills, education, experience, ...).
        job: JobPosting from ``parse_job``.
        resume_text: Full resume text (``parse_resume(...)['raw_text']``).
            Strongly recommended: skills and dates are found in all of it, not
            only in sections the parser managed to split out.

    Returns:
        MatchResult with a 0-100 score, the parts, matched/missing skills and
        plain-English reasons.
    """
    if not resume_text:
        bits = [getattr(profile, "name", "")] + list(getattr(profile, "skills", []) or [])
        for e in getattr(profile, "experience", []) or []:
            bits += [e.get("title", ""), e.get("company", "")] + list(e.get("description", []))
        resume_text = "\n".join(str(b) for b in bits)
    cand = set(candidate_skills(profile, resume_text))
    cand_lower = {s.lower() for s in cand}

    def has(skill):
        return skill.lower() in cand_lower

    # soft skills (communication, teamwork, ...) are in almost every posting and
    # can't be checked from a resume, so they are shown but not scored
    req_hard = [s for s in job.required_skills if s not in SOFT]
    pref_hard = [s for s in job.preferred_skills if s not in SOFT]

    def share(skills):
        if not skills:
            return None
        return sum(1 for s in skills if has(s)) / (len(skills) + SKILL_PRIOR)

    parts = {"required_skills": share(req_hard), "preferred_skills": share(pref_hard)}

    job_text = job.title + " . " + job.description
    sim = text_similarity(resume_text, job_text)
    parts["text_similarity"] = min(1.0, sim / SIM_FULL_CREDIT)

    years = candidate_years(profile, resume_text)
    if job.min_years > 0:
        parts["experience"] = min(1.0, years / job.min_years)
    else:
        parts["experience"] = None

    cand_edu = education_level(resume_text, getattr(profile, "education", {}))
    need = EDU_LEVELS.get(job.education_level, 0)
    if need > 0:
        have = EDU_LEVELS[cand_edu]
        parts["education"] = 1.0 if have >= need else (0.5 if have == need - 1 else 0.0)
    else:
        parts["education"] = None

    below = {k for k in ("experience", "education")
             if parts[k] is not None and parts[k] < 1.0}

    # years and degree only show fit when the job is in the candidate's field:
    # 6 years as a nurse should not count toward a contracts job, so these two
    # parts are scaled by how related the posting text is to the resume
    relevance = parts["text_similarity"]
    for key in ("experience", "education"):
        if parts[key] is not None:
            parts[key] *= relevance

    used = {k: v for k, v in parts.items() if v is not None}
    total_w = sum(WEIGHTS[k] for k in used)
    score = 100 * sum(WEIGHTS[k] * v for k, v in used.items()) / total_w if total_w else 0.0

    matched = sorted(s for s in job.all_skills if has(s))
    missing_req = sorted(s for s in req_hard if not has(s))
    missing_pref = sorted(s for s in pref_hard if not has(s))

    reasons = []
    if req_hard:
        reasons.append(f"Has {len(req_hard) - len(missing_req)} of {len(req_hard)} "
                       f"required skills")
    if missing_req:
        reasons.append("Missing: " + ", ".join(missing_req[:6]))
    if job.min_years > 0:
        ok = "meets" if years >= job.min_years else "below"
        reasons.append(f"About {years:g} years of experience, {ok} the {job.min_years:g}+ asked")
    if need > 0:
        ok = "meets" if EDU_LEVELS[cand_edu] >= need else "below"
        reasons.append(f"Education ({cand_edu.replace('_', ' ')}) {ok} the "
                       f"{job.education_level.replace('_', ' ')} asked")

    coverage = round(100 * total_w / sum(WEIGHTS.values()), 1)
    return MatchResult(score=display_score(score), raw_score=round(score, 1),
                       parts={k: (round(v, 3) if v is not None else None)
                              for k, v in parts.items()},
                       matched_skills=matched, missing_required=missing_req,
                       missing_preferred=missing_pref, candidate_years=years, reasons=reasons,
                       requires_review=bool(missing_req or below),
                       evidence_coverage=coverage)


def rank_jobs(profile, jobs, resume_text=""):
    """Score a list of JobPostings and return [(job, MatchResult)] best first."""
    scored = [(j, match(profile, j, resume_text)) for j in jobs]
    return sorted(scored, key=lambda pair: -pair[1].score)


# Calibration: raw weighted scores rarely pass ~65 because skill shares are
# shrunk. On the 3,000-posting ranking test the best fits for each test resume
# had raw scores of 45-55, the median job in the resume's own field about 26,
# and 90% of unrelated jobs under 10. This curve maps raw 45/55/67 to 85/90/94,
# never passes 100 and keeps the order of every job the same.
CALIBRATION_K = 24.0


def display_score(raw):
    """Map a raw weighted score (0-100) to the 0-100 score users see."""
    return round(100 * (1 - math.exp(-max(raw, 0.0) / CALIBRATION_K)), 1)


def label(score):
    """Plain label for a 0-100 score."""
    # on the ranking test: unrelated jobs were 90% weak and 0% strong; jobs in
    # the resume's own field were 71% good or strong
    if score >= 75:
        return "strong match"
    if score >= 55:
        return "good match"
    if score >= 35:
        return "partial match"
    return "weak match"

