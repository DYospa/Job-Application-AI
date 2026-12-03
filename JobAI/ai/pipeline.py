"""End-to-end JobAI pipeline.

    resume  ->  CandidateProfile  ----------------------------+
                                                              v
    postings -> parse_job -> screen (fraud, ghost) -> match score -> ranked report
                                                              |
    chosen posting + application form -> fill plan -> filled form for review

Blocked (likely fraud) postings are never sent to autofill. Ghost-risk
postings stay in the list with a caution label so the user can decide.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ai.autofill import (applicant_data, build_fill_plan, extract_form_fields, fill_html,
                         plan_summary)
from ai.candidate_profile import build_candidate_profile
from ai.job_parser import parse_job
from ai.matcher import label, match
from ai.resume_parser import parse_resume, parse_resume_text
from ai.screening import screen

VERDICT_ORDER = {"ok": 0, "caution": 1, "blocked": 2}


@dataclass
class Candidate:
    profile: object
    resume_text: str
    resume_path: str = ""
    data: dict = field(default_factory=dict)


def _is_file(value):
    """True if value is a path to an existing file (False for pasted resume text)."""
    if not isinstance(value, (str, Path)) or "\n" in str(value) or len(str(value)) > 400:
        return False
    try:
        return Path(value).is_file()
    except OSError:
        return False


def load_candidate(resume):
    """Parse a resume (path to .pdf/.txt, or the resume text itself) into a Candidate."""
    path = ""
    if _is_file(resume):
        path = str(resume)
        parsed = parse_resume(path)
    else:
        parsed = parse_resume_text(str(resume))
    profile = build_candidate_profile(parsed)
    text = parsed.get("raw_text", "")
    return Candidate(profile, text, path, applicant_data(profile, text, path))


def evaluate_posting(candidate, posting):
    """Parse, screen and score one posting for a candidate.

    Returns:
        Dict with the parsed job, screening result, match result and a status
        line ("blocked", "caution" or "ok").
    """
    job = parse_job(posting)
    raw = posting if isinstance(posting, dict) else {"title": job.title,
                                                      "description": posting}
    scr = screen(raw)
    m = match(candidate.profile, job, candidate.resume_text)
    return {"title": job.title, "company": job.company, "location": job.location,
            "url": job.url, "verdict": scr.verdict, "match_score": m.score,
            "raw_score": m.raw_score,
            "match_label": label(m.score), "fraud_prob": scr.fraud_prob,
            "ghost_prob": scr.ghost_prob, "red_flags": scr.red_flags,
            "matched_skills": m.matched_skills, "missing_required": m.missing_required,
            "missing_preferred": m.missing_preferred, "reasons": m.reasons,
            "parts": m.parts, "requires_review": m.requires_review,
            "evidence_coverage": m.evidence_coverage, "required_skills": job.required_skills,
            "min_years": job.min_years, "education_level": job.education_level,
            "notes": scr.notes}


def run(resume, postings, top=None):
    """Screen and rank postings for a resume.

    Safe postings come first, sorted by match score; caution postings next;
    blocked postings last.

    Args:
        resume: Path to a resume, or resume text.
        postings: List of posting dicts (or posting texts).
        top: Keep only this many results (None = all).

    Returns:
        (Candidate, list of result dicts).
    """
    cand = load_candidate(resume)
    results = [evaluate_posting(cand, p) for p in postings]
    for i, r in enumerate(results):
        r["index"] = i
    results.sort(key=lambda r: (VERDICT_ORDER[r["verdict"]], -r["match_score"]))
    return cand, results[:top] if top else results


def prepare_application(candidate, form_html, result=None):
    """Build the autofill plan for one application form and fill a copy of it.

    Args:
        candidate: Candidate from ``load_candidate``.
        form_html: The application page/form HTML.
        result: The posting's result from ``run`` (refuses blocked postings).

    Returns:
        Dict with plan (list of field dicts), summary counts and filled_html.
    """
    if result is not None and result.get("verdict") == "blocked":
        raise ValueError("This posting was flagged as likely fraud; autofill is disabled for it.")
    fields = extract_form_fields(form_html)
    plan = build_fill_plan(fields, candidate.data)
    return {"plan": [p.to_dict() for p in plan], "summary": plan_summary(plan),
            "filled_html": fill_html(form_html, plan)}


LABELS = {"title": "title", "job title": "title", "position": "title", "role": "title",
          "company": "company", "employer": "company", "company name": "company",
          "location": "location", "salary": "salary", "pay": "salary", "pay range": "salary",
          "compensation": "salary", "type": "employment_type", "job type": "employment_type",
          "employment type": "employment_type", "url": "url", "link": "url"}
LABEL_RE = re.compile(r"^\s*(" + "|".join(sorted(LABELS, key=len, reverse=True))
                      + r")\s*:\s*(.*\S)?\s*$", re.I)


def parse_posting_text(block):
    """Turn one pasted posting into a posting dict.

    Labeled lines at the top ("Company: Liberty Mutual", "Salary: $80,000",
    "Location: Boston, MA") fill those fields. The first unlabeled line is the
    title (unless a "Title:" line gave one) and the rest is the description.
    """
    posting, lines = {}, block.strip().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = LABEL_RE.match(line)
        if m:
            posting.setdefault(LABELS[m.group(1).lower()], (m.group(2) or "").strip())
        elif line.strip() and "title" not in posting:
            posting["title"] = line.strip()
        elif line.strip():
            break  # first line of the description
        i += 1
    posting["description"] = "\n".join(lines[i:]).strip() or block.strip()
    posting.setdefault("title", "")
    return posting


def parse_postings_text(text):
    """Read the postings box: a JSON list/object, or plain postings split by lines of ---."""
    text = (text or "").strip()
    if not text:
        return []
    if text[0] in "[{":
        data = json.loads(text)
        data = data if isinstance(data, list) else [data]
        if not all(isinstance(d, dict) for d in data):
            raise ValueError("Each posting must be a JSON object.")
        return data
    blocks = re.split(r"^\s*-{3,}\s*$", text, flags=re.M)
    return [parse_posting_text(b) for b in blocks if b.strip()]


def save_report(results, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2, default=str))
