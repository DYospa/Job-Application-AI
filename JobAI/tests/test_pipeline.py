import json
from pathlib import Path

import pytest

from ai.pipeline import load_candidate, prepare_application, run
from ai.screening import FRAUD_MODEL, GHOST_MODEL, ghost_red_flags, screen

FIX = Path(__file__).parent / "fixtures"
JOBS = json.loads((FIX / "sample_jobs.json").read_text())
needs_models = pytest.mark.skipif(not (FRAUD_MODEL.exists() and GHOST_MODEL.exists()),
                                  reason="trained models not in models/ (see README)")


def test_ghost_flags_from_activity():
    flags = ghost_red_flags({"description": "We are building a talent pool for future openings.",
                             "original_listed_time": 1_700_000_000_000,
                             "listed_time": 1_700_000_000_000 + 20 * 86_400_000})
    assert any(f.startswith("Reposted 20") for f in flags)
    assert any("talent pool" in f for f in flags)


@needs_models
def test_known_scams_blocked():
    scams = [j for j in JOBS if "fraud" in j.get("source", "")]
    assert scams and all(screen(j).verdict == "blocked" for j in scams)


@needs_models
def test_run_ranks_safe_first_and_blocks_autofill():
    cand, results = run(str(FIX / "resumes" / "data_scientist.txt"), JOBS)
    verdicts = [r["verdict"] for r in results]
    assert verdicts.index("blocked") > max(i for i, v in enumerate(verdicts) if v != "blocked") - 2
    safe = [r for r in results if r["verdict"] == "ok"]
    assert safe == sorted(safe, key=lambda r: -r["match_score"])
    blocked = next(r for r in results if r["verdict"] == "blocked")
    with pytest.raises(ValueError):
        prepare_application(cand, (FIX / "sample_application_form.html").read_text(), blocked)


def test_load_candidate_from_text():
    cand = load_candidate((FIX / "resumes" / "registered_nurse.txt").read_text())
    assert cand.data["email"] == "maria.g@example.com"
    assert cand.data["degree_level"] == "bachelor"


def test_plain_text_postings_with_labels():
    from ai.pipeline import parse_postings_text
    text = ("Data Solutions Analyst\nCompany: Liberty Mutual\nSalary: $80,000/yr\n"
            "Build SQL queries.\nQualifications: SQL\n---\n"
            "Company: Numero Data\nTitle: Data Analyst\nWe need SQL.\n---\nJust a title\nAnd text")
    jobs = parse_postings_text(text)
    assert jobs[0] == {"title": "Data Solutions Analyst", "company": "Liberty Mutual",
                       "salary": "$80,000/yr",
                       "description": "Build SQL queries.\nQualifications: SQL"}
    assert jobs[1]["title"] == "Data Analyst" and jobs[1]["company"] == "Numero Data"
    assert jobs[2] == {"title": "Just a title", "description": "And text"}
    assert parse_postings_text('[{"title": "A", "description": "B"}]')[0]["title"] == "A"


@needs_models
def test_pasted_posting_not_flagged_ghost_without_evidence():
    job = {"title": "Junior Data Analyst", "company": "Peach State Analytics",
           "description": "Requirements: SQL, Python and Tableau. Bachelor's degree. "
                          "1+ years of experience building dashboards for business teams. " * 3}
    res = screen(job)
    assert res.verdict == "ok" and res.ghost_prob is None
    pool = dict(job, description=job["description"] + " Join our talent pool for future openings.")
    assert screen(pool).verdict == "caution"


def test_sample_jobs_is_strict_json():
    """Browsers reject NaN in JSON, so the demo file must not contain it."""
    json.loads((FIX / "sample_jobs.json").read_text(),
               parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
