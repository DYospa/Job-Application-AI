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
