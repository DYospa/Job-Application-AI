from datetime import date
from pathlib import Path

from ai.candidate_profile import build_candidate_profile
from ai.job_parser import parse_job
from ai.matcher import estimate_years, match, rank_jobs
from ai.resume_parser import parse_resume

FIX = Path(__file__).parent / "fixtures" / "resumes"


def _cand(name):
    parsed = parse_resume(str(FIX / f"{name}.txt"))
    return build_candidate_profile(parsed), parsed["raw_text"]


def test_estimate_years_merges_overlaps():
    text = "A, B  Jan 2020 - Dec 2021\nC, D  Jun 2021 - Aug 2021\nE, F  2023 - 2024"
    # 2020-01..2021-12 = 23 months (overlap ignored) + 2023-01..2024-12 = 23 months
    assert estimate_years(text, today=date(2026, 1, 1)) == 3.8


def test_right_job_scores_higher():
    profile, text = _cand("data_scientist")
    analyst = parse_job("Data Analyst\nRequirements: SQL, Python, Tableau, statistics. "
                        "Bachelor's degree. 1+ years of experience.")
    nurse = parse_job("Registered Nurse\nRequirements: RN license, BLS, patient care, Epic EHR. "
                      "BSN required. 2 years of experience.")
    good, bad = match(profile, analyst, text), match(profile, nurse, text)
    assert good.score > bad.score + 30
    assert "Nursing" in bad.missing_required
    assert not good.missing_required


def test_missing_parts_do_not_penalize():
    profile, text = _cand("truck_driver")
    job = parse_job("Truck Driver\nClass A CDL required. Forklift a plus.")
    res = match(profile, job, text)
    assert res.parts["experience"] is None and res.parts["education"] is None
    assert res.score > 40


def test_rank_jobs_orders_by_score():
    profile, text = _cand("accountant")
    jobs = [parse_job("Software Engineer\nJava, React, Kubernetes"),
            parse_job("Staff Accountant\nGAAP, reconciliations, Excel, QuickBooks")]
    ranked = rank_jobs(profile, jobs, text)
    assert ranked[0][0].title == "Staff Accountant"
