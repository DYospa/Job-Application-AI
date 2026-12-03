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


def test_years_from_mm_yyyy_and_job_dates_only():
    assert estimate_years("05/2024 - 08/2026") == 2.2
    from ai.candidate_profile import CandidateProfile
    from ai.matcher import candidate_years
    prof = CandidateProfile(experience=[{"title": "Analyst", "company": "X",
                                         "dates": "05/2024 - 08/2026"}])
    # school dates elsewhere in the text are ignored when job dates exist
    assert candidate_years(prof, "Education 08/2018 - 05/2022\n05/2024 - 08/2026") == 2.2


def test_requires_review_and_coverage():
    profile, text = _cand("data_scientist")
    ok = match(profile, parse_job("Data Analyst\nSQL, Python, Tableau. 1+ years of experience."),
               text)
    gap = match(profile, parse_job("Data Engineer\nKafka, Airflow, Snowflake, SQL."), text)
    assert not ok.requires_review and gap.requires_review
    assert 0 < gap.evidence_coverage <= 100


def test_bridge_to_strict_matcher():
    from ai.job_matcher import match_job
    from ai.job_parser import to_requirements
    profile, _ = _cand("data_scientist")
    req = to_requirements(parse_job("Analytics Role\nRequirements: SQL, Python. "
                                    "Bachelor's degree. 2+ years of experience."))
    assert req.degree == "bachelor" and req.minimum_years == 2
    out = match_job(profile, req, verified_years=2.7, degree_completed=True)
    assert out["score"] > 50 and not out["required_skill_gaps"]


def test_strict_matcher_only_trusts_listed_skills():
    """The strict matcher never infers skills: 'Data Analyst' in a job title requires
    'Data Analysis', and only the resume's Skills list counts as evidence."""
    from ai.job_matcher import match_job
    from ai.job_parser import to_requirements
    profile, _ = _cand("data_scientist")
    out = match_job(profile, to_requirements(parse_job("Data Analyst\nSQL, Python")))
    assert "Data Analysis" in out["required_skill_gaps"] and out["requires_review"]


def test_display_score_is_bounded_and_keeps_order():
    from ai.matcher import display_score, label
    raws = [0, 1, 5, 10, 26, 45, 55, 67, 100]
    shown = [display_score(r) for r in raws]
    assert shown == sorted(shown) and shown[0] == 0 and shown[-1] <= 100
    assert 84 <= display_score(45) <= 90 and label(display_score(55)) == "strong match"
