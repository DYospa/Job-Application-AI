"""Job-link reading, tested on saved pages (no network needed)."""
from pathlib import Path

import pytest

from ai import job_fetch
from ai.job_fetch import (FetchError, check_url, fetch_job, find_jobposting,
                          linkedin_guest_url, posting_from_jobposting)

PAGES = Path(__file__).parent / "fixtures" / "job_pages"


def page(name):
    return (PAGES / name).read_text()


def test_reads_schema_org_jobposting():
    posting = posting_from_jobposting(find_jobposting(page("greenhouse_style.html")), "u")
    assert posting["title"] == "Data Analyst"
    assert posting["company"] == "Peach State Analytics"
    assert posting["location"] == "Atlanta, GA"
    assert posting["salary"] == "$70,000 - $85,000/yr"
    assert posting["employment_type"] == "Full Time"
    assert "- 2+ years of experience with SQL and Python" in posting["description"]
    assert "Preferred" in posting["description"]          # sections kept for the parser
    assert posting["listed_time"] == "2026-08-01" and posting["days_open"] >= 0
    assert posting["valid_through"] == "2027-02-01" and "expiry" not in posting


def test_fetch_job_uses_page_data(monkeypatch):
    monkeypatch.setattr(job_fetch, "check_url", lambda u: u)
    monkeypatch.setattr(job_fetch, "fetch_html", lambda u: page("greenhouse_style.html"))
    job = fetch_job("https://boards.example.com/job/1", use_browser=False)
    assert job["company"] == "Peach State Analytics" and job["source"] == "job data on the page"


def test_linkedin_links_use_public_page(monkeypatch):
    assert linkedin_guest_url("https://www.linkedin.com/jobs/view/data-analyst-at-x-3912345678/") \
        .endswith("/jobPosting/3912345678")
    assert linkedin_guest_url("https://www.linkedin.com/jobs/search/?currentJobId=3912345678")
    monkeypatch.setattr(job_fetch, "check_url", lambda u: u)
    monkeypatch.setattr(job_fetch, "fetch_html", lambda u: page("linkedin_guest.html"))
    job = fetch_job("https://www.linkedin.com/jobs/view/3912345678", use_browser=False)
    assert (job["title"], job["company"], job["location"]) == \
        ("Junior Data Scientist", "Delta Analytics", "Atlanta, GA")
    assert "scikit-learn" in job["description"]


def test_plain_page_falls_back_to_main_text(monkeypatch):
    monkeypatch.setattr(job_fetch, "check_url", lambda u: u)
    monkeypatch.setattr(job_fetch, "fetch_html", lambda u: page("plain_page.html"))
    job = fetch_job("https://careers.example.com/warehouse", use_browser=False)
    assert job["title"] == "Warehouse Associate" and job["company"] == "Southside Freight"
    assert "Forklift" in job["description"].title() and "Privacy" not in job["description"]


def test_refuses_local_and_bad_links():
    for bad in ("ftp://example.com/x", "not a link", "http://127.0.0.1:5000/",
                "http://localhost/admin", "http://192.168.1.1/"):
        with pytest.raises(FetchError):
            check_url(bad)


def test_fetched_posting_runs_through_pipeline(monkeypatch):
    from ai.pipeline import run
    monkeypatch.setattr(job_fetch, "check_url", lambda u: u)
    monkeypatch.setattr(job_fetch, "fetch_html", lambda u: page("greenhouse_style.html"))
    job = fetch_job("https://boards.example.com/job/1", use_browser=False)
    _, results = run(str(Path(__file__).parent / "fixtures" / "resumes" / "data_scientist.txt"),
                     [job])
    r = results[0]
    assert r["company"] == "Peach State Analytics" and r["match_score"] > 55
    assert {"SQL", "Python"} <= set(r["matched_skills"])
