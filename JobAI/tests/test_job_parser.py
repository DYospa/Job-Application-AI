from ai.job_parser import extract_education_level, extract_min_years, parse_job

POSTING = """Data Analyst
Requirements:
- Bachelor's degree in Statistics or related field
- 2+ years of experience with SQL and Python
- Experience building dashboards in Tableau
Preferred:
- Master's degree
- Experience with AWS and Spark
"""


def test_required_vs_preferred_skills():
    job = parse_job(POSTING)
    assert job.title == "Data Analyst"
    assert {"SQL", "Python", "Tableau"} <= set(job.required_skills)
    assert {"AWS", "Spark"} <= set(job.preferred_skills)
    assert not set(job.required_skills) & set(job.preferred_skills)


def test_years_and_education():
    job = parse_job(POSTING)
    assert job.min_years == 2
    assert job.education_level == "bachelor"
    assert extract_min_years("3-5 years of professional experience; 10 years in total") == 3
    assert extract_min_years("No experience needed") == 0
    assert extract_education_level("B.S. required") == "bachelor"
    assert extract_education_level("Ph.D. in physics") == "phd"


def test_dict_input_keeps_extras():
    job = parse_job({"title": "Nurse", "description": "Registered Nurse, BLS required",
                     "views": 40})
    assert "Nursing" in job.required_skills and job.extra["views"] == 40
