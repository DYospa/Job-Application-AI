"""
Tests target the string-processing functions directly with a fixed
sample of "already extracted PDF text", rather than round-tripping
through an actual PDF file. That keeps these tests fast and independent
of any particular resume file, and isolates parsing-logic bugs from
PDF-extraction quirks (worth testing separately -- see
test_extract_resume_text_from_real_pdf below for that).
"""

import os
import pytest

from ai.resume_parser import (
    extract_name,
    extract_email,
    extract_phone,
    extract_skills,
    extract_education,
    extract_experience,
    extract_projects,
    extract_certifications,
    extract_resume_text,
    parse_resume,
)

SAMPLE_TEXT = """Doron Yospa
doronyospa@gmail.com | (555) 123-4567

Skills
Python, R, SQL, C, Bash
Tableau, Machine Learning, Deep Learning
Artificial Intelligence, Data Science, Database Management

Education
B.S. Data Science, Georgia State University, 2026

Experience
Claims Specialist, State Farm
Handled customer claims and data entry.
Bartender, Puttshack
Managed bar operations and customer service.

Projects
Deep Learning with Medical Imaging
Job Scheduling Assistant
Traffic Sign Recognition Using Deep Learning

Certifications
Google Professional Data Analytics Certificate
"""


def test_extract_name():
    assert extract_name(SAMPLE_TEXT) == "Doron Yospa"


def test_extract_email():
    assert extract_email(SAMPLE_TEXT) == "doronyospa@gmail.com"


def test_extract_phone():
    assert extract_phone(SAMPLE_TEXT) == "(555) 123-4567"


def test_extract_skills_does_not_leak_into_other_sections():
    skills = extract_skills(SAMPLE_TEXT)
    assert "Python" in skills
    assert "Database Management" in skills
    # Regression test for the original bug: Skills used to swallow
    # everything after it, including Education/Experience/Projects.
    assert "Georgia State University" not in skills
    assert "Claims Specialist" not in skills
    assert "Deep Learning with Medical Imaging" not in skills


def test_extract_education():
    education = extract_education(SAMPLE_TEXT)
    assert education["school"] == "Georgia State University"
    assert education["degree"] == "B.S. Data Science"
    assert education["graduation"] == "2026"


def test_extract_experience_finds_both_jobs():
    experience = extract_experience(SAMPLE_TEXT)
    assert len(experience) == 2
    assert experience[0]["title"] == "Claims Specialist"
    assert experience[0]["company"] == "State Farm"
    assert experience[1]["title"] == "Bartender"
    assert experience[1]["company"] == "Puttshack"


def test_extract_projects():
    projects = extract_projects(SAMPLE_TEXT)
    titles = [p["title"] for p in projects]
    assert "Deep Learning with Medical Imaging" in titles
    assert len(projects) == 3


def test_extract_certifications():
    certs = extract_certifications(SAMPLE_TEXT)
    assert certs == ["Google Professional Data Analytics Certificate"]
    # Regression test: Certifications used to run off the end of the
    # doc since it's the last section -- fine here, but should still
    # not include content from an earlier section.
    assert "Python" not in certs


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "sample_resume.pdf")),
    reason="No sample PDF present; run tests/generate_sample_pdf.py first if you want this test.",
)
def test_extract_resume_text_from_real_pdf():
    """Optional end-to-end check against an actual PDF file, if present."""
    path = os.path.join(os.path.dirname(__file__), "..", "sample_resume.pdf")
    text = extract_resume_text(path)
    assert "Doron Yospa" in text

    profile = parse_resume(path)
    assert profile["name"] == "Doron Yospa"
    assert "Python" in profile["skills"]


@pytest.mark.parametrize("pdf", ["sample_resume.pdf", "two_column_resume.pdf"])
def test_real_pdfs_parse_without_error(pdf):
    """Regression: extract_page_text called has_two_columns before it existed."""
    path = os.path.join(os.path.dirname(__file__), "..", pdf)
    if not os.path.exists(path):
        pytest.skip(f"{pdf} not present")
    result = parse_resume(path)
    assert result["email"] and result["raw_text"]


def test_two_column_pdf(tmp_path):
    import fitz
    path = tmp_path / 'columns.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        for i in range(5):
            page.insert_text((40, 60+i*20), f'Left item {i}')
            page.insert_text((350, 60+i*20), f'Right item {i}')
        doc.save(path)
    text = extract_resume_text(path)
    assert text.index('Left item 4') < text.index('Right item 0')


def test_crossing_words_preserved(tmp_path):
    import fitz
    path = tmp_path / 'crossing.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((280, 60), 'CrossingWord')
        doc.save(path)
    assert 'CrossingWord' in extract_resume_text(path)


def test_skill_sections_and_boundaries():
    assert extract_skills('Skills\nPython\nTechnical Skills\nSQL\nAwards\nPrize') == ['Python', 'SQL']


def test_bullet_is_not_job_header():
    jobs = extract_experience('Experience\nEngineer, Acme\n• Built tools, improved quality')
    assert len(jobs) == 1
    assert jobs[0]['description'] == ['• Built tools, improved quality']


def test_complex_resume_regression():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'two_column_resume.pdf'
    profile = parse_resume(path)
    assert {'Python', 'SQL', 'Tableau', 'GitHub'} <= set(profile['skills'])
    assert [j['company'] for j in profile['experience']] == ['State Farm', 'Puttshack', 'Sons of Pitches FC']
    assert len(profile['projects']) == 3
    assert len(profile['certifications']) == 3
    assert profile['education']['school'] == 'Georgia State University'
    assert profile['education']['graduation'] == '2026'


def test_dates_on_job_line():
    jobs = extract_experience("Experience\nData Analyst, Peachtree Analytics  Jun 2024 - Present\n"
                              "- Built dashboards\nIntern, Delta  May 2023 - Aug 2023")
    assert [(j["title"], j["company"], j["dates"]) for j in jobs] == [
        ("Data Analyst", "Peachtree Analytics", "Jun 2024 - Present"),
        ("Intern", "Delta", "May 2023 - Aug 2023")]


def test_parse_resume_text_and_txt(tmp_path):
    from ai.resume_parser import parse_resume_text
    text = "Jordan Lee\njordan@example.com\nSkills\nPython, SQL\n"
    assert parse_resume_text(text)["email"] == "jordan@example.com"
    path = tmp_path / "r.txt"
    path.write_text(text)
    assert parse_resume(str(path))["skills"] == ["Python", "SQL"]
