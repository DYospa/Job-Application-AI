from pathlib import Path

from ai.autofill import build_fill_plan, classify_field, extract_form_fields, fill_html
from ai.pipeline import load_candidate

FIX = Path(__file__).parent / "fixtures"
FORM = (FIX / "sample_application_form.html").read_text()


def _plan():
    cand = load_candidate(str(FIX / "resumes" / "data_scientist.txt"))
    cand.data["resume_upload"] = "resume.pdf"
    return {p.field_id: p for p in build_fill_plan(extract_form_fields(FORM), cand.data)}


def test_basic_fields_filled():
    plan = _plan()
    assert plan["first_name"].value == "Jordan" and plan["first_name"].action == "fill"
    assert plan["last_name"].value == "Lee"
    assert plan["email"].value == "jordan.lee@example.com"
    assert plan["school"].value == "Georgia State University"
    assert plan["degree"].value == "Bachelor's Degree"      # picked from the dropdown
    assert plan["discipline"].value == "Data Science"
    assert plan["title"].value == "Data Analyst"
    assert plan["resume"].action == "upload"


def test_sensitive_questions_never_filled():
    plan = _plan()
    for fid in ("salary", "gender", "vet"):
        assert plan[fid].action == "sensitive" and plan[fid].value == ""
    sponsor = [p for p in plan.values() if "sponsorship" in p.label]
    assert sponsor and sponsor[0].action == "sensitive"


def test_unknowns_left_for_user():
    plan = _plan()
    assert plan["q1"].action == "review"
    assert plan["hear"].action == "review"


def test_classify_by_name_when_no_label():
    assert classify_field({"name": "applicant_first_name", "type": "text"})[0] == "first_name"
    assert classify_field({"label": "SSN", "type": "text"})[1] == "sensitive"
    assert classify_field({"type": "hidden", "name": "x"})[1] == "skip"


def test_fill_html_writes_values_and_never_submits():
    out = fill_html(FORM, list(_plan().values()))
    assert 'value="Jordan"' in out
    assert 'data-jobai="sensitive"' in out
    assert "<form" in out and "submit" in out  # form kept as-is; nothing posted


def test_major_from_degree_formats():
    from ai.autofill import applicant_data
    from ai.candidate_profile import CandidateProfile
    major = lambda d: applicant_data(CandidateProfile(education={"degree": d}))["major"]
    assert major("Bachelor of Science: Data Science") == "Data Science"
    assert major("B.S. in Data Science") == "Data Science"
    assert major("Bachelor of Science") == ""


def test_sample_form_uses_picked_job():
    from ai.autofill import personalize_form
    out = personalize_form(FORM, "Data Analyst", "Numero Data")
    assert "<h1>Data Analyst, Numero Data</h1>" in out and "{{" not in out
    assert "<script>" not in personalize_form(FORM, "<script>", "x")  # escaped
    real = "<html><h1>Engineer, Real Co</h1></html>"
    assert personalize_form(real, "A", "B") == real
