import pytest
from ai.skill_normalizer import normalize_skill, normalize_skills
from ai.candidate_profile import build_candidate_profile
from ai.resume_parser import parse_resume
from pathlib import Path

@pytest.mark.parametrize('raw,expected', [('ML','Machine Learning'),(' NLP ','Natural Language Processing'),('JS','JavaScript'),('MS Excel','Microsoft Excel'),('Postgres','PostgreSQL'),('sklearn','scikit-learn'),('pytorch','PyTorch'),('AWS','Amazon Web Services'),('structured query language','SQL'),('machine   learning','Machine Learning')])
def test_alias(raw, expected):
    assert normalize_skill(raw) == expected

def test_distinct_skills():
    skills = ['Java','JavaScript','C','C++','C#','SQL','MySQL','PostgreSQL','Git','GitHub']
    assert normalize_skills(skills) == skills

def test_unknown_and_no_inference():
    skills = ['Evidence evaluation','AI fundamentals','Excel reporting','Python (beginner)']
    assert normalize_skills(skills) == skills

def test_order_dedup_and_invalid():
    assert normalize_skills(['ML','Python','machine learning',None,12,' ', 'PYTHON','Custom','custom']) == ['Machine Learning','Python','Custom']
    assert normalize_skills(None) == []
    assert normalize_skills('JS') == ['JavaScript']

def test_idempotent():
    skills = normalize_skills(['ML','JS','Custom','C++'])
    assert normalize_skills(skills) == skills

def test_profile_integration():
    raw = {'skills':['ML','Machine Learning','Excel'], 'experience':[{'title':'Analyst'}]}
    profile = build_candidate_profile(raw)
    assert profile.skills == ['Machine Learning','Microsoft Excel']
    assert profile.experience == raw['experience']
    assert raw['skills'] == ['ML','Machine Learning','Excel']

@pytest.mark.parametrize('filename',['sample_resume.pdf','two_column_resume.pdf'])
def test_real_pdf_profile(filename):
    raw = parse_resume(str(Path(__file__).resolve().parents[1] / filename))
    profile = build_candidate_profile(raw)
    assert {'Python','SQL','C','R','Bash'} <= set(profile.skills)
    assert profile.skills == normalize_skills(profile.skills)
    assert len(profile.skills) == len(raw['skills'])
