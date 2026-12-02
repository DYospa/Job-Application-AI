import pytest
from ai.candidate_profile import CandidateProfile
from ai.job_matcher import JobRequirements, match_job

def test_aliases():
    assert match_job(CandidateProfile(skills=['ML','JS']),JobRequirements(required_skills=['Machine Learning','JavaScript']))['score']==100

def test_distinct_skills():
    r=match_job(CandidateProfile(skills=['JavaScript','MySQL','C++']),JobRequirements(required_skills=['Java','SQL','C']))
    assert r['score']==0 and r['requires_review']

def test_duplicate_weights():
    r=match_job(CandidateProfile(skills=['Python']),JobRequirements(required_skills=['Python','python','SQL'],preferred_skills=['Python']))
    assert r['score']==50 and 'preferred_skills' not in r['components']

def test_unknown_experience():
    r=match_job(CandidateProfile(experience=[{'title':'Engineer'}]*5),JobRequirements(minimum_years=3))
    assert r['components']['experience']['score'] is None and r['requires_review']

def test_verified_experience():
    assert match_job(CandidateProfile(),JobRequirements(minimum_years=4),verified_years=2)['score']==50

def test_degree_unknown():
    assert match_job(CandidateProfile(education={'degree':'B.S. Data Science'}),JobRequirements(degree='bachelor'))['components']['education']['score'] is None

def test_degree_confirmed():
    assert match_job(CandidateProfile(education={'degree':'Master of Science'}),JobRequirements(degree='bachelor'),degree_completed=True)['score']==100

def test_degree_in_progress():
    assert match_job(CandidateProfile(education={'degree':'Bachelor expected'}),JobRequirements(degree='bachelor'),degree_completed=True)['score']==0

def test_empty():
    assert match_job(CandidateProfile(),JobRequirements())['score'] is None

def test_privacy():
    j=JobRequirements(description='Python')
    assert match_job(CandidateProfile(name='Python',email='Python'),j)['score']==0

def test_text_overlap():
    assert match_job(CandidateProfile(skills=['Python']),JobRequirements(description='Python SQL'))['score']==50

@pytest.mark.parametrize('value',[-1,float('nan'),float('inf'),True])
def test_invalid_years(value):
    with pytest.raises(ValueError): match_job(CandidateProfile(),JobRequirements(minimum_years=value))

def test_required_gap_even_high_score():
    r=match_job(CandidateProfile(skills=['Python','Excel']),JobRequirements(required_skills=['Python','SQL'],preferred_skills=['Excel']))
    assert r['required_skill_gaps']==['SQL'] and r['requires_review']

def test_degree_field_not_silently_ignored():
    with pytest.raises(ValueError): match_job(CandidateProfile(),JobRequirements(degree='Bachelor in nursing'))
