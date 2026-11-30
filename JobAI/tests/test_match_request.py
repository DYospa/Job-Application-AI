import pytest
from ai.match_request import evaluate_payload


def test_matching_payload():
    result = evaluate_payload({'profile': {'skills':['ML','SQL']}, 'job': {'required_skills':['Machine Learning','SQL']}})
    assert result['score'] == 100
    assert not result['requires_review']

@pytest.mark.parametrize('payload',[None, [], {}, {'profile':{},'job':{'required_skills':'SQL'}}, {'profile':{'education':[]},'job':{}}, {'profile':{},'job':{'minimum_years':-1}}, {'profile':{},'job':{},'degree_completed':'yes'}, {'profile':{},'job':{'degree':3}}, {'profile':{},'job':{'description':None}}, {'profile':{},'job':{},'verified_years':float('nan')}])
def test_invalid_payload(payload):
    with pytest.raises(ValueError): evaluate_payload(payload)


def test_missing_qualification():
    result = evaluate_payload({'profile':{'skills':['Python']},'job':{'required_skills':['SQL'],'minimum_years':2}})
    assert result['requires_review'] and result['required_skill_gaps']==['SQL']
