"""Validate the applicant-side matching API payload, without database access."""
from ai.candidate_profile import CandidateProfile
from ai.job_matcher import JobRequirements, match_job


def evaluate_payload(payload):
    if not isinstance(payload, dict) or set(payload) - {'profile','job','verified_years','degree_completed'}:
        raise ValueError('Expected profile, job and optional verified_years, degree_completed')
    p, j = payload.get('profile'), payload.get('job')
    if not isinstance(p, dict) or not isinstance(j, dict):
        raise ValueError('profile and job must be objects')
    if set(p) - set(CandidateProfile.__dataclass_fields__) or set(j) - set(JobRequirements.__dataclass_fields__):
        raise ValueError('Unknown profile or job field')
    for obj, keys in [(p, ('skills','certifications')), (j, ('required_skills','preferred_skills'))]:
        for k in keys:
            v = obj.get(k, [])
            if not isinstance(v,list) or any(not isinstance(x,str) for x in v):
                raise ValueError(f'{k} must be a list of strings')
    for k in ('experience','projects'):
        v = p.get(k, [])
        if not isinstance(v,list) or any(not isinstance(x,dict) for x in v):
            raise ValueError(f'{k} must be a list of objects')
    edu = p.get('education', {})
    if not isinstance(edu,dict) or any(not isinstance(v,str) for v in edu.values()):
        raise ValueError('education must be an object with string values')
    for k in ('name','email','phone'):
        if not isinstance(p.get(k,''),str): raise ValueError(f'{k} must be a string')
    if not isinstance(j.get('description',''),str) or (j.get('degree') is not None and not isinstance(j['degree'],str)):
        raise ValueError('description and degree must be strings')
    return match_job(CandidateProfile(**p), JobRequirements(**j), verified_years=payload.get('verified_years'), degree_completed=payload.get('degree_completed'))
