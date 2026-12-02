"""Explainable applicant-side matching; no hiring probability or inferred credentials."""
from dataclasses import dataclass, field
import re
import math
from ai.candidate_profile import CandidateProfile
from ai.skill_normalizer import normalize_skills

@dataclass
class JobRequirements:
    required_skills: list = field(default_factory=list)
    preferred_skills: list = field(default_factory=list)
    minimum_years: float | None = None
    degree: str | None = None
    description: str = ''

WEIGHTS = {'required_skills': 50, 'preferred_skills': 15, 'experience': 15, 'education': 10, 'text_relevance': 10}

def _tokens(text):
    return set(re.findall(r'[a-z0-9]+(?:[+#]+)?', text.casefold())) - {'a','an','the','and','or','of','to','in','for','with','is','on','as','by','at','be'}

def _degree(value):
    text = value.casefold().strip()
    if re.search(r'\b(?:in progress|expected|candidate|pursuing|anticipated)\b', text):
        return None
    for rank, pattern in [(4,r'\b(?:ph\.?d\.?|doctorate|doctoral)\b'),(3,r'\b(?:master|masters|m\.?s\.?|m\.?a\.?|mba)\b'),(2,r'\b(?:bachelor|bachelors|b\.?s\.?|b\.?a\.?)\b'),(1,r'\bassociate\b')]:
        if re.search(pattern,text): return rank
    return None

def match_job(profile: CandidateProfile, job: JobRequirements, *, verified_years=None, degree_completed=None):
    """Structured requirements must be supplied by caller; unknown evidence earns no points.
    Experience and completion are explicit user-confirmed inputs, never inferred from job counts.
    """
    if not isinstance(profile, CandidateProfile) or not isinstance(job, JobRequirements):
        raise TypeError('Expected CandidateProfile and JobRequirements')
    for value in (job.minimum_years, verified_years):
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0):
            raise ValueError('Years must be finite nonnegative numbers')
    if degree_completed is not None and not isinstance(degree_completed,bool):
        raise ValueError('degree_completed must be boolean or None')
    skills = {s.casefold() for s in normalize_skills(profile.skills)}
    required = normalize_skills(job.required_skills)
    required_keys = {s.casefold() for s in required}
    preferred = [s for s in normalize_skills(job.preferred_skills) if s.casefold() not in required_keys]
    parts = {}
    def add(key, score, status, **details):
        parts[key] = dict(score=score, status=status, weight=WEIGHTS[key], **details)
    for key, wanted in [('required_skills',required),('preferred_skills',preferred)]:
        if wanted:
            matched = [s for s in wanted if s.casefold() in skills]
            missing = [s for s in wanted if s.casefold() not in skills]
            add(key,len(matched)/len(wanted),'matched' if not missing else 'not_fully_evidenced',matched=matched,missing=missing)
    if job.minimum_years is not None:
        score = 1 if job.minimum_years == 0 else (None if verified_years is None else min(1,verified_years/job.minimum_years))
        add('experience',score,'unknown' if score is None else 'matched' if score == 1 else 'below_requirement',minimum_years=job.minimum_years,verified_years=verified_years)
    if job.degree:
        target = _degree(job.degree)
        # Degree field is a level only, not a subject equivalence check.
        if job.degree.casefold().strip() not in {'associate','bachelor','master','doctorate'}:
            raise ValueError('degree must be associate, bachelor, master or doctorate')
        actual = _degree(profile.education.get('degree',''))
        score = None if actual is None or degree_completed is not True else float(actual >= target)
        add('education',score,'unknown' if score is None else 'matched' if score else 'below_requirement',required_level=job.degree)
    wanted = _tokens(job.description)
    if wanted:
        evidence = list(normalize_skills(profile.skills))
        for item in profile.experience + profile.projects:
            if isinstance(item,dict):
                evidence.append(str(item.get('title','')))
                desc = item.get('description',[])
                evidence.extend(desc if isinstance(desc,list) else [str(desc)])
        available = _tokens(' '.join(str(x) for x in evidence))
        overlap = wanted & available
        add('text_relevance',len(overlap)/len(wanted),'lexical_overlap',matched_terms=sorted(overlap))
    total = sum(p['weight'] for p in parts.values())
    score = round(100*sum(p['weight']*(p['score'] or 0) for p in parts.values())/total,2) if total else None
    gaps = parts.get('required_skills',{}).get('missing',[])
    review = bool(gaps or any(parts.get(k,{}).get('status') in ('unknown','below_requirement') for k in ('education','experience')))
    return {'score':score,'components':parts,'required_skill_gaps':gaps,'requires_review':review,'evidence_coverage':round(100*sum(p['weight'] for p in parts.values() if p['score'] is not None)/total,2) if total else None,'score_type':'documented_compatibility_not_hiring_probability'}
