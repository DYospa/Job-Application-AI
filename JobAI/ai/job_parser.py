"""Job posting parser: raw posting -> structured JobPosting.

Pulls out the parts the matcher needs: required vs preferred skills, minimum
years of experience, minimum education level, plus basic metadata. Works on a
dict (title, company, description, ...) or on plain pasted text.
"""

import re
from dataclasses import asdict, dataclass, field

from ai.posting_features import clean_text
from ai.skills import extract_skills

EDU_LEVELS = {"none": 0, "high_school": 1, "associate": 2, "bachelor": 3, "master": 4, "phd": 5}
# (?<!\w) / (?!\w) instead of \b so abbreviations ending in "." ("B.S.") still match
EDU_PATTERNS = [
    ("phd", r"(?<!\w)(?:ph\.?\s?d\.?|doctorate|doctoral)(?!\w)"),
    ("master", r"(?<!\w)(?:master'?s?|m\.s\.?|msc|m\.a\.|mba|graduate degree)(?!\w)"),
    ("bachelor", r"(?<!\w)(?:bachelor'?s?|b\.s\.?|b\.a\.?|bs/ba|ba/bs|bsc|bsn|bba|"
                 r"4[- ]year degree|undergraduate degree|college degree)(?!\w)"),
    ("associate", r"(?<!\w)(?:associate'?s? degree|associate of|2[- ]year degree)(?!\w)"),
    ("high_school", r"(?<!\w)(?:high school|ged|hs diploma)(?!\w)"),
]
PREFERRED_HEAD = re.compile(
    r"(preferred|nice[- ]to[- ]have|bonus|plus(?:es)?|desired|a plus|preferred qualifications)",
    re.I)
REQUIRED_HEAD = re.compile(
    r"(requirements|required|qualifications|must have|what you(?:'ll)? need|"
    r"what we(?:'re)? looking for|minimum qualifications|basic qualifications|you have)", re.I)
YEARS_RE = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-|to|–)?\s*(?:\d{1,2})?\s*\+?\s*years?(?:'|’)?\s*"
    r"(?:of\s+)?(?:\w+\s+){0,4}?(?:experience|exp\b)", re.I)


@dataclass
class JobPosting:
    title: str = ""
    company: str = ""
    location: str = ""
    employment_type: str = ""
    salary: str = ""
    description: str = ""
    url: str = ""
    required_skills: list = field(default_factory=list)
    preferred_skills: list = field(default_factory=list)
    min_years: float = 0.0
    education_level: str = "none"
    extra: dict = field(default_factory=dict)  # anything else (views, repost info, ...)

    def to_dict(self):
        return asdict(self)

    @property
    def all_skills(self):
        return sorted(set(self.required_skills) | set(self.preferred_skills))


def _split_preferred(text):
    """Split posting text into (main, preferred) parts.

    Lines after a "preferred / nice to have / bonus" heading count as
    preferred until a new required-style heading appears. Single lines that
    say "... is a plus" or "preferred" are also treated as preferred.
    """
    main, preferred = [], []
    in_pref = False
    for line in re.split(r"\n|(?<=[.;])\s+(?=[A-Z])", text):
        stripped = line.strip()
        if not stripped:
            continue
        short_heading = len(stripped) < 60
        if short_heading and PREFERRED_HEAD.search(stripped) and not REQUIRED_HEAD.search(
                stripped.replace("preferred qualifications", "")):
            in_pref = True
        elif short_heading and REQUIRED_HEAD.search(stripped) and not PREFERRED_HEAD.search(
                stripped):
            in_pref = False
        if in_pref or re.search(r"\b(?:is|are|a) (?:a )?plus\b|\bpreferred\b|\bnice to have\b",
                                stripped, re.I):
            preferred.append(stripped)
        else:
            main.append(stripped)
    return "\n".join(main), "\n".join(preferred)


def extract_min_years(text):
    """Smallest 'N years experience' requirement mentioned (0 if none, capped at 20)."""
    years = [int(m.group(1)) for m in YEARS_RE.finditer(text) if 0 < int(m.group(1)) <= 20]
    return float(min(years)) if years else 0.0


def extract_education_level(text):
    """Lowest degree level the posting asks for ('none' if not mentioned).

    Postings usually say "Bachelor's required, Master's preferred", so the
    lowest level mentioned is the real minimum.
    """
    found = [lvl for lvl, pat in EDU_PATTERNS if re.search(pat, text, re.I)]
    if not found:
        return "none"
    return min(found, key=lambda lvl: EDU_LEVELS[lvl])


def parse_job(posting):
    """Parse a posting into a JobPosting.

    Args:
        posting: Dict with any of title, company, location, employment_type,
            salary, description, url (other keys go into ``extra``), or a plain
            string with the full posting text.

    Returns:
        JobPosting.
    """
    if isinstance(posting, str):
        lines = [l.strip() for l in posting.strip().splitlines() if l.strip()]
        posting = {"title": lines[0] if lines else "", "description": posting}
    known = {"title", "company", "location", "employment_type", "salary", "description", "url"}
    raw_desc = posting.get("description") or ""
    # keep line breaks for section detection; clean_text would flatten them
    desc_lines = "\n".join(clean_text(l) for l in str(raw_desc).splitlines())
    main, preferred = _split_preferred(desc_lines)
    title = clean_text(posting.get("title"))
    pref = set(extract_skills(preferred))
    req = set(extract_skills(title + "\n" + main))
    full = title + "\n" + desc_lines
    return JobPosting(
        title=title,
        company=str(posting.get("company") or "").strip(),
        location=str(posting.get("location") or "").strip(),
        employment_type=str(posting.get("employment_type") or "").strip(),
        salary=str(posting.get("salary") or "").strip(),
        description=clean_text(raw_desc),
        url=str(posting.get("url") or "").strip(),
        required_skills=sorted(req),
        preferred_skills=sorted(pref - req),
        min_years=extract_min_years(full),
        education_level=extract_education_level(full),
        extra={k: v for k, v in posting.items() if k not in known},
    )


def to_requirements(job):
    """Turn a parsed JobPosting into Yannik's JobRequirements (ai/job_matcher.py).

    Lets the strict matcher (/match-job) score a raw posting: skills, years and
    degree level come from this parser instead of being typed in by hand.
    """
    from ai.job_matcher import JobRequirements
    degree = {"associate": "associate", "bachelor": "bachelor", "master": "master",
              "phd": "doctorate"}.get(job.education_level)
    return JobRequirements(required_skills=list(job.required_skills),
                           preferred_skills=list(job.preferred_skills),
                           minimum_years=job.min_years or None, degree=degree,
                           description=job.title + " " + job.description)
