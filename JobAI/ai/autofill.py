"""Autofill: map a candidate's profile onto job application form fields.

Steps:
    1. ``applicant_data`` flattens a CandidateProfile (+ resume text) into the
       values forms usually ask for (first name, email, school, ...).
    2. ``classify_field`` decides what a form field is asking for from its
       label, name, id and placeholder.
    3. ``build_fill_plan`` pairs every field with a value and an action:
         fill    - we have a confident value
         upload  - file input for the resume
         review  - we know what it asks but have no value; the user fills it
         sensitive - demographic, legal, salary or ID questions; never auto-filled
         skip    - hidden/submit/buttons
    4. ``fill_html`` writes the planned values into a static HTML form (used by
       the app's review page and tests); ``browser_agent.py`` does the same on
       a live page with Playwright.

Nothing here ever submits an application. The user reviews every field first.
"""

import difflib
import re
from dataclasses import asdict, dataclass

from ai.matcher import candidate_years, education_level
from ai.skills import normalize_skill_list, extract_skills

# fields we never fill automatically, checked before anything else
SENSITIVE = [
    ("ssn", r"social security|\bssn\b|tax id|national id|passport|driver'?s? licen[cs]e number"),
    ("date_of_birth", r"date of birth|\bdob\b|birth ?date|birthday|\bage\b"),
    ("gender", r"\bgender\b|\bsex\b|pronoun"),
    ("race_ethnicity", r"\brace\b|ethnic|hispanic|latino"),
    ("veteran", r"veteran|military status|protected veteran"),
    ("disability", r"disabilit"),
    ("salary", r"salary|compensation|pay (?:rate|expectation)|desired pay|expected pay|wage"),
    ("work_authorization", r"sponsor|visa|authori[sz]ed to work|work authori[sz]ation|"
                           r"legally (?:eligible|able) to work|citizenship|immigration"),
    ("criminal_history", r"convicted|criminal|felony|background check consent"),
    ("password", r"password|passcode|security question"),
    ("signature", r"signature|e-?sign|i certify|i agree|acknowledge|consent"),
    ("bank", r"bank|routing|account number|credit card"),
]
# (key, label regex) in priority order; first hit wins
FIELD_RULES = [
    ("resume_upload", r"resume|\bcv\b|curriculum vitae"),
    ("cover_letter", r"cover letter"),
    ("first_name", r"first[\s_-]*name|given[\s_-]*name|\bfname\b|forename"),
    ("last_name", r"last[\s_-]*name|surname|family[\s_-]*name|\blname\b"),
    ("preferred_name", r"preferred[\s_-]*name|nickname"),
    ("full_name", r"full[\s_-]*name|legal[\s_-]*name|your[\s_-]*name|^name\b|applicant[\s_-]*name"),
    ("email", r"e-?mail"),
    ("phone", r"phone|mobile|cell|telephone|\btel\b"),
    ("linkedin", r"linked\s?in"),
    ("github", r"github"),
    ("website", r"website|portfolio|personal (?:site|url)|\burl\b"),
    ("graduation", r"graduat|grad(?:uation)? (?:year|date)|class of|completion (?:year|date)"),
    ("major", r"\bmajor\b|field of study|discipline|area of study|concentration"),
    ("degree", r"degree|level of education|highest (?:level of )?education|education level"),
    ("school", r"school|university|college|institution"),
    ("current_title", r"(?:current|most recent|present)[\s_-]*(?:job[\s_-]*)?(?:title|position|role)|"
                      r"^job[\s_-]*title|^title\b"),
    ("current_company", r"(?:current|most recent|present)[\s_-]*(?:company|employer)|^employer|"
                        r"company[\s_-]*name"),
    ("years_experience", r"years? of (?:relevant |professional |work )?experience|"
                         r"total experience|experience \(years\)"),
    ("skills", r"\bskills?\b|technolog(?:y|ies)|tools you"),
    ("certifications", r"certification|licen[cs]e"),
    ("address", r"street|address(?: line)?"),
    ("zip", r"zip|postal"),
    ("city", r"\bcity\b|town"),
    ("state", r"\bstate\b|province|region"),
    ("location", r"location|where (?:are you|do you) (?:located|live)|current (?:city|location)"),
    ("country", r"country"),
    ("referral", r"how did you hear|referr|source"),
    ("start_date", r"start date|available to start|availability|notice period"),
    ("relocate", r"relocat"),
]

US_STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV "
             "NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
LOCATION_RE = re.compile(r"\b([A-Z][a-zA-Z.]+(?: [A-Z][a-zA-Z.]+){0,2}),\s*(" + "|".join(US_STATES)
                         + r")\b")
URL_RE = re.compile(r"(?:https?://)?(?:www\.)?([\w-]+\.)?(linkedin\.com/in/[\w-]+|"
                    r"github\.com/[\w-]+)/?", re.I)


@dataclass
class FieldPlan:
    field_id: str
    label: str
    key: str
    action: str           # fill | upload | review | sensitive | skip
    value: str = ""
    confidence: float = 0.0
    note: str = ""

    def to_dict(self):
        return asdict(self)


def applicant_data(profile, resume_text="", resume_path=""):
    """Flatten a CandidateProfile into the values application forms ask for.

    Args:
        profile: CandidateProfile.
        resume_text: Full resume text (used for links, location, dates).
        resume_path: Path to the resume file, for file-upload fields.

    Returns:
        Dict of canonical field key -> string value ("" when unknown).
    """
    name = (profile.name or "").strip()
    # resume headers are often ALL CAPS: "JORDAN LEE" -> "Jordan Lee"
    if name.isupper():
        name = name.title()
    parts = name.split()
    edu = profile.education or {}
    exp = profile.experience[0] if profile.experience else {}
    text = resume_text or ""
    links = {m.group(2).lower().split(".com")[0]: "https://www." + m.group(2)
             for m in URL_RE.finditer(text)}
    head = "\n".join(text.splitlines()[:8])
    loc = LOCATION_RE.search(head) or LOCATION_RE.search(text)
    degree = str(edu.get("degree", "") or "")
    major = ""
    # "B.S. in Data Science", "Bachelor of Science: Data Science", "BBA, Accounting"
    for pat in (r":\s*([A-Z][\w &/-]+?)\s*(?:,|\(|$| from)",
                r"\bin\s+([A-Z][\w &/-]+?)\s*(?:,|\(|$| from)",
                r"\bof\s+(?!Science\b|Arts\b|Business Administration\b)"
                r"([A-Z][\w &/-]+?)\s*(?:,|\(|$| from)"):
        m = re.search(pat, degree)
        if m:
            major = m.group(1).strip()
            break
    skills = normalize_skill_list(profile.skills) or extract_skills(text)
    years = candidate_years(profile, text)
    return {
        "full_name": name, "first_name": parts[0] if parts else "",
        "last_name": parts[-1] if len(parts) > 1 else "", "preferred_name": "",
        "email": profile.email or "", "phone": profile.phone or "",
        "linkedin": links.get("linkedin", ""), "github": links.get("github", ""),
        "website": "",
        "city": loc.group(1) if loc else "", "state": loc.group(2) if loc else "",
        "location": f"{loc.group(1)}, {loc.group(2)}" if loc else "",
        "country": "United States" if loc else "",
        "school": str(edu.get("school", "") or ""), "degree": degree, "major": major,
        "degree_level": education_level(text, edu),
        "graduation": str(edu.get("graduation", "") or ""),
        "current_title": str(exp.get("title", "") or ""),
        "current_company": str(exp.get("company", "") or ""),
        "years_experience": f"{years:g}" if years else "",
        "skills": ", ".join(skills[:25]),
        "certifications": ", ".join(profile.certifications or []),
        "resume_upload": resume_path or "",
    }


def field_text(field):
    """All the words that describe a field, label first."""
    return " ".join(str(field.get(k) or "") for k in
                    ("label", "aria_label", "placeholder", "name", "id")).strip()


def classify_field(field):
    """Work out what a form field is asking for.

    Args:
        field: Dict with label, name, id, placeholder, type, options.

    Returns:
        (key, kind, confidence). kind is "sensitive", "known" or "unknown".
    """
    ftype = (field.get("type") or "").lower()
    if ftype in ("hidden", "submit", "button", "reset", "image"):
        return "", "skip", 1.0
    label = str(field.get("label") or field.get("aria_label") or field.get("placeholder") or "")
    # names/ids like "applicant_first_name" -> "applicant first name"
    ident = re.sub(r"[_\-\[\].]+", " ", f"{field.get('name') or ''} {field.get('id') or ''}")
    ident = re.sub(r"([a-z])([A-Z])", r"\1 \2", ident)
    for source, conf in ((label, 0.9), (ident, 0.7)):
        if not source.strip():
            continue
        for key, pat in SENSITIVE:
            if re.search(pat, source, re.I):
                return key, "sensitive", conf
        for key, pat in FIELD_RULES:
            if re.search(pat, source.strip(), re.I):
                if key == "resume_upload" and ftype != "file":
                    continue  # a text box mentioning "resume" is usually a paste box
                return key, "known", conf
    return "", "unknown", 0.0


def choose_option(options, value):
    """Pick the select/radio option that best matches a value ("" if none is close)."""
    if not options or not value:
        return ""
    texts = [str(o) for o in options]
    low = {t.lower(): t for t in texts}
    v = str(value).lower()
    if v in low:
        return low[v]
    contains = [t for t in texts if v in t.lower() or (len(t) > 2 and t.lower() in v)]
    if contains:
        return contains[0]
    close = difflib.get_close_matches(v, list(low), n=1, cutoff=0.75)
    return low[close[0]] if close else ""


DEGREE_WORDS = {"high_school": ["high school", "ged", "secondary"],
                "associate": ["associate"], "bachelor": ["bachelor", "b.s", "b.a", "undergraduate"],
                "master": ["master", "m.s", "mba", "graduate"], "phd": ["ph.d", "phd", "doctor"]}


def _degree_option(options, level):
    for opt in options or []:
        if any(w in str(opt).lower() for w in DEGREE_WORDS.get(level, [])):
            return str(opt)
    return ""


def build_fill_plan(fields, data):
    """Pair each form field with a value and an action.

    Args:
        fields: List of field dicts (from ``extract_form_fields`` or the browser agent).
        data: Output of ``applicant_data``.

    Returns:
        List of FieldPlan, in form order.
    """
    plan = []
    for f in fields:
        fid = f.get("id") or f.get("name") or ""
        label = f.get("label") or f.get("placeholder") or f.get("name") or fid
        key, kind, conf = classify_field(f)
        if kind == "skip":
            plan.append(FieldPlan(fid, label, "", "skip"))
            continue
        if kind == "sensitive":
            plan.append(FieldPlan(fid, label, key, "sensitive", confidence=conf,
                                  note="Personal or legal question: answer this yourself"))
            continue
        if kind == "unknown":
            plan.append(FieldPlan(fid, label, "", "review",
                                  note="Could not tell what this asks for"))
            continue
        if key == "resume_upload":
            action = "upload" if data.get("resume_upload") else "review"
            plan.append(FieldPlan(fid, label, key, action, data.get("resume_upload", ""), conf,
                                  "" if action == "upload" else "Attach your resume"))
            continue
        value = data.get(key, "")
        options = f.get("options") or []
        if options:
            picked = _degree_option(options, data.get("degree_level")) if key == "degree" else ""
            value = picked or choose_option(options, value)
        if value:
            plan.append(FieldPlan(fid, label, key, "fill", str(value), conf))
        else:
            note = ("Not on your resume: please fill in" if key not in ("cover_letter",)
                    else "Write or attach a cover letter")
            plan.append(FieldPlan(fid, label, key, "review", confidence=conf, note=note))
    return plan


# ------------------------------------------------------------------ static HTML forms

def extract_form_fields(html):
    """Read the fillable fields from an HTML form.

    Finds input/select/textarea elements and their labels (``<label for>``, a
    wrapping ``<label>``, ``aria-label`` or placeholder).

    Args:
        html: Page or form HTML.

    Returns:
        List of field dicts: id, name, type, label, placeholder, aria_label,
        options, required.
    """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    labels = {lab.get("for"): lab.get_text(" ", strip=True) for lab in soup.find_all("label")
              if lab.get("for")}
    fields, seen_radio = [], set()
    for el in soup.find_all(["input", "select", "textarea"]):
        ftype = (el.get("type") or el.name).lower()
        name = el.get("name") or ""
        if ftype in ("radio", "checkbox") and name:
            if name in seen_radio:
                continue
            seen_radio.add(name)
            group = soup.find_all("input", attrs={"name": name})
            options = [labels.get(g.get("id")) or g.get("value") or "" for g in group]
            fieldset = el.find_parent("fieldset")
            legend = fieldset.find("legend").get_text(" ", strip=True) if fieldset and \
                fieldset.find("legend") else ""
            label = legend or name
        else:
            options = ([o.get_text(strip=True) for o in el.find_all("option")
                        if o.get_text(strip=True) and o.get("value", "x") != ""]
                       if el.name == "select" else [])
            label = labels.get(el.get("id")) or ""
            if not label:
                wrap = el.find_parent("label")
                label = wrap.get_text(" ", strip=True) if wrap else ""
        fields.append({"id": el.get("id") or "", "name": name, "type": ftype, "label": label,
                       "placeholder": el.get("placeholder") or "",
                       "aria_label": el.get("aria-label") or "", "options": options,
                       "required": el.has_attr("required")})
    return fields


def fill_html(html, plan):
    """Return the form HTML with planned values written in (nothing is submitted).

    Fields the user still has to handle get a ``data-jobai`` attribute
    (review / sensitive) so the review page can highlight them.
    """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for p in plan:
        if not p.field_id:
            continue
        el = soup.find(id=p.field_id) or soup.find(attrs={"name": p.field_id})
        if el is None:
            continue
        if p.action in ("review", "sensitive", "upload"):
            el["data-jobai"] = p.action
            continue
        if p.action != "fill":
            continue
        el["data-jobai"] = "filled"
        if el.name == "textarea":
            el.string = p.value
        elif el.name == "select":
            for opt in el.find_all("option"):
                if opt.get_text(strip=True) == p.value:
                    opt["selected"] = "selected"
                elif opt.has_attr("selected"):
                    del opt["selected"]
        elif (el.get("type") or "").lower() in ("radio", "checkbox"):
            for g in soup.find_all("input", attrs={"name": el.get("name")}):
                lab = soup.find("label", attrs={"for": g.get("id")})
                text = lab.get_text(strip=True) if lab else g.get("value", "")
                if text == p.value:
                    g["checked"] = "checked"
        else:
            el["value"] = p.value
    return str(soup)


def personalize_form(html, title="", company=""):
    """Put a job's title and company into the sample form's {{job_title}} / {{company}} slots.

    Only the demo form has these slots; a real application page is returned unchanged.
    """
    from html import escape
    return (html.replace("{{job_title}}", escape(title or "Job application"))
                .replace("{{company}}", escape(company or "Company not listed")))


def plan_summary(plan):
    """Counts of each action, for display."""
    out = {}
    for p in plan:
        out[p.action] = out.get(p.action, 0) + 1
    return out
