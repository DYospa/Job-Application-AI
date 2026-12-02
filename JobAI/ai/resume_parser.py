"""
Resume parser: PDF -> structured dict of resume fields.

Fixes vs. the original version:
- Section extraction now stops at the NEXT heading it finds, instead of
  reading all the way to the end of the document. The old code did
  `text.split("Skills")[1]` and then only skipped lines that literally
  started with "Experience" or "Education" -- since most content lines
  don't start with those exact words, every section ended up containing
  everything after it (Skills swallowed Projects, Certifications, etc.).
- Switched PyPDF2 (deprecated, unmaintained) -> pypdf (its successor,
  same project, active maintenance, near-identical API).
- Skills/experience/education parsing handles bullets, commas, and
  simple "Degree, School, Year" style lines.
"""

import re
import pymupdf as fitz

# Headings we recognize. Order doesn't matter here; we detect whichever
# ones actually appear in the document and use them as section boundaries.
KNOWN_HEADINGS = [
    "Professional Summary",
    "Knowledge, Skills & Abilities",
    "Work History",
    "Websites, Portfolios, Profiles",
    "Leadership & Campus Involvement",
    "Honors & Scholarships",
    "Summary",
    "Objective",
    "Skills",
    "Technical Skills",
    "Education",
    "Experience",
    "Work Experience",
    "Professional Experience",
    "Projects",
    "Certifications",
    "Certification",
    "Core Competencies",
    "Relevant Experience",
    "Academic Projects",
    "Awards",
    "Languages",
    "Volunteer Experience",
    "Interests",
]


def extract_resume_text(pdf_path):
    """
    Extract text from a resume while preserving
    the reading order of one- and two-column layouts.
    """

    with fitz.open(pdf_path) as document:
        pages = list(document)
        blocks = [p.get_text("blocks") for p in pages]
        # Find a shared gutter, including asymmetric sidebar layouts.
        candidates = []
        if pages:
            for x in range(int(pages[0].rect.width * .25), int(pages[0].rect.width * .75), 2):
                if all(sum(b[2] <= x-5 for b in bs) >= 4 and
                       sum(b[0] >= x+5 for b in bs) >= 4 and
                       all(b[2] <= x-5 or b[0] >= x+5 for b in bs) for bs in blocks):
                    candidates.append(x)
        if candidates:
            x = candidates[len(candidates)//2]
            return "\n".join(_block_text([b for b in bs if (b[2] <= x) == left])
                             for left in (True, False) for bs in blocks)
        return "\n".join(extract_page_text(page) for page in pages)


def _block_text(blocks):
    lines = []
    for b in sorted(blocks, key=lambda b: (round(b[1], 1), b[0])):
        text = b[4].strip()
        if text == "•":
            lines.append(text)
            continue
        text = text.removesuffix("\n•")
        # Preserve date/header lines, join wrapped prose and headings.
        parts = text.splitlines()
        if len(parts) > 1 and re.search(r"(?:\d{2}/\d{4}|Expected in)", parts[-1]):
            text = " ".join(parts[:-1]) + "\n" + parts[-1]
        else:
            text = " ".join(parts)
            text = re.sub(r"(?<=\w)- (?=\w)", "-", text)
        if lines and lines[-1] == "•":
            lines[-1] += " " + text
        else:
            lines.append(text)
    return "\n".join(lines)


def extract_page_text(page):
    words = page.get_text("words")
    mid = page.rect.width / 2
    left = [w for w in words if w[2] <= mid - 8]
    right = [w for w in words if w[0] >= mid + 8]
    if len(left) + len(right) == len(words) and min(len(left), len(right)) >= 8:
        if len({round(w[1]/8) for w in left} & {round(w[1]/8) for w in right}) >= 3:
            return words_to_text(left) + "\n" + words_to_text(right)
    return page.get_text("text", sort=True)

def words_to_text(words):
    """
    Convert coordinate-based words back into
    properly ordered text.
    """

    # Sort by vertical position first,
    # then horizontal position
    words = sorted(
        words,
        key=lambda word: (word[1], word[0])
    )

    lines = []
    current_line = []
    current_y = None

    for word in words:

        x0 = word[0]
        y0 = word[1]
        text = word[4]

        # Start first line
        if current_y is None:
            current_y = y0
            current_line.append((x0, text))
            continue

        # Same line
        if abs(y0 - current_y) < 5:
            current_line.append((x0, text))

        # New line
        else:
            current_line.sort(key=lambda item: item[0])

            line_text = " ".join(
                item[1] for item in current_line
            )

            lines.append(line_text)

            current_line = [(x0, text)]
            current_y = y0

    # Add final line
    if current_line:
        current_line.sort(key=lambda item: item[0])

        line_text = " ".join(
            item[1] for item in current_line
        )

        lines.append(line_text)

    return "\n".join(lines)

def _find_heading_matches(text, headings=KNOWN_HEADINGS):
    """
    Find every place a known heading appears on its own line.
    Returns a list of (start_index, end_index, heading_name), sorted by
    position in the document.
    """
    matches = []
    for heading in headings:
        # Heading must occupy its own line (optionally with trailing ':').
        # This avoids matching the word "Skills" if it shows up inside a
        # sentence elsewhere in the resume.
        pattern = re.compile(
            r"^[ \t]*" + re.escape(heading) + r"[ \t]*:?[ \t]*$",
            re.IGNORECASE | re.MULTILINE,
        )
        for m in pattern.finditer(text):
            matches.append((m.start(), m.end(), heading))

    matches.sort(key=lambda x: x[0])
    return matches


def _extract_section(text, target_heading, all_matches=None):
    """
    Return the text between `target_heading` and whichever recognized
    heading comes next (or end of document if it's the last section).
    """
    if all_matches is None:
        all_matches = _find_heading_matches(text)

    for i, (start, end, name) in enumerate(all_matches):
        if name.lower() != target_heading.lower():
            continue
        section_start = end
        section_end = all_matches[i + 1][0] if i + 1 < len(all_matches) else len(text)
        return text[section_start:section_end].strip()

    return ""


def _split_list_items(section_text):
    """
    Split a section's text into individual items, handling both
    line-separated and comma/bullet-separated formats.
    """
    if not section_text:
        return []

    # Normalize common bullet characters to newlines first.
    normalized = re.sub(r"[•▪●·\-]\s+", "\n", section_text)

    items = []
    for line in normalized.splitlines():
        line = line.strip().strip(",")
        if not line:
            continue
        # If a line is itself comma-separated (e.g. "Python, SQL, R"),
        # split it further.
        if "," in line and len(line) < 200:
            items.extend(part.strip() for part in line.split(",") if part.strip())
        else:
            items.append(line)

    return items


def extract_name(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def extract_email(text):
    match = re.search(r"[\w.\-]+@[\w.\-]+\.\w+", text)
    return match.group(0) if match else ""


def extract_phone(text):
    match = re.search(r"(\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}", text)
    return match.group(0) if match else ""


def extract_skills(text, all_matches=None):
    section = "\n".join(_extract_section(text, h, all_matches) for h in ("Skills", "Technical Skills", "Core Competencies", "Knowledge, Skills & Abilities"))
    section = re.sub(r"(?m)^\s*[•]\s*[^:\n]+:\s*", "", section)
    return [re.sub(r"^and ", "", x, flags=re.I) for x in _split_list_items(section)]


def extract_education(text, all_matches=None):
    section = _extract_section(text, "Education", all_matches)
    if not section:
        return {}

    lines = [l.strip() for l in section.splitlines() if l.strip()]
    if not lines:
        return {}

    # Work on the first education entry (most resumes list most-recent first).
    entry_text = lines[0]
    if any(k in lines[0].lower() for k in ("university", "college", "institute")):
        degree = next((l for l in lines[1:] if re.match(r"(?:Bachelor|Master|Associate|Ph\.D|B\.S\.|M\.S\.)", l, re.I)), "")
        if degree:
            year = re.search(r"(?:19|20)\d{2}", " ".join(lines[1:3]))
            return {"school": lines[0], "degree": degree, **({"graduation": year.group()} if year else {})}
    # If degree/school/year are split across the first couple of lines
    # instead of one comma-separated line, join them for parsing.
    if len(lines) > 1 and "," not in entry_text:
        entry_text = ", ".join(lines[:2])

    education = {}

    year_match = re.search(r"(19|20)\d{2}", entry_text)
    if year_match:
        education["graduation"] = year_match.group(0)
        entry_text = entry_text.replace(year_match.group(0), "")

    parts = [p.strip(" ,") for p in re.split(r",|\u2013|-", entry_text) if p.strip(" ,")]

    degree_keywords = ("B.S.", "B.A.", "M.S.", "M.A.", "Bachelor", "Master", "Ph.D", "Associate", "Degree")
    school_keywords = ("University", "College", "Institute", "School")

    for part in parts:
        if any(k.lower() in part.lower() for k in degree_keywords) and "degree" not in education:
            education["degree"] = part
        elif any(k.lower() in part.lower() for k in school_keywords) and "school" not in education:
            education["school"] = part

    # Fallback: if we couldn't classify, keep whatever we have.
    if "degree" not in education and parts:
        education["degree"] = parts[0]
    if "school" not in education and len(parts) > 1:
        education["school"] = parts[1]

    return education


DATE_TAIL_RE = re.compile(
    r"[\s|,(]*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?"
    r"(?:19|20)\d{2}\s*(?:-|\u2013|\u2014|to)\s*(?:present|current|now|"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2})"
    r"\)?\s*$", re.I)


def _split_dates(line):
    """Split 'Title, Company  Jan 2020 - Present' into ('Title, Company', 'Jan 2020 - Present')."""
    m = DATE_TAIL_RE.search(line)
    if not m or m.start() == 0:
        return line, ""
    return line[:m.start()].strip(" |,-\u2013"), m.group(0).strip(" |,()")


def _looks_like_job_header(line):
    """
    Heuristic for "this line introduces a new job" (e.g. "Title, Company"
    or "Title - Company") vs. a bullet/description line underneath it.

    PDF text extraction frequently drops the blank lines that visually
    separated entries in the original layout, so we can't rely on blank
    lines to tell jobs apart -- we have to guess from line shape instead.
    """
    if not line or len(line) > 100 or line.endswith(".") or line.startswith(("•", "-", "▪", "●")):
        return False
    parts = [p.strip() for p in re.split(r",|\u2013|--| - | at ", line) if p.strip()]
    if len(parts) != 2:
        return False
    return line[0].isupper()


def extract_experience(text, all_matches=None):
    section = (
        _extract_section(text, "Experience", all_matches)
        or _extract_section(text, "Work Experience", all_matches)
        or _extract_section(text, "Professional Experience", all_matches)
        or _extract_section(text, "Relevant Experience", all_matches)
        or _extract_section(text, "Work History", all_matches)
    )
    if not section:
        return []

    experience = []
    lines = section.splitlines()
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        head, dates = _split_dates(line)
        if " - " in line and i+1 < len(lines) and re.search(r"\d{2}/\d{4}", lines[i+1]):
            company, title = line.split(" - ", 1)
            experience.append({"title": title, "company": company,
                               "dates": lines[i+1].strip(), "description": []})
        elif re.search(r"\d{2}/\d{4}", line):
            continue
        elif _looks_like_job_header(head):
            title, company = [p.strip() for p in re.split(r",|\u2013|--| - | at ", head)]
            experience.append({"title": title, "company": company, "dates": dates,
                               "description": []})
        elif experience:
            # A bullet/description line under the most recent job.
            experience[-1]["description"].append(line)

    return experience


def extract_projects(text, all_matches=None):
    section = _extract_section(text, "Projects", all_matches) or _extract_section(text, "Academic Projects", all_matches)
    lines = [l.strip() for l in section.splitlines() if l.strip()]
    dated = [l.split(" | ", 1)[0] for l in lines if " | " in l and re.search(r"(?:19|20)\d{2}", l.split(" | ", 1)[1])]
    items = dated or [l for l in lines if not l.startswith(("•", "Project repository:"))]
    return [{"title": item} for item in items]


def extract_certifications(text, all_matches=None):
    section = _extract_section(text, "Certifications", all_matches) or _extract_section(
        text, "Certification", all_matches
    )
    return [l.strip(" •") for l in section.splitlines() if l.strip(" •")]


def parse_resume(path):
    """Parse a resume file (PDF, or .txt) into a dict of fields plus raw_text."""
    if str(path).lower().endswith(".txt"):
        with open(path, encoding="utf-8") as fh:
            return parse_resume_text(fh.read())
    return parse_resume_text(extract_resume_text(path))


def parse_resume_text(text):
    """Parse resume text that is already extracted (pasted text, .txt files, tests)."""
    all_matches = _find_heading_matches(text)

    return {
        "name": extract_name(text),
        "email": extract_email(text),
        "phone": extract_phone(text),
        "skills": extract_skills(text, all_matches),
        "education": extract_education(text, all_matches),
        "experience": extract_experience(text, all_matches),
        "projects": extract_projects(text, all_matches),
        "certifications": extract_certifications(text, all_matches),
        "raw_text": text,
    }
