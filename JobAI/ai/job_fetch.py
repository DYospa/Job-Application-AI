"""Get a job posting from its link.

Tries, in order:
    1. schema.org JobPosting data embedded in the page (Greenhouse, Lever,
       Workday, iCIMS, most company career sites)
    2. LinkedIn job links: LinkedIn's public job page
    3. pages that build themselves with JavaScript: open them in a headless
       browser (Playwright, if installed) and try 1 again
    4. the page's main text as the description

Returns a posting dict ready for the pipeline. The posting date (when the page
gives one) feeds the ghost-job check: "open for 90 days" is direct evidence.

Only public http(s) pages are fetched; local and private network addresses are
refused so the app can't be pointed at things on your own network.
"""

import ipaddress
import json
import re
import socket
import urllib.request
from datetime import datetime, timezone
from html import unescape
from urllib.parse import urlparse

USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
MAX_BYTES = 3_000_000
TIMEOUT = 15
MIN_TEXT = 300  # fewer characters than this is not a job description


class FetchError(ValueError):
    """The link could not be turned into a job posting."""


# ------------------------------------------------------------------ safety

def check_url(url):
    """Allow only public http(s) URLs. Raises FetchError otherwise."""
    parts = urlparse((url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("Use a full job link starting with http:// or https://")
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except socket.gaierror:
        raise FetchError(f"Could not find the site {parts.hostname}. Check the link.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved \
                or ip.is_multicast or ip.is_unspecified:
            raise FetchError("That link points to a local or private address.")
    return url.strip()


def fetch_html(url):
    """Download a page (public http(s) only, 3 MB max)."""
    req = urllib.request.Request(check_url(url), headers={
        "User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            check_url(resp.geturl())  # redirects must also stay public
            raw = resp.read(MAX_BYTES + 1)
            charset = resp.headers.get_content_charset() or "utf-8"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 429, 999):
            raise FetchError("The site blocked the request (it may need a login or block "
                             "automated visits). Paste the job description instead.")
        raise FetchError(f"The site answered with error {exc.code}.")
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise FetchError(f"Could not load the page ({getattr(exc, 'reason', exc)}).")
    if len(raw) > MAX_BYTES:
        raise FetchError("The page is too large to read.")
    return raw.decode(charset, errors="replace")


# ------------------------------------------------------------------ parsing

def html_to_text(html):
    """HTML description -> plain text that keeps line breaks and bullets."""
    from bs4 import BeautifulSoup
    html = html or ""
    # many sites store the description as escaped HTML ("&lt;p&gt;...")
    if "&lt;" in html and html.count("<") < html.count("&lt;"):
        html = unescape(html)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for tag in soup.find_all(["br", "p", "div", "h1", "h2", "h3", "h4", "ul", "ol", "tr"]):
        tag.insert_after("\n")
    text = unescape(soup.get_text())
    lines = [re.sub(r"[ \t\xa0]+", " ", l).strip() for l in text.splitlines()]
    out, blank = [], False
    for l in lines:
        if l:
            out.append(l)
            blank = False
        elif not blank and out:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def _iter_ld(node):
    """Walk JSON-LD (lists, @graph) and yield every object."""
    if isinstance(node, list):
        for n in node:
            yield from _iter_ld(n)
    elif isinstance(node, dict):
        yield node
        for key in ("@graph", "mainEntity", "itemListElement"):
            if key in node:
                yield from _iter_ld(node[key])


def _is_jobposting(obj):
    t = obj.get("@type")
    return t == "JobPosting" or (isinstance(t, list) and "JobPosting" in t)


def find_jobposting(html):
    """Return the first schema.org JobPosting object in the page, or None."""
    for block in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                            html or "", re.S | re.I):
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            try:  # some sites leave raw control characters in the JSON
                data = json.loads(re.sub(r"[\x00-\x1f]", " ", block.strip()))
            except json.JSONDecodeError:
                continue
        for obj in _iter_ld(data):
            if _is_jobposting(obj):
                return obj
    return None


def _name(value):
    if isinstance(value, dict):
        return str(value.get("name") or "").strip()
    if isinstance(value, list) and value:
        return _name(value[0])
    return str(value or "").strip()


def _location(jp):
    if str(jp.get("jobLocationType", "")).upper() == "TELECOMMUTE":
        remote = "Remote"
    else:
        remote = ""
    locs = jp.get("jobLocation") or []
    locs = locs if isinstance(locs, list) else [locs]
    places = []
    for loc in locs:
        addr = loc.get("address", {}) if isinstance(loc, dict) else {}
        if isinstance(addr, str):
            places.append(addr)
            continue
        city = addr.get("addressLocality", "")
        region = addr.get("addressRegion", "")
        place = ", ".join(p for p in (city, region) if p)
        if place and place not in places:
            places.append(place)
    text = "; ".join(places[:3])
    return ", ".join(p for p in (text, remote) if p)


def _salary(jp):
    sal = jp.get("baseSalary") or jp.get("estimatedSalary")
    if isinstance(sal, list):
        sal = sal[0] if sal else None
    if not isinstance(sal, dict):
        return str(sal or "")
    cur = "$" if sal.get("currency", "USD") == "USD" else (sal.get("currency", "") + " ")
    val = sal.get("value", sal)
    if not isinstance(val, dict):
        return f"{cur}{val}"
    unit = {"YEAR": "/yr", "HOUR": "/hr", "MONTH": "/mo", "WEEK": "/wk"}.get(
        str(val.get("unitText", "")).upper(), "")

    def fmt(x):
        try:
            return f"{cur}{float(x):,.0f}" if float(x) >= 100 else f"{cur}{float(x):,.2f}"
        except (TypeError, ValueError):
            return ""
    lo, hi, one = fmt(val.get("minValue")), fmt(val.get("maxValue")), fmt(val.get("value"))
    if lo and hi and lo != hi:
        return f"{lo} - {hi}{unit}"
    return f"{lo or hi or one}{unit}" if (lo or hi or one) else ""


def _date(value):
    """ISO date string -> ISO date (YYYY-MM-DD) or ''."""
    if not value:
        return ""
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return d.date().isoformat()
    except ValueError:
        m = re.match(r"\d{4}-\d{2}-\d{2}", str(value))
        return m.group(0) if m else ""


def posting_from_jobposting(jp, url=""):
    """Map a schema.org JobPosting object to the app's posting dict."""
    emp = jp.get("employmentType", "")
    if isinstance(emp, list):
        emp = ", ".join(emp)
    posting = {
        "title": unescape(str(jp.get("title") or "")).strip(),
        "company": _name(jp.get("hiringOrganization")),
        "location": _location(jp),
        "salary": _salary(jp),
        "employment_type": str(emp).replace("_", " ").title() if emp else "",
        "description": html_to_text(str(jp.get("description") or "")),
        "url": str(jp.get("url") or url),
    }
    posted, until = _date(jp.get("datePosted")), _date(jp.get("validThrough"))
    if posted:
        posting["listed_time"] = posted
        days = (datetime.now(timezone.utc).date() - datetime.fromisoformat(posted).date()).days
        if days >= 0:
            posting["days_open"] = days
    if until:
        # informational only: company sites often set this months ahead by default,
        # so it is not used as the 60-day listing-window ghost signal
        posting["valid_through"] = until
    return posting


def posting_from_page_text(html, url=""):
    """Fallback: title from <title>/og:title, description from the page's main text."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", attrs={"property": "og:title"})
    title = (og.get("content") if og else "") or (soup.title.get_text() if soup.title else "")
    site = soup.find("meta", attrs={"property": "og:site_name"})
    main = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup
    for tag in main(["nav", "header", "footer", "script", "style", "noscript", "form"]):
        tag.decompose()
    text = html_to_text(str(main))
    title = re.split(r"\s+[|\-–]\s+", title.strip())[0] if title else ""
    return {"title": title.strip(), "company": site.get("content", "").strip() if site else "",
            "description": text, "url": url}


LINKEDIN_RE = re.compile(r"linkedin\.com/.*?(?:jobs/view/(?:[\w-]*-)?|currentJobId=)(\d{6,})")


def linkedin_guest_url(url):
    """LinkedIn job link -> LinkedIn's public (no login) job page, or None."""
    m = LINKEDIN_RE.search(url)
    return f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m.group(1)}" if m else None


def posting_from_linkedin_guest(html, url):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")

    def text(sel):
        el = soup.select_one(sel)
        return el.get_text(" ", strip=True) if el else ""
    desc_el = soup.select_one(".show-more-less-html__markup, .description__text")
    return {"title": text(".top-card-layout__title, h2"),
            "company": text(".topcard__org-name-link, .topcard__flavor"),
            "location": text(".topcard__flavor--bullet"),
            "description": html_to_text(str(desc_el)) if desc_el else "", "url": url}


def render_html(url):
    """Load a page in a headless browser and return its HTML after scripts run."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    check_url(url)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=TIMEOUT * 1000)
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass
            check_url(page.url)
            html = page.content()
            browser.close()
            return html
    except FetchError:
        raise
    except Exception:
        return None


def _good(posting):
    return len(posting.get("description", "")) >= MIN_TEXT


def fetch_job(url, use_browser=True):
    """Turn a job link into a posting dict.

    Args:
        url: Job posting link.
        use_browser: Allow the headless-browser step for JavaScript pages.

    Returns:
        Posting dict (title, company, location, salary, description, url, and
        listed_time / days_open / expiry when the page gives dates), plus
        ``source`` saying how it was read.

    Raises:
        FetchError: with a message that can be shown to the user.
    """
    url = check_url(url)
    guest = linkedin_guest_url(url)
    if guest:
        posting = posting_from_linkedin_guest(fetch_html(guest), url)
        if _good(posting):
            return dict(posting, source="LinkedIn public job page")
    html = None
    try:
        html = fetch_html(url)
    except FetchError:
        if not use_browser:
            raise
    if html:
        jp = find_jobposting(html)
        if jp:
            posting = posting_from_jobposting(jp, url)
            if posting["description"]:
                return dict(posting, source="job data on the page")
    if use_browser:
        rendered = render_html(url)
        if rendered:
            jp = find_jobposting(rendered)
            if jp:
                return dict(posting_from_jobposting(jp, url), source="job data after loading the page")
            posting = posting_from_page_text(rendered, url)
            if _good(posting):
                return dict(posting, source="page text (check the fields)")
    if html:
        posting = posting_from_page_text(html, url)
        if _good(posting):
            return dict(posting, source="page text (check the fields)")
    raise FetchError("Couldn't find a job description on that page. Paste the description "
                     "into the box instead.")
