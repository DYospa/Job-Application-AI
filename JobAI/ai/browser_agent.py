"""Browser agent: fill a live job application page with Playwright.

Opens the page, reads every visible field and its label from the DOM, builds
the same fill plan as ``autofill.build_fill_plan``, fills the confident
fields, attaches the resume, highlights what the user still has to answer and
takes a screenshot. It never clicks submit: the user reviews and submits.

Needs: ``pip install playwright`` and ``playwright install chromium``.
"""

from ai.autofill import build_fill_plan

# JS run in the page: list fillable fields with the text a person would read as their label
READ_FIELDS_JS = """
() => {
  const out = [];
  const seenGroups = new Set();
  const labelFor = (el) => {
    if (el.id) {
      const l = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (l) return l.innerText.trim();
    }
    const wrap = el.closest('label');
    if (wrap) return wrap.innerText.trim();
    const by = el.getAttribute('aria-labelledby');
    if (by) { const n = document.getElementById(by); if (n) return n.innerText.trim(); }
    return '';
  };
  document.querySelectorAll('input, select, textarea').forEach((el, i) => {
    const type = (el.getAttribute('type') || el.tagName).toLowerCase();
    const style = window.getComputedStyle(el);
    if (type !== 'file' && (style.display === 'none' || style.visibility === 'hidden')) return;
    if (!el.id) el.id = `jobai_field_${i}`;
    let label = labelFor(el), options = [];
    if (type === 'radio' || type === 'checkbox') {
      if (!el.name || seenGroups.has(el.name)) return;
      seenGroups.add(el.name);
      const group = document.querySelectorAll(`input[name="${CSS.escape(el.name)}"]`);
      options = [...group].map(g => labelFor(g) || g.value);
      const fs = el.closest('fieldset');
      label = (fs && fs.querySelector('legend')) ? fs.querySelector('legend').innerText.trim()
                                                 : el.name;
    } else if (el.tagName === 'SELECT') {
      options = [...el.options].filter(o => o.value !== '').map(o => o.text.trim());
    }
    out.push({id: el.id, name: el.name || '', type, label,
              placeholder: el.getAttribute('placeholder') || '',
              aria_label: el.getAttribute('aria-label') || '', options,
              required: el.required});
  });
  return out;
}
"""

HIGHLIGHT_JS = """
(plan) => {
  const colors = {fill: '#e8f5e9', upload: '#e8f5e9', review: '#fff4d6', sensitive: '#fde2e1'};
  plan.forEach(p => {
    const el = document.getElementById(p.field_id);
    if (el && colors[p.action]) { el.style.background = colors[p.action];
      el.setAttribute('data-jobai', p.action); }
  });
}
"""


def _fill_one(frame, p):
    """Fill a single planned field in a page or iframe. Returns True if it was filled."""
    sel = f"[id='{p.field_id}']"
    el = frame.query_selector(sel)
    if el is None:
        return False
    tag = el.evaluate("e => e.tagName").lower()
    ftype = (el.get_attribute("type") or tag).lower()
    if p.action == "upload":
        el.set_input_files(p.value)
        return True
    if tag == "select":
        frame.select_option(sel, label=p.value)
    elif ftype in ("radio", "checkbox"):
        name = el.get_attribute("name")
        for g in frame.query_selector_all(f"input[name='{name}']"):
            gid = g.get_attribute("id")
            lab = frame.query_selector(f"label[for='{gid}']") if gid else None
            text = (lab.inner_text().strip() if lab else g.get_attribute("value")) or ""
            if text == p.value:
                g.check()
    else:
        el.fill(p.value)
    return True


def fill_page(page, candidate):
    """Fill the application form on an open Playwright page (no submit).

    Looks in the page and in every iframe, since many job sites (Greenhouse
    embeds, for example) put the form inside an iframe.

    Args:
        page: Playwright Page already showing the application form.
        candidate: Candidate from ``pipeline.load_candidate``.

    Returns:
        List of FieldPlan; ``note`` says when a planned fill failed on the page.
    """
    plan = []
    for frame in page.frames:
        try:
            fields = frame.evaluate(READ_FIELDS_JS)
        except Exception:  # a frame that is gone or blocks scripts
            continue
        if not fields:
            continue
        frame_plan = build_fill_plan(fields, candidate.data)
        for p in frame_plan:
            if p.action not in ("fill", "upload"):
                continue
            try:
                _fill_one(frame, p)
            except Exception as exc:  # the page won't let us set it: leave it for the user
                p.action, p.note = "review", f"Could not fill automatically ({type(exc).__name__})"
        try:
            frame.evaluate(HIGHLIGHT_JS, [p.to_dict() for p in frame_plan])
        except Exception:
            pass
        plan.extend(frame_plan)
    return plan


def fill_live_form(url, candidate, screenshot=None, headless=True, keep_open_ms=0):
    """Open an application URL (or file:// path), fill it and take a screenshot.

    Args:
        url: Application page URL.
        candidate: Candidate from ``pipeline.load_candidate``.
        screenshot: Optional path for a full-page PNG after filling.
        headless: False to watch the browser work.
        keep_open_ms: With a visible browser, how long to leave it open for review.

    Returns:
        List of FieldPlan.
    """
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded")
        plan = fill_page(page, candidate)
        if screenshot:
            page.screenshot(path=screenshot, full_page=True)
        if not headless and keep_open_ms:
            page.wait_for_timeout(keep_open_ms)
        browser.close()
    return plan
