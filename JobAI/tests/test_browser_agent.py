"""Live-page filling with Playwright (skipped if Playwright or Chromium is missing)."""
import os
from pathlib import Path

import pytest

from ai.pipeline import load_candidate

pw = pytest.importorskip("playwright.sync_api")
FIX = Path(__file__).parent / "fixtures"
FORM_URL = (FIX / "sample_application_form.html").resolve().as_uri()


def _cand(tmp_path):
    cand = load_candidate(str(FIX / "resumes" / "data_scientist.txt"))
    resume = tmp_path / "3f9a1c.pdf"
    resume.write_bytes(b"%PDF-1.4 test")
    cand.data["resume_upload"] = str(resume)
    return cand


def _browser_ok():
    try:
        with pw.sync_playwright() as p:
            p.chromium.launch(headless=True).close()
        return True
    except Exception:
        return False


needs_browser = pytest.mark.skipif(not _browser_ok(), reason="Chromium not installed")


@needs_browser
def test_fills_form_inside_iframe(tmp_path):
    from ai.browser_agent import fill_page
    wrapper = tmp_path / "embed.html"
    wrapper.write_text(f'<h1>Careers</h1><iframe src="{FORM_URL}" width="800" height="900"></iframe>')
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(wrapper.as_uri())
        page.wait_for_timeout(500)
        plan = fill_page(page, _cand(tmp_path))
        frame = page.frames[1]
        assert frame.input_value("#first_name") == "Jordan"
        assert frame.input_value("#email") == "jordan.lee@example.com"
        browser.close()
    assert any(p.action == "sensitive" for p in plan)
