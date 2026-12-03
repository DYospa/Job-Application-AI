"""Run JobAI end to end from the command line.

Examples:
    # rank 200 LinkedIn postings for a resume
    python run_pipeline.py --resume sample_resume.pdf \\
        --jobs ../data/raw/linkedin/postings.csv --sample 200

    # also prepare an application form for the best safe match
    python run_pipeline.py --resume tests/fixtures/resumes/data_scientist.txt \\
        --jobs tests/fixtures/sample_jobs.json \\
        --form tests/fixtures/sample_application_form.html

    # fill a live application page in a browser (never submits)
    python run_pipeline.py --resume my_resume.pdf --jobs jobs.json --apply-url https://...

    # check a job straight from its link
    python run_pipeline.py --resume my_resume.pdf --url "https://boards.greenhouse.io/..."

--jobs takes .json (list of posting dicts) or .csv (LinkedIn postings.csv or any
CSV with title + description columns).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ai.autofill import personalize_form  # noqa: E402
from ai.job_fetch import FetchError, fetch_job  # noqa: E402
from ai.pipeline import prepare_application, run, save_report  # noqa: E402

LINKEDIN_COLS = {"company_name": "company", "formatted_work_type": "employment_type",
                 "formatted_experience_level": "experience_level",
                 "normalized_salary": "salary", "job_posting_url": "url"}


def load_jobs(path, sample=None, seed=42):
    """Read postings from .json or .csv into a list of dicts."""
    path = Path(path)
    if path.suffix == ".json":
        jobs = json.loads(path.read_text())
        return jobs[:sample] if sample else jobs
    df = pd.read_csv(path, low_memory=False)
    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed)
    df = df.rename(columns=LINKEDIN_COLS)
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict("records")


def main():
    ap = argparse.ArgumentParser(description="Screen, rank and prepare job applications.")
    ap.add_argument("--resume", required=True, help="resume .pdf or .txt")
    ap.add_argument("--jobs", help="postings .json or .csv")
    ap.add_argument("--url", action="append", default=[],
                    help="job posting link (repeat --url for several)")
    ap.add_argument("--sample", type=int, help="random sample of postings from a big CSV")
    ap.add_argument("--top", type=int, default=10, help="rows to print")
    ap.add_argument("--out", default="output/report.json")
    ap.add_argument("--form", help="application form HTML file to fill for the best safe match")
    ap.add_argument("--apply-url", help="live application page to fill in a browser")
    ap.add_argument("--show-browser", action="store_true", help="open a visible browser window")
    args = ap.parse_args()

    if not args.jobs and not args.url:
        ap.error("give --jobs and/or --url")
    jobs = load_jobs(args.jobs, args.sample) if args.jobs else []
    for link in args.url:
        try:
            job = fetch_job(link)
            print(f"Read {job['title'] or link} ({job['source']})")
            jobs.append(job)
        except FetchError as exc:
            print(f"Skipped {link}: {exc}")
    if not jobs:
        sys.exit("No postings to check.")
    cand, results = run(args.resume, jobs)
    save_report(results, args.out)

    counts = pd.Series([r["verdict"] for r in results]).value_counts().to_dict()
    print(f"\n{cand.profile.name or 'Candidate'}: {len(results)} postings screened "
          f"({counts.get('ok', 0)} ok, {counts.get('caution', 0)} ghost caution, "
          f"{counts.get('blocked', 0)} blocked as likely fraud)\n")
    print(f"{'#':>2}  {'score':>5}  {'verdict':8} {'title':45} company")
    for i, r in enumerate(results[:args.top], 1):
        print(f"{i:>2}  {r['match_score']:>5.1f}  {r['verdict']:8} {r['title'][:45]:45} "
              f"{(r['company'] or '')[:30]}")
        if r["missing_required"]:
            print(f"{'':19}missing: {', '.join(r['missing_required'][:6])}")
        if r["verdict"] != "ok" and r["red_flags"]:
            print(f"{'':19}flags: {'; '.join(r['red_flags'][:2])}")
    blocked = [r for r in results if r["verdict"] == "blocked"]
    if blocked:
        print("\nBlocked as likely fraud:")
        for r in blocked[:5]:
            print(f"  - {r['title'][:60]} (fraud score {r['fraud_prob']}): "
                  f"{'; '.join(r['red_flags'][:2])}")
    print(f"\nFull report: {args.out}")

    best = next((r for r in results if r["verdict"] == "ok"), None)
    if args.form and best:
        form = personalize_form(Path(args.form).read_text(), best["title"], best["company"])
        app = prepare_application(cand, form, best)
        out_html = Path(args.out).with_name("filled_application.html")
        out_html.write_text(app["filled_html"])
        print(f"\nApplication prepared for: {best['title']} ({best['company']})")
        print(f"  {app['summary']}")
        for p in app["plan"]:
            if p["action"] in ("review", "sensitive"):
                print(f"  you fill: {p['label'][:55]}  ({p['note']})")
        print(f"  Filled form for review: {out_html}")
    if args.apply_url:
        from ai.browser_agent import fill_live_form
        shot = Path(args.out).with_name("application_screenshot.png")
        plan = fill_live_form(args.apply_url, cand, screenshot=str(shot),
                              headless=not args.show_browser)
        print(f"\nFilled {sum(p.action == 'fill' for p in plan)} fields on {args.apply_url} "
              f"(not submitted). Screenshot: {shot}")


if __name__ == "__main__":
    main()
