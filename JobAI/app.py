"""JobAI Flask app.

Page:
    GET  /                     simple web page: upload resume, paste postings, see results
    GET  /samples/jobs, /samples/form   demo data for the web page
API:
    GET  /health               status check
    POST /upload-resume        resume PDF -> parsed profile saved to the database
    POST /screen-job           posting JSON -> fraud + ghost screening
    POST /match                resume file + raw postings -> screened, ranked results
    POST /fetch-job            job link -> posting fields (title, company, description, ...)
    POST /match-job            profile JSON + structured job requirements -> strict match
                               (only confirmed evidence earns points; see ai/job_matcher.py)
    POST /prepare-application  resume file + form HTML -> fill plan + filled form

Nothing is ever submitted to an employer: the app prepares, the user submits.
Run locally only: there is no login, and uploaded resumes contain personal data.
"""

import json
import os
from uuid import uuid4

import pymupdf as fitz
from flask import Flask, jsonify, render_template, request

from ai.autofill import personalize_form
from ai.candidate_profile import build_candidate_profile
from ai.job_fetch import FetchError, fetch_job
from ai.match_request import evaluate_payload
from ai.pipeline import load_candidate, parse_postings_text, prepare_application, run
from ai.resume_parser import parse_resume
from ai.screening import screen
from config import Config
from database.candidate import save_candidate_profile
from database.database import init_db

app = Flask(__name__)
app.config.from_object(Config)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_RESUME = (".pdf", ".txt")


def _save_resume(file, allowed=ALLOWED_RESUME):
    """Save an upload under a random name and return its path.

    A random name means two users with "resume.pdf" never overwrite each other
    and the user's filename never reaches the file system.
    """
    if file is None or file.filename == "":
        raise ValueError("Empty filename.")
    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in allowed:
        raise ValueError("Upload the resume as a " + " or ".join(a.lstrip(".").upper()
                                                                for a in allowed) + " file.")
    path = os.path.join(app.config["UPLOAD_FOLDER"], uuid4().hex + ext)
    file.save(path)
    return path


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _load_candidate_or_error(path):
    """Parse a saved resume; delete it and raise ValueError if it has no readable text."""
    try:
        cand = load_candidate(path)
        if not cand.resume_text.strip():
            raise ValueError
        return cand
    except (fitz.FileDataError, ValueError, RuntimeError):
        _remove(path)
        raise ValueError("Unreadable PDF or no extractable text. Use a text-based PDF.")


@app.route("/")
def index():
    return render_template("index.html")


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")


@app.route("/samples/jobs")
def sample_jobs():
    """Sample postings for demos (8 LinkedIn postings + 2 labeled scams)."""
    with open(os.path.join(FIXTURES, "sample_jobs.json"), encoding="utf-8") as fh:
        return app.response_class(fh.read(), mimetype="application/json")


@app.route("/samples/form")
def sample_form():
    """Sample application form for demos, with the picked job's title and company.

    Query: ?title=...&company=... (returned as text, not rendered).
    """
    with open(os.path.join(FIXTURES, "sample_application_form.html"), encoding="utf-8") as fh:
        html = personalize_form(fh.read(), request.args.get("title", "")[:200],
                                request.args.get("company", "")[:200])
    return app.response_class(html, mimetype="text/plain")


@app.route("/health")
def health():
    return jsonify({"status": "JobAI is running", "matching_available": True})


@app.route("/upload-resume", methods=["POST"])
def upload_resume():
    """Parse a PDF resume, save the profile to the database and return it."""
    if "resume" not in request.files:
        return jsonify({"error": "No file uploaded. Send it as form field 'resume'."}), 400
    try:
        save_path = _save_resume(request.files["resume"], allowed=(".pdf",))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        resume_data = parse_resume(save_path)
        if not resume_data["raw_text"].strip():
            raise ValueError("No extractable text")
    except (fitz.FileDataError, ValueError, RuntimeError):
        _remove(save_path)
        return jsonify({"error": "Unreadable PDF or no extractable text. "
                                 "Use a text-based PDF."}), 400
    profile = build_candidate_profile(resume_data)
    try:
        candidate_id = save_candidate_profile(profile, resume_path=save_path)
    except Exception:
        _remove(save_path)
        raise
    return jsonify({"candidate_id": candidate_id, "profile": profile.to_dict()}), 201


@app.route("/screen-job", methods=["POST"])
def screen_job():
    """Fraud + ghost check for one posting (JSON body)."""
    if not request.is_json:
        return jsonify({"error": "Expected application/json"}), 415
    posting = request.get_json(silent=True)
    if not isinstance(posting, dict) or not isinstance(posting.get("description"), str) \
            or not posting["description"].strip():
        return jsonify({"error": "Send a JSON object with at least a 'description'."}), 400
    return jsonify(screen(posting).to_dict())


@app.route("/match", methods=["POST"])
def match_jobs():
    """Screen and rank raw postings for an uploaded resume.

    Form fields: resume (file); postings (JSON list) and/or postings_text (pasted
    postings split by lines of ---, with optional "Company:", "Salary:" lines).
    """
    if "resume" not in request.files:
        return jsonify({"error": "Send the resume as form field 'resume'."}), 400
    # jobs added with the form fields come as a JSON list; pasted text is parsed too
    try:
        postings = parse_postings_text(request.form.get("postings")) \
            + parse_postings_text(request.form.get("postings_text"))
    except (ValueError, json.JSONDecodeError) as exc:
        return jsonify({"error": f"Could not read the postings: {exc}"}), 400
    if not postings:
        return jsonify({"error": "Add at least one posting."}), 400
    try:
        path = _save_resume(request.files["resume"])
        _load_candidate_or_error(path)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    cand, results = run(path, postings)
    return jsonify({"candidate": cand.profile.to_dict(), "results": results})


@app.route("/match-job", methods=["POST"])
def match_job_endpoint():
    """Strict match against structured requirements (Yannik's matcher, ai/job_matcher.py)."""
    if not request.is_json:
        return jsonify({"error": "Expected application/json"}), 415
    try:
        return jsonify(evaluate_payload(request.get_json(silent=True)))
    except (ValueError, TypeError, OverflowError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/fetch-job", methods=["POST"])
def fetch_job_endpoint():
    """Read a job posting from its link. JSON body: {"url": "..."}.

    Returns the posting fields for the user to check before adding the job.
    """
    if not request.is_json:
        return jsonify({"error": "Expected application/json"}), 415
    url = (request.get_json(silent=True) or {}).get("url", "")
    if not isinstance(url, str) or len(url) > 2000:
        return jsonify({"error": "Send a job link as 'url'."}), 400
    try:
        return jsonify(fetch_job(url))
    except FetchError as exc:
        return jsonify({"error": str(exc)}), 422


@app.route("/prepare-application", methods=["POST"])
def prepare():
    """Build the autofill plan for an application form.

    Form fields: resume (file), form_html (the application page HTML),
    verdict (optional; 'blocked' refuses).
    """
    if "resume" not in request.files or not request.form.get("form_html"):
        return jsonify({"error": "Send 'resume' (file) and 'form_html'."}), 400
    try:
        path = _save_resume(request.files["resume"])
        cand = _load_candidate_or_error(path)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        out = prepare_application(cand, request.form["form_html"],
                                  {"verdict": request.form.get("verdict", "ok")})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 403
    return jsonify(out)


@app.errorhandler(413)
def too_large(error):
    return jsonify({"error": "Request exceeds 10 MB"}), 413


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", debug=False)
