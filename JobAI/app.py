"""JobAI Flask app.

Pages:
    GET  /                 simple web page: upload resume, paste postings, see results
API:
    POST /upload-resume    resume PDF -> parsed profile saved to the database (Phase 1)
    POST /screen-job       posting JSON -> fraud + ghost screening
    POST /match            resume file + postings JSON -> screened, ranked results
    POST /prepare-application  resume file + form HTML -> fill plan + filled form

Nothing is ever submitted to an employer: the app prepares, the user submits.
"""

import json
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from ai.candidate_profile import build_candidate_profile
from ai.pipeline import load_candidate, prepare_application, run
from ai.resume_parser import parse_resume
from ai.screening import screen
from config import Config
from database.candidate import save_candidate_profile
from database.database import init_db

app = Flask(__name__)
app.config.from_object(Config)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def _save_resume(file):
    """Save an uploaded resume and return its path (PDF or TXT only)."""
    name = secure_filename(file.filename or "")
    if not name.lower().endswith((".pdf", ".txt")):
        raise ValueError("Upload the resume as a PDF or .txt file.")
    path = os.path.join(app.config["UPLOAD_FOLDER"], name)
    file.save(path)
    return path


def _postings_from_text(text):
    """Accept a JSON list/object of postings, or plain postings separated by lines of ---."""
    text = (text or "").strip()
    if not text:
        return []
    if text[0] in "[{":
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    return [{"title": block.strip().splitlines()[0], "description": block.strip()}
            for block in text.split("\n---") if block.strip()]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "JobAI is running"})


@app.route("/upload-resume", methods=["POST"])
def upload_resume():
    """Parse a resume, save the profile to the database and return it."""
    if "resume" not in request.files:
        return jsonify({"error": "No file uploaded. Send it as form field 'resume'."}), 400
    try:
        path = _save_resume(request.files["resume"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    profile = build_candidate_profile(parse_resume(path))
    candidate_id = save_candidate_profile(profile, resume_path=path)
    return jsonify({"candidate_id": candidate_id, "profile": profile.to_dict()}), 201


@app.route("/screen-job", methods=["POST"])
def screen_job():
    """Fraud + ghost check for one posting (JSON body)."""
    posting = request.get_json(silent=True)
    if not posting or not posting.get("description"):
        return jsonify({"error": "Send JSON with at least a 'description'."}), 400
    return jsonify(screen(posting).to_dict())


@app.route("/match", methods=["POST"])
def match_jobs():
    """Screen and rank postings for an uploaded resume.

    Form fields: resume (file), postings (JSON list, or text blocks split by ---).
    """
    if "resume" not in request.files:
        return jsonify({"error": "Send the resume as form field 'resume'."}), 400
    try:
        path = _save_resume(request.files["resume"])
        postings = _postings_from_text(request.form.get("postings"))
    except (ValueError, json.JSONDecodeError) as exc:
        return jsonify({"error": str(exc)}), 400
    if not postings:
        return jsonify({"error": "Add at least one posting."}), 400
    cand, results = run(path, postings)
    return jsonify({"candidate": cand.profile.to_dict(), "results": results})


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
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    cand = load_candidate(path)
    try:
        out = prepare_application(cand, request.form["form_html"],
                                  {"verdict": request.form.get("verdict", "ok")})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 403
    return jsonify(out)


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
