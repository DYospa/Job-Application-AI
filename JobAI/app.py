import os
from uuid import uuid4
import fitz
from flask import Flask, request, jsonify

from config import Config
from database.database import init_db
from database.candidate import save_candidate_profile
from ai.resume_parser import parse_resume
from ai.candidate_profile import build_candidate_profile
from ai.match_request import evaluate_payload

app = Flask(__name__)
app.config.from_object(Config)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


@app.route("/")
def index():
    return jsonify({"status": "JobAI is running", "phase": 1, "matching_available": True})


@app.route("/upload-resume", methods=["POST"])
def upload_resume():
    """
    Accepts a PDF resume, runs the Phase 1 pipeline
    (parse -> candidate profile -> save to DB), and returns the result.
    """
    if "resume" not in request.files:
        return jsonify({"error": "No file uploaded. Send it as form field 'resume'."}), 400

    file = request.files["resume"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF resumes are supported right now."}), 400

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], uuid4().hex + ".pdf")
    file.save(save_path)

    try:
        resume_data = parse_resume(save_path)
        if not resume_data["raw_text"].strip():
            raise ValueError("No extractable text")
    except (fitz.FileDataError, ValueError, RuntimeError):
        os.remove(save_path)
        return jsonify({"error": "Unreadable PDF or no extractable text. Use a text-based PDF."}), 400
    profile = build_candidate_profile(resume_data)
    try:
        candidate_id = save_candidate_profile(profile, resume_path=save_path)
    except Exception:
        os.remove(save_path)
        raise

    return jsonify({"candidate_id": candidate_id, "profile": profile.to_dict()}), 201


@app.route("/match-job", methods=["POST"])
def match_job_endpoint():
    if not request.is_json:
        return jsonify({"error": "Expected application/json"}), 415
    try:
        return jsonify(evaluate_payload(request.get_json(silent=True)))
    except (ValueError, TypeError, OverflowError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.errorhandler(413)
def too_large(error):
    return jsonify({"error": "Request exceeds 10 MB"}), 413


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", debug=False)
