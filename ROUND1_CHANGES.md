# JobAI round 1
Original tests: 12 passed, 1 skipped. Both supplied PDFs raised NameError.
Changes: conservative column detection with lossless fallback; close PDF on errors; remove unused pypdf import; declare PyMuPDF dependency; recognize additional headings; combine skill sections; reject bullet job headers; random upload filenames and reject unreadable or textless PDFs. Existing profile schema preserved.
Tests: 17 passed. Both supplied PDFs parse without exception. The more complex DoronResume.pdf still has poor field extraction (zero skills and experience, excessive project/certification items); no accuracy claim. Flask/DB integration not run because Flask is unavailable in the test environment. No OCR, multi-degree schema change, fraud retraining or GitHub push performed. Column detection remains heuristic. Review on a separate branch before merging.
Run from JobAI: pip install -r requirements.txt; python -m pytest -q.
