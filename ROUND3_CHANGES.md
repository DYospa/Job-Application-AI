# Round 3 — Skill normalization

Built from Round 2. Added JobAI/ai/skill_normalizer.py and integrated it into CandidateProfile construction. Exact case-insensitive aliases, whitespace cleanup, ordered deduplication, unknown skill preservation. Raw parser output and profile schema remain unchanged. No new dependencies. Added 17 test cases including both bundled PDFs; 35 tests passed (18 previous + 17 new).

Limitations: curated aliases are not a comprehensive taxonomy; abbreviations may be ambiguous across industries. No inference from descriptions, proficiency extraction, or fuzzy matching. Existing persisted profiles are not migrated. Fraud and job matching models unchanged; full Flask/database integration not tested. Run `python -m pytest -q` from JobAI to reproduce.
