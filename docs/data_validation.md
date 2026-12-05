# Processed dataset validation

Run from the repository root after building the fraud and ghost datasets:

```bash
python src/data/validate_datasets.py
python -m unittest discover -s src/data -p 'test_validate_datasets.py' -v
```

The audit reads the existing train, validation and test CSVs without changing them or any trained models. It writes `reports/data_validation.json` and exits with a nonzero status if integrity checks fail. An alternate processed-data directory and report path can be passed with `--processed` and `--out`.

The report records file fingerprints, split counts, positive-label prevalence, missing-value counts, fraud source/label counts, identifier and company-key overlaps for all three split pairs, exact normalized text overlaps, ghost-label consistency with the three weak signals, and the 30-posting cap for known ghost employers.

An exact-text overlap is a warning for manual investigation: shared templates can be legitimate, and the audit does not detect all near-duplicates. Company-key checks verify the stored grouping identifiers, not real-world employer identity. Missing values are reported, not automatically treated as errors. The audit checks dataset integrity, not label correctness, temporal feature availability, model performance or production readiness. It excludes the optional synthetic comparison split.

Only aggregate counts and fingerprints are recorded, not job descriptions, company names or individual posting IDs. Review the report before sharing or committing it. Do not commit the raw or processed datasets.
