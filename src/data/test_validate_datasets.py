"""Unit tests for the read-only dataset audit, using synthetic data."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from validate_datasets import audit


class DatasetAuditTests(unittest.TestCase):
    """Exercise the audit without needing the large source datasets."""

    def setUp(self):
        """Create three valid, distinct fraud splits."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        for name in ("train", "val", "test"):
            pd.DataFrame({"posting_id": [name + "1", name + "2"],
                          "company_key": [name + "a", name + "b"],
                          "fraudulent": [0, 1], "title": ["job", "job"],
                          "description": [name + " real", name + " fake"],
                          "source": ["ds1", "ds1"],
                          "label_source": ["labeled", "labeled"]}).to_csv(
                              self.folder / f"{name}.csv", index=False)

    def test_clean_splits(self):
        """A valid dataset passes and includes a file fingerprint."""
        result = audit(self.folder, "fraud")
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(len(result["splits"]["train"]["sha256"]), 64)

    def test_validation_test_overlap(self):
        """Detect company overlap even when training is unaffected."""
        path = self.folder / "test.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "company_key"] = "vala"
        frame.to_csv(path, index=False)
        result = audit(self.folder, "fraud")
        self.assertEqual(result["cross_split"]["val/test"]["company_keys"], 1)
        self.assertTrue(result["errors"])

    def test_invalid_label(self):
        """Invalid target values must fail the audit."""
        path = self.folder / "train.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "fraudulent"] = 2
        frame.to_csv(path, index=False)
        self.assertTrue(any("target" in e for e in audit(self.folder, "fraud")["errors"]))

    def test_missing_file(self):
        """Missing splits should be reported rather than silently skipped."""
        (self.folder / "val.csv").unlink()
        self.assertTrue(any("Missing file" in e for e in audit(self.folder, "fraud")["errors"]))

    def test_ghost_label_consistency(self):
        """Detect a ghost target that contradicts its generating signals."""
        for name in ("train", "val", "test"):
            pd.DataFrame({"job_id": [name + "1", name + "2"],
                          "company_id": [name + "a", name + "b"],
                          "text": [name + " real", name + " ghost"],
                          "ghost": [0, 1], "sig_reposted": [0, 0],
                          "sig_long_open": [0, 0], "sig_duplicate": [0, 1]}).to_csv(
                              self.folder / f"{name}.csv", index=False)
        self.assertEqual(audit(self.folder, "ghost")["errors"], [])
        path = self.folder / "test.csv"
        frame = pd.read_csv(path)
        frame.loc[1, "sig_duplicate"] = 0
        frame.to_csv(path, index=False)
        self.assertTrue(any("disagree" in e for e in audit(self.folder, "ghost")["errors"]))

    def test_text_overlap_warns(self):
        """Shared normalized text is diagnostic, not proof of leakage."""
        path = self.folder / "test.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "description"] = "  TRAIN   REAL "
        frame.to_csv(path, index=False)
        result = audit(self.folder, "fraud")
        self.assertTrue(result["warnings"])
        self.assertEqual(result["errors"], [])


if __name__ == "__main__":
    unittest.main()
