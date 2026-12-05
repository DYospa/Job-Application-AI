"""Audit processed JobAI datasets without modifying data or trained models."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
SIGNALS = ("sig_reposted", "sig_long_open", "sig_duplicate")


def sha256(path):
    """Return a streaming SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_keys(frame, columns):
    """Return normalized nonempty text keys for exact-overlap checks."""
    normalized = [
        frame[c]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        for c in columns
    ]
    keys = normalized[0]
    for column in normalized[1:]:
        keys = keys.str.cat(column, sep="\x1f")
    return set(keys[keys.str.replace("\x1f", "", regex=False).str.strip().ne("")])


def audit(folder, kind):
    """Return split summaries, integrity failures and diagnostic warnings."""
    if kind == "fraud":
        label, identifier, group = "fraudulent", "posting_id", "company_key"
        text_cols = ["title", "description"]
        extra = ["source", "label_source"]
    elif kind == "ghost":
        label, identifier, group = "ghost", "job_id", "company_id"
        text_cols = ["text"]
        extra = list(SIGNALS)
    else:
        raise ValueError(f"Unknown dataset kind: {kind}")

    required = {label, identifier, group, *text_cols, *extra}
    result = {"splits": {}, "cross_split": {}, "errors": [], "warnings": []}
    frames = {}
    for name in SPLITS:
        path = folder / f"{name}.csv"
        if not path.is_file():
            result["errors"].append(f"Missing file: {path}")
            continue
        frame = pd.read_csv(
            path, low_memory=False, dtype={identifier: "string", group: "string"}
        )
        missing = sorted(required - set(frame.columns))
        if missing:
            result["errors"].append(f"{name}: missing columns {missing}")
            continue
        frames[name] = frame
        if frame.empty:
            result["errors"].append(f"{name}: empty split")
        if not frame[label].isin([0, 1]).all():
            result["errors"].append(f"{name}: invalid or missing target values")
        elif frame[label].nunique() < 2:
            result["errors"].append(f"{name}: only one target class")
        if frame[identifier].isna().any() or frame[identifier].duplicated().any():
            result["errors"].append(f"{name}: missing or duplicate posting identifiers")
        valid_labels = pd.to_numeric(frame[label], errors="coerce")
        summary = {
            "rows": len(frame),
            "positive_count": int((valid_labels == 1).sum()),
            "positive_rate": float((valid_labels == 1).mean()) if len(frame) else None,
            "sha256": sha256(path),
            "missing_by_column": {c: int(n) for c, n in frame.isna().sum().items()},
        }
        if kind == "fraud":
            summary["source_label_counts"] = [
                {"source": str(source), "label": str(y), "rows": int(count)}
                for (source, y), count in frame.groupby(["source", label], dropna=False)
                .size()
                .items()
            ]
        else:
            if not frame[list(SIGNALS)].isin([0, 1]).all().all():
                result["errors"].append(f"{name}: invalid or missing ghost signals")
            else:
                expected = frame[list(SIGNALS)].max(axis=1)
                mismatches = int((expected != frame[label]).sum())
                if mismatches:
                    result["errors"].append(
                        f"{name}: {mismatches} ghost labels disagree with signals"
                    )
        result["splits"][name] = summary

    for left, right in combinations(frames, 2):
        a, b = frames[left], frames[right]
        id_overlap = len(set(a[identifier].dropna()) & set(b[identifier].dropna()))
        group_overlap = len(set(a[group].dropna()) & set(b[group].dropna()))
        text_overlap = len(text_keys(a, text_cols) & text_keys(b, text_cols))
        pair = f"{left}/{right}"
        result["cross_split"][pair] = {
            "posting_ids": id_overlap,
            "company_keys": group_overlap,
            "exact_text_keys": text_overlap,
        }
        if id_overlap or group_overlap:
            result["errors"].append(f"{pair}: overlapping posting IDs or company keys")
        if text_overlap:
            result["warnings"].append(
                f"{pair}: {text_overlap} shared normalized text keys"
            )

    if kind == "ghost" and frames:
        all_rows = pd.concat(frames.values(), ignore_index=True)
        counts = all_rows[group].dropna().value_counts()
        violations = int((counts > 30).sum())
        result["companies_over_cap"] = violations
        if violations:
            result["errors"].append(
                f"{violations} known companies exceed the 30-posting cap"
            )
    return result


def main():
    """Run both audits and write aggregate results to a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/data_validation.json")
    )
    args = parser.parse_args()
    report = {
        "fraud": audit(args.processed / "v2", "fraud"),
        "ghost": audit(args.processed / "ghost", "ghost"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for kind, data in report.items():
        print(f"{kind}: {len(data['errors'])} errors, {len(data['warnings'])} warnings")
        for level in ("errors", "warnings"):
            for message in data[level]:
                print(f"  {level.upper()}: {message}")
    print(f"Report: {args.out}")
    return int(any(data["errors"] for data in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
