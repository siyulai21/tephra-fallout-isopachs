"""Find bundled input data both in a checkout and an installed distribution."""
import json
from pathlib import Path
import sys


def data_directory():
    candidates = [Path(__file__).parents[3]/"data",
                  Path(sys.prefix)/"share/tephra-fallout-isopachs"]
    for candidate in candidates:
        if (candidate/"datasets.json").exists():
            return candidate
    raise FileNotFoundError("Bundled datasets were not found. Run from a repository checkout or reinstall the distribution.")


def datasets():
    root = data_directory()
    return [{**row, "path": root/row["file"]} for row in json.loads((root/"datasets.json").read_text())["datasets"]]


def resolve_dataset(value):
    value = Path(value)
    if value.is_file() or value.suffix.lower() == ".csv" or len(value.parts) > 1:
        return value
    for row in datasets():
        if str(value).lower() in {row["name"].lower(), row["slug"]}:
            return row["path"]
    return value


def dataset_record(path):
    """Match only the actual catalogued file, never a same-named external CSV."""
    resolved = Path(path).resolve()
    root = data_directory()
    for row in datasets():
        edition_paths = {resolved}
        # Old audit receipts and raw download URLs name the original CSVs.
        # Both published names address the same bytes, including in a wheel.
        for role, published in row.get("published_paths", {}).items():
            original = (root / published).resolve()
            current = (root / row[role]).resolve()
            if resolved in (current, original):
                if original.read_bytes() != current.read_bytes():
                    raise ValueError(f"Published input differs from its registered edition: {original}")
                edition_paths.update((current, original))
                break
        if row["path"].resolve() in edition_paths:
            return row
        for previous in row.get("previous_inputs", []):
            old_path = root / previous["file"]
            if old_path.resolve() in edition_paths:
                # Optional evidence and publication receipts belong to the edition that declares them.
                edition_fields = {
                    "archive_evidence", "reported_file", "presentation", "published_paths",
                }
                common = {k: v for k, v in row.items() if k not in edition_fields}
                return {**common, **previous, "path": old_path}
        # A newly registered source table may have no previous *modelled* edition.
        if row.get("reported_file"):
            source = root / row["reported_file"]
            if source.resolve() in edition_paths:
                source_record = {k:v for k,v in row.items() if k not in
                                 ("reported_file", "archive_evidence")}
                return {**source_record, "path": source, "file": row["reported_file"]}
    return None
