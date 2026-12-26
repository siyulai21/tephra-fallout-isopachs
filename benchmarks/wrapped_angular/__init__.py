"""Matched geographic, known-field and thickness–area comparisons for wrapped angular covariance."""


def has_wrapped_archive(record):
    """Earlier editions require a wrapped packet, even if its files are missing."""
    archived = record.get("wrapped_archive", True)
    if not isinstance(archived, bool):
        raise ValueError(f"{record['slug']}: wrapped_archive must be a boolean")
    return archived


def wrapped_records(records):
    """Use the signed historical inputs if the active field survey has changed."""
    from src.empirical_isopach.core.catalog import data_directory

    selected = []
    for record in records:
        if not has_wrapped_archive(record):
            continue
        previous = [r for r in record.get("previous_inputs", []) if r.get("wrapped_archive")]
        if previous:
            edition, = previous
            record = {**record, **edition}
            if "path" in record:
                record["path"] = data_directory() / edition["file"]
        selected.append(record)
    return selected


def wrapped_input(slug):
    """Resolve a historical experiment against the survey signed with its fit."""
    from src.empirical_isopach.core.catalog import datasets

    record, = wrapped_records([r for r in datasets() if r["slug"] == slug])
    return record["path"]
