"""Matched geographic, known-field and thickness–area comparisons for wrapped angular covariance."""


def has_wrapped_archive(record):
    """Earlier editions require a wrapped packet, even if its files are missing."""
    archived = record.get("wrapped_archive", True)
    if not isinstance(archived, bool):
        raise ValueError(f"{record['slug']}: wrapped_archive must be a boolean")
    return archived


def wrapped_records(records):
    return [record for record in records if has_wrapped_archive(record)]
