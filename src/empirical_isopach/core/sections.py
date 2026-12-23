"""Physical coverage of one local fallout section, separate from bed qualifiers."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .catalog import data_directory


COVERAGE = {"complete", "partial", "unknown"}


@dataclass(frozen=True)
class Section:
    completeness: str
    evidence: tuple[str, ...]
    basis: str


def section_records(path, rows):
    """Join the bundled register only to its own inputs. Also accept portable inline flags."""
    path = Path(path).resolve()
    groups = defaultdict(list)
    flags = {}
    for row in rows:
        if row.get("Pseudo", "").strip().lower() in {"yes", "true", "1"}:
            continue
        key = (row.get("SectionID", row["EvidenceID"]) or "").strip()
        evidence = (row["EvidenceID"] or "").strip()
        if not key or not evidence or "|" in evidence:
            raise ValueError("Missing section or invalid EvidenceID")
        groups[key].append(evidence)
        if "SectionCompleteness" in row:
            value = row["SectionCompleteness"]
            if value not in COVERAGE or flags.setdefault(key, value) != value:
                raise ValueError(f"{key}: invalid or conflicting SectionCompleteness")

    records = {}
    root = data_directory() / "inputs"
    if path.parent == root.resolve():
        with (root / "section-completeness.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["Input"] != path.name:
                    continue
                key = r["SectionID"]
                status = r["SectionCompleteness"]
                ids = tuple(r["EvidenceIDs"].split("|"))
                if (key in records or status not in COVERAGE or not r["Basis"].strip()
                        or flags.get(key, status) != status
                        or ids != tuple(sorted(groups.get(key, ())))):
                    raise ValueError(f"{path.name} {key}: conflicting or stale section record")
                records[key] = Section(status, ids, r["Basis"])
        if records.keys() != groups.keys():
            raise ValueError(f"{path.name}: missing section coverage")
    else:
        for key, ids in groups.items():
            records[key] = Section(flags.get(key, "unknown"), tuple(sorted(ids)), "inline" if flags else "legacy")
    return records


def section_digest(records):
    """Fingerprint just this edition's decisions, independent of other eruptions."""
    decisions = [(key, r.completeness, r.evidence, r.basis) for key, r in sorted(records.items())]
    return sha256(json.dumps(decisions, separators=(",", ":")).encode()).hexdigest()


def composition_loss(log_cm, parts):
    """KL from observed shares to predicted group shares, and logit derivative.

    One dimensionless score per physical log, invariant to scaling all beds.
    Unseen units enter the denominator, without assigning them a measured zero.
    """
    normalizer = logsumexp(log_cm)
    gradient = np.exp(log_cm - normalizer)
    loss = 0.
    for group, share in parts:
        idx = list(group)
        subtotal = logsumexp(log_cm[idx])
        loss += share * (np.log(share) + normalizer - subtotal)
        gradient[idx] -= share * np.exp(log_cm[idx] - subtotal)
    return loss, gradient
