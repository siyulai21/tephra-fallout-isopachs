"""Physical coverage of one local fallout section, separate from bed qualifiers."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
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


@dataclass(frozen=True)
class BedRange:
    lower_cm: float
    upper_cm: float


# Either all exact shares or a complete set of component ranges in cm.
Composition = tuple[tuple[tuple[int, ...], float | BedRange], ...]


def _compatible_shares(log_mass, bounds):
    """Minimize KL over normalized bed depths allowed by the field log.

    With predicted group masses p, free depths are proportional to p.
    Bound-active depths clip to their endpoints. Stationarity in the
    common log scale a gives sum(x * (log(x/p) - a)) = 0. This residual
    decreases wherever any bound is active. A flat root interval gives
    the same composition at every scale.
    """
    low = np.array([b.lower_cm for b in bounds], float)
    high = np.log([b.upper_cm for b in bounds])
    lower = np.log(low, out=np.full_like(low, -np.inf), where=low > 0)

    def residual(a):
        log_x = np.clip(log_mass + a, lower, high)
        return np.exp(log_x) @ (log_x - log_mass - a)

    left = (lower - log_mass)[low > 0].min() - 1.
    right = (high - log_mass).max() + 1.
    scale = brentq(residual, left, right)
    log_x = np.clip(log_mass + scale, lower, high)
    return np.exp(log_x - logsumexp(log_x))


def composition_loss(log_cm, parts: Composition):
    """One scale-free composition score per physical log and its logit gradient.

    Unseen units enter the denominator without measured zeros. For bounded
    beds, use the closest feasible composition. By the envelope theorem the
    derivative holds this minimizing composition fixed.
    """
    normalizer = logsumexp(log_cm)
    gradient = np.exp(log_cm - normalizer)
    indices = [list(group) for group, _ in parts]
    subtotals = np.array([logsumexp(log_cm[idx]) for idx in indices])
    shares = [value for _, value in parts]
    if shares and isinstance(shares[0], BedRange):
        shares = _compatible_shares(subtotals - normalizer, shares)
    loss = 0.
    for idx, subtotal, share in zip(indices, subtotals, shares):
        if share > 0:
            loss += share * (np.log(share) + normalizer - subtotal)
            gradient[idx] -= share * np.exp(log_cm[idx] - subtotal)
    return loss, gradient
