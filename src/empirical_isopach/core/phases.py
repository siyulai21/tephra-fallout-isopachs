"""Translate an audited phase register into disjoint observation operators."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .observations import Observations, read_observations


_COMPLETENESS = {"measurement": "complete", "lower_limit": "minimum",
                 "upper_limit": "upper_limit", "interval": "range"}
DEPOSIT_TYPES = frozenset({"main_fall", "associated_fall", "combined", "unknown"})
_SCOPES = {"single_phase", "phase_subset", "cumulative_all", "undifferentiated_distal"}


@dataclass(frozen=True)
class Reading:
    evidence: str
    section: str
    phases: str
    scope: str
    attribution: str
    reported_cm: tuple[float, ...]  # Source values for reports, before log transformation.
    section_completeness: str | None = None  # None for pre-SectionCompleteness files.
    deposit_type: str | None = None  # A missing legacy column differs from an explicit "unknown".

    def alternatives(self, names):
        """Return competing sets of indices. An empty tuple needs further interpretation."""
        # A verified whole sequence has a known sum even if its individual
        # beds cannot be correlated. A|ALL remains a competing interpretation.
        if self.scope == "cumulative_all" and self.phases == "ALL":
            return (tuple(range(len(names))),)
        if self.attribution == "unknown" or self.scope == "undifferentiated_distal":
            return ()
        if self.attribution == "ambiguous" and "|" not in self.phases:
            return ()
        groups = []
        for label in self.phases.split("|"):
            if label == "ALL":
                group = tuple(range(len(names)))
            else:
                units = label.split("+")
                if not set(units) <= set(names):
                    raise ValueError(f"{self.evidence}: unmodelled unit in {label}")
                group = tuple(sorted(names.index(u) for u in units))
            if len(set(group)) != len(group) or group in groups:
                raise ValueError(f"{self.evidence}: repeated phase or alternative")
            groups.append(group)
        return tuple(groups)


@dataclass(frozen=True)
class PhaseTable:
    data: Observations
    readings: tuple[Reading, ...]
    vent: tuple[float, float]
    sha256: str

    def select(self, mask):
        mask = np.asarray(mask, bool)
        if mask.shape != (len(self.readings),):
            raise ValueError("Use one selection flag per reading")
        cut = {self.readings[i].section for i in np.flatnonzero(~mask)}
        # Deleting a layer invalidates closure, even when every retained
        # measurement is intact. A whole-section holdout leaves other logs intact.
        selected = tuple(replace(r, section_completeness="partial")
                         if r.section in cut and r.section_completeness is not None else r
                         for r, keep in zip(self.readings, mask, strict=True) if keep)
        return replace(self, data=self.data.subset(mask), readings=selected)


def read_phases(path):
    """Read source cm and location once. Keep IDs aligned through spatial sorting."""
    data, meta = read_observations(path)
    if meta["ignored_pseudo_rows"] or data.reported_minimum.any():
        raise ValueError("Use the source phase table without pseudo or preconverted rows")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"EvidenceID", "SectionID", "Phases", "PhaseAttribution",
                    "SequenceScope", "ThicknessCompleteness", "Kind"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Expected the phase register columns from templates/phases.csv")
        if reader.fieldnames.count("DepositType") > 1:
            raise ValueError("Duplicate DepositType column")
        rows = list(reader)
    seen, sections, readings, coverage = set(), {}, [], {}
    for idx, xy in zip(data.row_ids, data.xy, strict=True):
        row = rows[idx - 2]
        rid, section, label, scope, attribution = (
            (row[key] or "").strip() for key in
            ("EvidenceID", "SectionID", "Phases", "SequenceScope", "PhaseAttribution")
        )
        if not rid or not section or rid in seen:
            raise ValueError(f"Missing section or missing/duplicate EvidenceID at row {idx}")
        seen.add(rid)
        if not np.array_equal(sections.setdefault(section, xy), xy):
            raise ValueError(f"{section}: one SectionID cannot span multiple positions")
        deposit_type = row.get("DepositType")
        if "DepositType" in row and deposit_type not in DEPOSIT_TYPES:
            raise ValueError(f"{rid}: invalid DepositType {deposit_type!r}")
        state = row.get("SectionCompleteness")
        if ("SectionCompleteness" in row and state not in {"complete", "partial"}
                or coverage.setdefault(section, state) != state):
            raise ValueError(f"{section}: expected a consistent SectionCompleteness")
        if _COMPLETENESS.get(row["Kind"]) != row["ThicknessCompleteness"]:
            raise ValueError(f"{rid}: Kind and ThicknessCompleteness disagree")
        if (scope not in _SCOPES or attribution not in {"certain", "ambiguous", "unknown"}
                or not label or ("|" in label and attribution != "ambiguous")
                or (label == "ALL") != (scope == "cumulative_all")
                or (scope == "single_phase" and "+" in label)
                or (scope == "undifferentiated_distal" and label != "undifferentiated")
                or (label == "undifferentiated" and attribution == "certain")):
            raise ValueError(f"{rid}: inconsistent phase metadata")
        if row["Kind"] == "interval":
            reported = (float(row["Lower_cm"]), float(row["Upper_cm"]))
        else:
            reported = (float(row["Thickness"] if row["Kind"] == "measurement" else row["Limit_cm"]),)
        readings.append(Reading(rid, section, label, scope, attribution, reported, state, deposit_type))
    minimum = data.lower_censored & ~data.interval
    data = replace(data, censored=data.censored & ~minimum, lower_censored=data.interval,
                   reported_minimum=minimum)
    return PhaseTable(data, tuple(readings), tuple(meta["vent_lonlat"]), meta["input_sha256"])


@dataclass(frozen=True)
class Design:
    table: PhaseTable
    names: tuple[str, ...]
    # Each observation has one or more mutually exclusive candidate sums.
    operators: tuple[tuple[tuple[int, ...], ...], ...]
    unresolved: tuple[str, ...]
    evidence: tuple[tuple[str, ...], ...]
    assumed_totals: tuple[str, ...]

    def direct(self, k):
        return np.array([op == ((k,),) for op in self.operators], dtype=bool)


def design(table, names, *, minimum_sections=(), undifferentiated_as_total=True):
    """Require an explicit partition. Never infer physical identity from proximity.

    minimum_sections is an opt-in audit decision that *all* rows of each named
    section are disjoint primary beds within the target. Use only their sum of
    lower endpoints, once, as a reported minimum of the whole.

    By default, outside those sections treat a lone bed labelled
    "undifferentiated" as an observation of the sum. Keep its bounds and source
    classification. Explicitly partial sections contribute only a lower
    bound on the total. Exclude known partial packages in legacy tables.
    """
    names = tuple(names)
    if (not names or len(names) != len(set(names)) or
            any(not n.strip() or n != n.strip() or n in {"ALL", "undifferentiated"}
                or "+" in n or "|" in n for n in names)):
        raise ValueError("Specify distinct elementary phase names")
    by_section = {}
    for i, row in enumerate(table.readings):
        by_section.setdefault(row.section, []).append(i)
    minimum_sections = set(minimum_sections)
    if not minimum_sections <= by_section.keys():
        raise ValueError("Unknown minimum SectionID")
    keep, operators, unresolved, evidence, assumed = [], [], [], [], []
    data = table.data.subset(np.arange(len(table.readings)))
    for section, indices in by_section.items():
        if section in minimum_sections:
            if (np.any(data.censored[indices] & ~data.interval[indices])
                    or np.any(data.log_sd[indices]) or
                    any(table.readings[i].alternatives(names) for i in indices)):
                raise ValueError(f"{section}: require unresolved, disjoint positive beds only")
            first = indices[0]
            data.log_value[first] = np.logaddexp.reduce(data.log_value[indices])
            data.reported_minimum[first] = True
            data.censored[first] = data.lower_censored[first] = False
            data.interval_log_upper[first] = np.nan
            evidence.append(tuple(table.readings[i].evidence for i in indices))
            keep.append(first)
            operators.append((tuple(range(len(names))),))
            continue
        used = set()
        for i in indices:
            row = table.readings[i]
            if undifferentiated_as_total and row.phases == "undifferentiated":
                if len(indices) != 1:
                    raise ValueError(f"{section}: cannot treat a component as a section total")
                assumed.append(row.evidence)
                op = (tuple(range(len(names))),)
            else:
                op = row.alternatives(names)
            if row.section_completeness == "partial" and (
                    row.phases == "ALL" or row.evidence in assumed):
                # A selected bed cannot put a ceiling on a complete deposit.
                if data.censored[i] and not data.interval[i]:
                    if row.evidence in assumed:
                        assumed.remove(row.evidence)
                    op = ()
                else:
                    data.censored[i] = data.lower_censored[i] = False
                    data.reported_minimum[i] = True
                    data.interval_log_upper[i] = np.nan
            if not op:
                unresolved.append(row.evidence)
                continue
            possible = set().union(*op)
            if used & possible:
                raise ValueError(f"{section}: overlapping measurements, select one representation")
            used.update(possible)
            evidence.append((row.evidence,))
            keep.append(i)
            operators.append(op)
    selected = replace(table, data=data.subset(np.array(keep, dtype=int)),
                       readings=tuple(table.readings[i] for i in keep))
    return Design(selected, names, tuple(operators), tuple(unresolved), tuple(evidence), tuple(assumed))
