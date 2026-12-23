"""Translate an audited phase register into disjoint observation operators."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .observations import Observations, read_observations
from .sections import section_digest, section_records


_COMPLETENESS = {"measurement": "complete", "lower_limit": "minimum",
                 "upper_limit": "upper_limit", "interval": "range"}
_SCOPES = {"single_phase", "phase_subset", "cumulative_all", "undifferentiated_distal"}


@dataclass(frozen=True)
class Reading:
    evidence: str
    section: str
    phases: str
    scope: str
    attribution: str
    reported_cm: tuple[float, ...]  # Source values for reports, before log transformation.
    section_completeness: str = "unknown"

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
    sections_sha256: str | None = None

    def select(self, mask):
        mask = np.asarray(mask, bool)
        if mask.shape != (len(self.readings),):
            raise ValueError("Use one selection flag per reading")
        removed = {r.section for r, keep in zip(self.readings, mask) if not keep}
        if any(r.section in removed and r.section_completeness == "complete"
               for r, keep in zip(self.readings, mask) if keep):
            raise ValueError("Cannot partially select a complete section")
        return replace(self, data=self.data.subset(mask),
                       readings=tuple(self.readings[i] for i in np.flatnonzero(mask)))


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
        rows = list(reader)
    coverage = section_records(path, rows)
    seen, sections, readings = set(), {}, []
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
        status = coverage[section].completeness
        if status == "complete" and row["Kind"] == "lower_limit":
            raise ValueError(f"{section}: a minimum cannot verify a complete section")
        if status == "partial" and scope == "cumulative_all" and row["Kind"] != "lower_limit":
            raise ValueError(f"{section}: partial section conflicts with cumulative total")
        readings.append(Reading(rid, section, label, scope, attribution, reported, status))
    minimum = data.lower_censored & ~data.interval
    data = replace(data, censored=data.censored & ~minimum, lower_censored=data.interval,
                   reported_minimum=minimum)
    return PhaseTable(data, tuple(readings), tuple(meta["vent_lonlat"]), meta["input_sha256"],
                      section_digest(coverage))


@dataclass(frozen=True)
class Design:
    table: PhaseTable
    names: tuple[str, ...]
    # Each observation has one or more mutually exclusive candidate sums.
    operators: tuple[tuple[tuple[int, ...], ...], ...]
    unresolved: tuple[str, ...]
    evidence: tuple[tuple[str, ...], ...]
    assumed_totals: tuple[str, ...]
    # For a verified total with resolved components, one conditional
    # composition per collapsed row. The shares carry no absolute scale.
    compositions: tuple[tuple[tuple[tuple[int, ...], float], ...], ...] = ()

    def direct(self, k):
        return np.array([op == ((k,),) for op in self.operators], dtype=bool)


def _complete_section(table, indices, names, data):
    """Return a single whole-column observation when the local log needs closure."""
    rows = [table.readings[i] for i in indices]
    first, section = indices[0], rows[0].section
    if len(rows) == 1 and rows[0].scope == "cumulative_all":
        return None
    groups, used = [], set()
    for row in rows:
        op = row.alternatives(names)
        possible = set().union(*op)
        if row.scope == "cumulative_all" or used & possible:
            raise ValueError(f"{section}: overlapping measurements, select one representation")
        used.update(possible)
        groups.append(op[0] if len(op) == 1 else ())
    # An exhaustive partition already constrains every unit exactly once.
    if all(groups) and len(used) == len(names):
        return None
    if len(rows) > 1 and np.any(data.log_sd[indices]):
        raise ValueError(f"{section}: provide a reviewed total for component errors")
    if np.any(data.reported_minimum[indices]):
        raise ValueError(f"{section}: a minimum cannot verify a complete section")
    shares = ()
    values = rows[0].reported_cm
    if len(rows) > 1:
        # A ceiling contributes only to the upper endpoint of the sum.
        low = sum(r.reported_cm[0] for i, r in zip(indices, rows)
                  if not data.censored[i] or data.interval[i])
        high = sum(r.reported_cm[-1] for r in rows)
        values = (low, high) if 0 < low < high else (high,)
        data.log_value[first] = np.log(values[0])
        data.censored[first] = high > low
        data.lower_censored[first] = 0 < low < high
        data.interval_log_upper[first] = np.log(high) if 0 < low < high else np.nan
    # Unknown correlations and ranges give no unique observed composition.
    if all(groups) and not data.censored[first]:
        shares = tuple((g, r.reported_cm[0] / values[0]) for g, r in zip(groups, rows))
    whole = replace(rows[0], phases="ALL", scope="cumulative_all", reported_cm=values,
                    attribution="certain" if all(groups) else "unknown")
    return whole, shares


def design(table, names, *, minimum_sections=(), undifferentiated_as_total=True):
    """Require an explicit partition. Never infer physical identity from proximity.

    minimum_sections is an opt-in audit decision that *all* rows of each named
    section are disjoint primary beds within the target. Use only their sum of
    lower endpoints, once, as a reported minimum of the whole.

    By default, outside those sections treat a lone bed labelled
    "undifferentiated" as an observation of the sum. Keep its bounds and source
    classification. Skip known partial packages except for preserved minima.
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
    readings = list(table.readings)
    compositions = {}
    for section, indices in by_section.items():
        if readings[indices[0]].section_completeness == "complete":
            if section in minimum_sections:
                raise ValueError(f"{section}: cannot downgrade a complete section to a minimum")
            closed = _complete_section(table, indices, names, data)
            if closed is not None:
                first = indices[0]
                readings[first], compositions[first] = closed
                evidence.append(tuple(table.readings[i].evidence for i in indices))
                keep.append(first)
                operators.append((tuple(range(len(names))),))
                continue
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
            if (undifferentiated_as_total and row.phases == "undifferentiated"
                    and (row.section_completeness != "partial"
                         or (len(indices) == 1 and data.reported_minimum[i]))):
                if len(indices) != 1:
                    raise ValueError(f"{section}: cannot treat a component as a section total")
                assumed.append(row.evidence)
                op = (tuple(range(len(names))),)
            else:
                op = row.alternatives(names)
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
                       readings=tuple(readings[i] for i in keep))
    return Design(selected, names, tuple(operators), tuple(unresolved), tuple(evidence), tuple(assumed),
                  tuple(compositions.get(i, ()) for i in keep))
