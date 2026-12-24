"""Reduce disjoint primary beds to one constraint on each local deposit."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .observations import Observations
from .phases import PhaseTable


@dataclass(frozen=True)
class Sections:
    data: Observations
    ids: tuple[str, ...]
    evidence: tuple[tuple[str, ...], ...]
    completeness: tuple[str, ...]
    assumed: tuple[str, ...]
    unbounded: tuple[str, ...]

    def exact_totals(self):
        """Measured complete stacks only. No fitted minima or conditional totals."""
        d = self.data
        return {name: float(d.log_value[i]) for i, name in enumerate(self.ids)
                if not d.censored[i] and not d.reported_minimum[i] and name not in self.assumed}


def reduce_sections(table: PhaseTable, *, assume_undifferentiated=True):
    """Combine source endpoints in linear cm *before* dropping unassigned beds.

    Requires an audited disjoint partition. Membership and local completeness
    are independent. Neither a shared coordinate nor an apparently exhaustive
    list of labels can establish closure. Never assign zero to an omitted phase.
    """
    groups = defaultdict(list)
    for i, row in enumerate(table.readings):
        if row.section_completeness not in {"complete", "partial", "unknown"}:
            raise ValueError("Section fitting requires explicit SectionCompleteness")
        groups[row.section].append(i)
    data = table.data.reported_bounds()
    starts, ids, evidence, assumed, unbounded, bounds = [], [], [], [], [], []
    for name, ix in groups.items():
        rows = [table.readings[i] for i in ix]
        first = rows[0]
        status = first.section_completeness
        if any(r.section_completeness != status for r in rows):
            raise ValueError(f"{name}: inconsistent SectionCompleteness")
        if len(ix) > 1:
            if any(r.scope == "cumulative_all" or "ALL" in r.phases.split("|") for r in rows):
                raise ValueError(f"{name}: choose components or their total")
            used = set()
            for row in rows:
                # A local, uncorrelated bed can repeat a candidate label
                # without duplicating a known unit (e.g. Fuji HO-040).
                if (row.attribution == "unknown" or row.phases == "undifferentiated"
                        or (row.attribution == "ambiguous" and "|" not in row.phases)):
                    continue
                possible = set(row.phases.replace("|", "+").split("+"))
                if possible & used:
                    raise ValueError(f"{name}: overlapping phase measurements")
                used.update(possible)
            if np.any(data.log_sd[ix]):
                raise ValueError(f"{name}: combining measurement errors needs a dependence model")
        complete = status == "complete"
        if (status == "unknown" and len(ix) == 1 and
                (first.scope == "cumulative_all" or
                 (assume_undifferentiated and first.phases == "undifferentiated"))):
            complete = True
            assumed.append(name)

        # An upper-only term has no positive lower endpoint. A partial
        # exposure has no finite upper bound even when each bed has one.
        sub = data.subset(ix)
        low = np.where(sub.censored & ~sub.lower_censored, -np.inf, sub.log_value)
        high = np.where(sub.interval, sub.interval_log_upper,
                        np.where(sub.lower_censored, np.inf, sub.log_value))
        lower = logsumexp(low)
        upper = logsumexp(high) if complete else np.inf
        if not np.isfinite(lower) and not np.isfinite(upper):
            unbounded.append(name)
            continue
        starts.append(ix[0])
        ids.append(name)
        evidence.append(tuple(r.evidence for r in rows))
        bounds.append((lower, upper))
    if not starts:
        raise ValueError("No usable section thickness constraints")
    lo, hi = np.array(bounds).T
    interval = np.isfinite(lo) & np.isfinite(hi) & (lo < hi)
    result = Observations(data.xy[starts], np.where(np.isfinite(lo), lo, hi),
                          interval | ~np.isfinite(lo), data.log_sd[starts], data.row_ids[starts],
                          lower_censored=interval, interval_log_upper=np.where(interval, hi, np.nan),
                          reported_minimum=~np.isfinite(hi))
    completeness = tuple(table.readings[i].section_completeness for i in starts)
    return Sections(result, tuple(ids), tuple(evidence), completeness, tuple(assumed), tuple(unbounded))
