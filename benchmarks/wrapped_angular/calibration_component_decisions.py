"""Decisions on the 21 fixed Campanian test sites, preserving unknown classifications."""

from collections import Counter
from math import exp, isfinite, log

import numpy as np

from . import calibration_component_interpolation as theory
from .calibration_component_precision import PROBES
from .calibration_component_validate import ROUTES
from .calibration_receipts import require

ARCHIVE_TOL = 1.e-9
LEVELS = ("high", "covered", "low", "open")


def fixed(i):
    return dict(node=i, shift=theory.node(i), fraction=exp(-theory.node(i)))


def compare(x, y):
    lo, hi = x[0]-y[1], x[1]-y[0]
    require(-1. <= lo <= hi <= 1., "Invalid opposite-endpoint pairing")
    return dict(difference_low=lo, difference_high=hi,
                sign="positive" if lo > 0. else "negative" if hi < 0. else "open")


def controls(adjusted, targets):
    """Paired routes at three specific nodes, neither combined nor narrowed."""
    rows = []
    keys = ["evidence", *(r["evidence_id"] for r in targets)]
    require(len(keys) == len(set(keys)) == PROBES+1, "Duplicated comparison identity")
    for i in theory.DIRECT:
        _, z0, p0, _ = adjusted[0, i]
        _, z1, p1, _ = adjusted[1, i]
        for key, x, y in zip(keys, np.vstack([z0, p0]), np.vstack([z1, p1]), strict=True):
            overlap = min(x[1], y[1])-max(x[0], y[0])
            vacuous = (key == "evidence" and not isfinite(overlap)) or (
                key != "evidence" and (tuple(x) == (0., 1.) or tuple(y) == (0., 1.)))
            rows.append(dict(**fixed(i), observable=key, main_low=x[0], main_high=x[1],
                             direct_low=y[0], direct_high=y[1], overlap=overlap, passed=int(overlap >= 0.),
                             uninformative=int(vacuous)))
    return rows


def measurements(record, adjusted, metadata):
    """All raw and widened quantities. No comparison between separate sites."""
    targets = record["targets"]
    evidence, fixed_nodes, direct = [], [], []
    previous = adjusted[0, 0][2]
    require([tuple((a["route"], a["node"])) for a in metadata] == ROUTES and len(targets) == PROBES,
            "Unexpected experiment dimensions")
    for info in metadata:
        r, i, normalizer = info["route"], info["node"], info["log_normalizer"]
        raw, z, p, guard = adjusted[r, i]
        avg = raw.estimate[0]
        require(z[0] <= z[1] and isfinite(z[1]) and np.all(p[:, 0] <= p[:, 1]),
                "Empty simultaneous interval")
        evidence.append(dict(route=r, **fixed(i), log_normalizer=normalizer, mean_ratio=avg,
                             ratio_low=raw.low[0], ratio_high=raw.high[0], probability_allowance=guard,
                             log_estimate=normalizer+log(avg) if avg > 0. else -np.inf,
                             raw_log_low=normalizer+log(raw.low[0]) if raw.low[0] > 0. else -np.inf,
                             raw_log_high=normalizer+log(raw.high[0]), log_low=z[0], log_high=z[1],
                             inversion_error=raw.error))
        for j, (row, bounds) in enumerate(zip(targets, p, strict=True)):
            decision = theory.status(*bounds)
            details = dict(row_id=row["row_id"], evidence_id=row["evidence_id"], **fixed(i),
                           estimate=raw.estimate[j+1] if avg > 0. else None,
                           raw_low=raw.low[j+1], raw_high=raw.high[j+1], lower=bounds[0], upper=bounds[1])
            if r:
                direct.append(details)
                continue
            archived = row["archived_survival"]
            reference = (max(0., archived-ARCHIVE_TOL), min(1., archived+ARCHIVE_TOL)) if i == 0 else previous[j]
            base = theory.status(*previous[j])
            changed = i > 0 and "open" not in (base, decision) and decision != base
            fixed_nodes.append(dict(**details, status=decision, baseline=base,
                                    reference="archive" if i == 0 else "unshifted",
                                    reference_low=reference[0], reference_high=reference[1],
                                    reference_status=theory.status(*reference), **compare(bounds, reference),
                                    changed=int(changed), newly_covered=int(base == "high" and decision == "covered")))
    return evidence, fixed_nodes, direct


def envelopes(adjusted, targets):
    """Preserve primary and broad algebraic curvature bounds as separate analyses."""
    z = np.array([adjusted[0, i][1] for i in range(theory.NODES)])
    p = np.array([adjusted[0, i][2] for i in range(theory.NODES)])
    require(p.shape == (theory.NODES, PROBES, 2), "Incomplete site grid")
    grids, cells = [], []
    for name, curvature in (("intercept", theory.CURVATURE), ("broad", theory.BROAD)):
        for j, row in enumerate(targets):
            tags = dict(method=name, curvature=curvature, row_id=row["row_id"], evidence_id=row["evidence_id"])
            result, steps = theory.continuous(z, p[:, j], curvature)
            grids.append(dict(**tags, **result))
            for value in steps:
                require(value["lower"] <= value["upper"] and
                        all(value["lower"] <= p[k, j, 1] and p[k, j, 0] <= value["upper"]
                            for k in (value["first"], value["last"])), "Cell contradicts a node")
                cells.append(dict(**tags, **value))
    return grids, cells


def strata(targets):
    keys = [r["row_id"] for r in targets]
    grouped = dict(all=keys, compiler=[], named=[], named_land=[], named_offshore=[])
    for row in targets:
        k = row["row_id"]
        grouped[row["trace"]].append(k)
        if row["trace"] == "named":
            grouped["named_"+row["setting"]].append(k)
            grouped[row["evidence_id"]] = [k]
    require(len(set(keys)) == PROBES and len(grouped) == 8 and len(grouped["compiler"]) == 18
            and len(grouped["named"]) == 3 and len(grouped["named_land"]) == 2,
            "Changed traceability or named-site groups")
    return grouped


def summaries(targets, nodes, envelopes):
    """Separate all-fraction support from a witness at the same tested fraction."""
    table = {(r["row_id"], r["node"]): r for r in nodes}
    whole = {(r["row_id"], r["method"]): r for r in envelopes}
    require(len(nodes) == len(table) == PROBES*theory.NODES and len(whole) == len(envelopes) == 2*PROBES,
            "Duplicate or missing comparison")
    counts, evidence, sites = [], [], []
    for row in targets:
        k = row["row_id"]
        seq = [table[k, i] for i in range(theory.NODES)]
        resolved = [v for v in seq if v["status"] != "open"]
        a = resolved[0] if resolved else None
        b = next((v for v in resolved if v["status"] != a["status"]), None)
        changes = [v["node"] for v in seq if v["changed"]]
        covered = [v["node"] for v in seq if v["newly_covered"]]
        sites.append(dict(**row, archived_status=seq[0]["reference_status"], baseline=seq[0]["status"],
                          half=seq[32]["status"], quarter=seq[64]["status"],
                          intercept=whole[k, "intercept"]["status"], broad=whole[k, "broad"]["status"],
                          witnessed=int(b is not None),
                          node_a=a["node"] if b else None, node_b=b["node"] if b else None,
                          first_status=a["status"] if b else None, second_status=b["status"] if b else None,
                          changed_nodes=" ".join(map(str, changes)), covered_nodes=" ".join(map(str, covered))))
    for group, ids in strata(targets).items():
        selected = [s for s in sites if s["row_id"] in ids]
        series = []
        for j in ["archive", *range(theory.NODES), "intercept", "broad"]:
            if isinstance(j, int):
                active = [table[k, j] for k in ids]
                choices = [r["status"] for r in active]
                changed = sum(r["changed"] for r in active)
                fresh = sum(r["newly_covered"] for r in active)
                series.append(fresh)
                label = dict(scope="node", **fixed(j))
            else:
                choices = [r["archived_status"] if j == "archive" else r[j] for r in selected]
                changed = fresh = None
                label = dict(scope=j, node=None, shift=None, fraction=None)
            c = Counter(choices)
            require(set(c) <= set(LEVELS) and sum(c.values()) == len(ids), "Unknown comparison status")
            counts.append(dict(population=group, n=len(ids), **label, **{k: c[k] for k in LEVELS},
                               changed=changed, newly_covered=fresh))
        best = max(series)
        evidence.append(dict(population=group, n=len(ids), unshifted_high=sum(s["baseline"] == "high" for s in selected),
                             any_witness=sum(s["witnessed"] for s in selected),
                             changed_vs_baseline=sum(bool(s["changed_nodes"]) for s in selected),
                             high_to_covered=sum(bool(s["covered_nodes"]) for s in selected),
                             common_high_to_covered=best,
                             best_nodes=" ".join(str(i) for i, n in enumerate(series) if n == best) if best else ""))
    return sites, counts, evidence
