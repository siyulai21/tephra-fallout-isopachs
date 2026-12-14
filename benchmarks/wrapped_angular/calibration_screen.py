"""Audit the first component selection under correlated censoring without changing fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtri

from .calibration_blocks import load
from .calibration_design import LATITUDE, METRIC, MODES, THRESHOLD
from .calibration_events import COUNTS, adaptive, components
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, survey_hash, version_record, write_json
from .calibration_selection import (
    EPS, GROUP_COLUMNS, ORDERS, closed_form, metrics, posterior, real_result, repeated_results, selection, stable,
)

PLAN = STUDY / "screen/PLAN.md"
PLAN_SHA256 = "82ec5be2a5ae591f409c48501b580ca73e025e890993473553434510bd3cc3ee"
SURVEYS = {"hudson-1991", "askja-1875", "sakurajima-satsuma", "mocho-huilo"}
FILES = ("results.csv", "refinement.csv", "adaptive.csv", "groups.npz")


def descriptors(point, rho):
    weights, _ = posterior(point)
    return dict(rho_min=rho.min(), rho_max=rho.max(), rho_point_weighted=weights @ rho)


def archived(root):
    records = json.loads((root / "data/datasets.json").read_text(encoding="utf-8"))["datasets"]
    require(len(records) == 29, "Expected the original 29-case edition")
    included = set()
    for row in sorted(records, key=lambda r: r["slug"]):
        _, data, meta, _, _, _, report = load(root, row)
        n = int(data.censored.sum())
        if n not in (1, 2):
            continue
        name = row["slug"]
        included.add(name)
        for mode in MODES if n == 2 else MODES[:1]:
            print("Archive", name, mode, flush=True)
            panel = components(data, meta["vent_lonlat"][1], mode)
            result = real_result(panel)
            record = result[0]
            info = dict(context="archive", survey=name, location="distinct", requested=mode, effective=panel.mode,
                        survey_sha256=survey_hash(data), input_sha256=report["input_sha256"],
                        point_sites=int((~data.censored).sum()), bounded_ids=" ".join(map(str, data.row_ids[data.censored])),
                        readings=n, dependence="conditional")
            if n == 2:
                info.update(descriptors(panel.point, panel.correlation))
            if mode == MODES[0]:
                fit = report["fit"]
                require(fit["proposed"] == record["proposed"] and fit["refined"] == record["screen_selected"]
                        and fit["continuation"] == panel.mode, f"Screen or mode mismatch in {name}")
                np.testing.assert_allclose(1. - record["screen_loss"], fit["screen_mass_retained"], atol=1e-10, rtol=0.)
                info.update(archived_selected=fit["refined"], archived_retained=fit["screen_mass_retained"])
            yield info, result
    require(included == SURVEYS, "Unexpected low-dimensional surveys")


def location_choices(data):
    """Pick an observed upper limit using geometry alone. Repetitions use this one location."""
    xy = data.xy * METRIC
    rows = np.flatnonzero(data.censored)
    radius = np.linalg.norm(xy[rows], axis=1)
    nearest = cdist(xy[rows], xy[~data.censored]).min(axis=1)
    require(np.all(data.log_value[rows] == np.log(THRESHOLD)), "Unexpected cluster limit")
    for label, score in (("nearest-vent", radius), ("most-isolated", -nearest)):
        j = np.lexsort((data.row_ids[rows], score))[0]
        keep = ~data.censored
        keep[rows[j]] = True
        info = dict(location=label, bounded_ids=str(data.row_ids[rows[j]]), radius_km=radius[j],
                    nearest_detection_km=nearest[j])
        yield info, data.subset(keep)


def endpoint(point, logp, m, rho, group_size):
    """Keep identical marginal probabilities and product screening under either limiting dependence."""
    require(rho in (0., 1.), "Expected exact endpoint correlation")
    rule = selection(point, logp[:, None], count=m)
    return closed_form(point, logp * (m if rho == 0. else 1.), rule, group_size)


def stress_cases():
    path = STUDY / "synthetic/inputs.npz"
    trials, _, _ = read(path)
    for name, _, seed, arm, data in trials:
        if seed != 72437 or arm != "inspected":
            continue
        for site, partial in location_choices(data):
            print("Cluster", name, site["location"], flush=True)
            panel = components(partial, LATITUDE, MODES[0])
            point, lp, g = panel.point, panel.logp[:, 0], panel.group_size
            results = repeated_results(point, lp, panel.upper[:, 0], panel.correlation, COUNTS, g)
            results[1] = endpoint(point, lp, 1, 0., g)
            info = dict(context="cluster", survey=name, **site, requested=MODES[0], effective=panel.mode,
                        survey_sha256=survey_hash(partial), input_sha256=digest(path),
                        point_sites=int((~partial.censored).sum()))
            rho = descriptors(point, panel.correlation)
            for m in (1, *COUNTS):
                yield dict(**info, readings=m, dependence="conditional", **rho), results[m]
                for label, r in (("independent", 0.), ("identical", 1.)):
                    yield dict(**info, readings=m, dependence=label, rho_min=r, rho_max=r,
                               rho_point_weighted=r), endpoint(point, lp, m, r, g)


def constructed():
    """Exercise a deliberate high-loss example under five dependence assumptions."""
    point = np.log(np.r_[np.full(96, .01/96), .99])
    p = np.r_[np.full(96, .99), .5]
    for r in (0., .5, .9, .99, 1.):
        info = dict(context="constructed", survey="adversarial", location="shared", requested="analytic",
                    effective="analytic", point_sites=0, readings=32, dependence=f"rho={r:g}",
                    rho_min=r, rho_max=r, rho_point_weighted=r)
        if r in (0., 1.):
            yield info, endpoint(point, np.log(p), 32, r, 1)
        else:
            yield info, repeated_results(point, np.log(p), ndtri(p), np.full(len(p), r), (32,), 1)[32]


def experiment(root, output):
    require(digest(PLAN) == PLAN_SHA256, "Screening protocol changed")
    output.mkdir(parents=True, exist_ok=True)
    records, steps, checks, groups = [], [], [], {}
    for suite in (archived(root), stress_cases(), constructed()):
        for info, (record, history, extra, aggregate) in suite:
            key = f"case-{len(records):03d}"
            records.append(dict(case=key, **info, **record))
            steps.extend(dict(case=key, **row) for row in history)
            checks.extend(dict(case=key, **row) for row in extra)
            groups[key] = aggregate
    for name, rows in zip(FILES[:3], [records, steps, checks], strict=True):
        pd.DataFrame(rows).to_csv(output / name, index=False, float_format="%.17g", lineterminator="\n")
    np.savez_compressed(output / "groups.npz", **groups)
    write_json(output / "receipt.json", dict(
        engine=version_record(MODES), sha256={name: digest(output / name) for name in FILES},
        plan_sha256=PLAN_SHA256, columns=GROUP_COLUMNS,
    ))


def check_adaptive(row):
    lo = -np.inf if np.isnan(row.first_low) else row.first_low
    args = tuple(np.array([x]) for x in (lo, row.first_high, row.second_high, row.rho, 0.))
    check = adaptive(args, 0, row.log_estimate)
    np.testing.assert_allclose(check["log_adaptive"], row.log_adaptive, rtol=1e-10, atol=1e-10)


def verify(output):
    """Recalculate grouped masses, convergence status and independent adaptive integrals."""
    receipt = json.loads((output / "receipt.json").read_text())
    require(receipt["plan_sha256"] == digest(PLAN) == PLAN_SHA256 and receipt["columns"] == list(GROUP_COLUMNS)
            and receipt["sha256"] == {name: digest(output / name) for name in FILES}, "Different plan or archives")
    table, history, test = [pd.read_csv(output / f) for f in FILES[:3]]
    require(table.context.value_counts().to_dict() == dict(archive=8, cluster=144, constructed=5)
            and table.case.is_unique and set(history.case) == set(table.case), "Missing test cases")
    archive = table.loc[table.context == "archive"]
    expected = {(name, mode) for name in SURVEYS
                for mode in (MODES[:1] if name in ("hudson-1991", "askja-1875") else MODES)}
    require(set(zip(archive.survey, archive.requested)) == expected, "Unexpected archive screens")
    cases = table[(table.context == "archive") & (table.readings == 2)]
    require(len(test) == 2*len(cases) and set(test.case) == set(cases.case), "Missing adaptive checks")
    with np.load(output / "groups.npz", allow_pickle=False) as groups:
        require(set(groups.files) == set(table.case), "Missing grouped probabilities")
        for row in table.itertuples():
            a = groups[row.case]
            require(a.shape == (97 if row.context == "constructed" else 256, len(GROUP_COLUMNS))
                    and np.isfinite(a).all() and (a >= 0.).all(), "Invalid grouped weights")
            for key, value in metrics(a).items():
                np.testing.assert_allclose(getattr(row, key), value, rtol=1e-11, atol=1e-14)
            steps = history.loc[history.case == row.case].to_dict("records")
            orders = [s["order"] for s in steps]
            require(orders == ([0] if not row.final_order else list(ORDERS[:len(steps)]))
                    and orders[-1] == row.final_order and not any(map(stable, steps[:-1])), "Invalid refinement")
            last = steps[-1]
            np.testing.assert_allclose(last["actual_loss"], row.actual_loss, rtol=1e-10, atol=1e-14)
            extra = test.loc[test.case == row.case]
            for detail in extra.itertuples():
                check_adaptive(detail)
            good = stable(last) and (extra.absolute_log_difference < 1.e-5).all()
            require(good == row.resolved, "Convergence status mismatch")
            for limit, label in ((EPS, row.nominal), (2*EPS, row.numerical)):
                change = last["mass_change"] if row.final_order else 0.
                resolved = good and abs(row.actual_loss - limit) > change
                expected = ("above" if row.actual_loss > limit else "below") if resolved else "unresolved"
                require(label == expected, "Incorrect threshold status")
    print(f"Verified {len(table)} screens and {len(test)} adaptive checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Archived 29-case checkout or input snapshot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if not args.root:
            parser.error("--root is required for a new experiment")
        experiment(args.root, args.output)
    verify(args.output)
