"""Geographically withheld Pollena profiles. Run with --write or --verify."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.special import ndtri

from benchmarks.mediterranean_airfall import ROOT, PROJECT, VENT, build
from benchmarks.pollena_fields import Draws, combine, cumulative, net, phases, score
from benchmarks.wrapped_angular.enco_pollena_components import source_table
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, Continuation
from src.empirical_isopach.models.wrapped_angular.regional import Posterior


OUT = ROOT / "comparisons/phase-fields/pollena"
FOLDS = (5, 14, 31, 32, 37, 94, 98, 101, 108, 115, 121, 162, 307, 312, 315)
PANELS = ("main", "ash", "sector", "pairs")
KEYS = ["panel", "model", "assignment", "target"]
METRICS = ["crps", "absolute", "error", "covered"]
RUNS = (((472, 13), (2024, 14)), ((1472, 15), (3024, 16)))


def positions(table):
    """Freeze the geography independently of values and erosion status."""
    sites = table.sort_values("source_id").copy()
    p = sites[["utm33n_e_m", "utm33n_n_m"]].to_numpy(float)
    _, label = connected_components(cdist(p, p) <= 1000.)
    sites["block"] = sites.source_id.groupby(label).transform("min")
    sites["x"], sites["y"] = ((p - PROJECT.transform(*VENT, direction="INVERSE"))/1000.).T
    sites["radius"] = np.hypot(sites.x, sites.y)
    sites["bearing"] = np.degrees(np.arctan2(sites.x, sites.y)) % 360.
    sites["near"] = sites.radius < 13.
    sites["paired"] = sites.group == "complete"
    return sites


def survey():
    for path, content in build().items():
        if path.read_bytes() != content:
            raise ValueError(f"Changed primary evidence at {path}")
    table, data, latitude = source_table(ROOT)
    if latitude != VENT[1] or np.any(data.log_sd) or set(data.row_ids) != set(table.fitting_row):
        raise ValueError("Recheck vent, measurement uncertainty and wrapped row mapping")
    sites = positions(table)
    pairs = sites[sites.paired]
    if (tuple(sorted(pairs.block.unique())) != FOLDS or sum(pairs.block == 94) != 23 or
            tuple(pairs.source_id[pairs.near]) != (37, 108, 115, 116, 117, 121, 312, 315)):
        raise ValueError("Changed geographic support")
    return sites, data, latitude


def xy(sites):
    return sites[["x", "y"]].to_numpy()


def support(sites):
    records = []
    for block in FOLDS:
        target = sites[(sites.block == block) & sites.paired]
        paired = sites[(sites.block != block) & sites.paired]
        distance = cdist(xy(target), xy(paired)).min(axis=1)
        gap = target.bearing.to_numpy()[:, None] - paired.bearing.to_numpy()
        angle = np.min(np.abs((gap + 180.) % 360. - 180.), axis=1)
        inside = Delaunay(xy(paired)).find_simplex(xy(target)) >= 0
        for i, row in enumerate(target.itertuples()):
            records.append(dict(block=block, source_id=row.source_id, paired_train=len(paired),
                                near_train=sum(paired.near), all_train=sum(sites.block != block),
                                nearest_km=distance[i], nearest_angle_deg=angle[i],
                                inside_hull=int(inside[i]), beyond=int(row.radius > paired.radius.max())))
    return pd.DataFrame(records)


def observations(train, panel):
    """Only the displayed data enter the likelihood, never the two hidden fields."""
    if panel not in PANELS:
        raise ValueError(panel)
    if not train.paired.all():
        raise ValueError("Mask only known pairs")
    mask = train.near.to_numpy()
    unit = np.zeros(len(train), dtype=int)
    if panel == "pairs":
        return (np.log(train.total_cm.to_numpy(float)), unit,
                np.log(train.main_cm.to_numpy(float)/train.ash_cm.to_numpy(float)))
    if panel == "sector":
        unit[mask] = np.where(train.bearing.to_numpy()[mask] < 60., 1, -1)
    else:
        unit[mask] = 1 if panel == "main" else -1
    shown = np.empty(len(train))
    for kind, column in [(0, "total_cm"), (1, "main_cm"), (-1, "ash_cm")]:
        shown[unit == kind] = train.loc[unit == kind, column].to_numpy(float)
    return np.log(shown), unit, None


def wrapped(train, target, data, latitude):
    """Use the public fit's regional posterior. No target measurements go to the fit."""
    known = data.subset(np.isin(data.row_ids, train.fitting_row))
    index = {r: i for i, r in enumerate(data.row_ids)}
    wanted = [index[r] for r in target.fitting_row]
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(DEFAULT_CONTINUATION, known.xy, axis, known.xy)
    with using_numerics("accelerated"):
        fit = Posterior.fit(known, latitude, continuation=geometry)
        return fit.distribution(data.xy[wanted], True, data.log_sd[wanted])


def sample_mixture(mixture, seed, power):
    uniforms = net(seed, power, 2)
    index = np.searchsorted(np.cumsum(mixture.weights), uniforms[:, 0])
    values = mixture.means[index] + np.sqrt(mixture.variances[index])*ndtri(uniforms[:, 1:])
    return Draws(values, None, np.full(len(index), 1./len(index)))


def forecasts(train, target, panel, seed, power, mixture=None):
    x = np.vstack([xy(train), xy(target)])
    if panel not in PANELS:
        y = np.log(train.total_cm.to_numpy(float))
        yield "cumulative", "none", cumulative(x, y, np.zeros(len(y), bool), seed, power), None
        if mixture is not None:
            yield "wrapped", "none", sample_mixture(mixture, seed, power), None
        if panel == "reported":
            return
        unit, ratio = np.zeros(len(y), dtype=int), None
    else:
        y, unit, ratio = observations(train, panel)
    if np.any(unit):
        for model in ("point", "threshold"):
            bound = (unit != 0) & (model == "threshold")
            yield model, "none", cumulative(x, y, bound, seed, power), None
    for law in ("fractions", "joint"):
        for scale in (1., .5):
            ash, main = [phases(x, law, sign, scale, y, unit, ratio, seed, power) for sign in (-1, 1)]
            if scale == 1. and panel in PANELS:
                yield law, "ash", ash, 1.
                yield law, "main", main, 0.
            combined, prob = combine(ash, main)
            # An apparently good combined efficiency could hide a failed branch.
            yield law, "mixture" if scale == 1. else "tight", combined, prob


def experiment(args):
    sites, data, latitude, block, panels, stage = args
    outside = sites[sites.block != block]
    paired = outside[outside.paired]
    target = sites[(sites.block == block) & sites.paired]
    total = np.log(target.total_cm.to_numpy(float))
    ratio = np.log(target.main_cm.to_numpy(float)/target.ash_cm.to_numpy(float))
    rows = []
    for panel in panels:
        train = {"omit": paired[~paired.near], "reported": outside}.get(panel, paired)
        mixture = wrapped(train, target, data, latitude) if panel in ("reported", "sums") else None
        for seed, power in RUNS[stage]:
            for model, assignment, draws, prob in forecasts(train, target, panel, seed, power, mixture):
                for key, sample, observed in (("total", draws.total, total), ("ratio", draws.ratio, ratio)):
                    if sample is None:
                        continue
                    for i, source in enumerate(target.source_id):
                        rows.append(dict(panel=panel, model=model, assignment=assignment,
                                         target=key, block=block, source_id=source, power=power,
                                         efficiency=draws.efficiency, prob_ash=prob,
                                         **score(sample[:, i], draws.weight, observed[i])))
    return pd.DataFrame(rows)


def check(rows, stage):
    """Return both per-target and group-average precision checks, without dropping failures."""
    if (not np.isfinite(rows[METRICS + ["efficiency", "low", "median", "high"]]).all().all()
            or not np.isfinite(rows.loc[rows.assignment != "none", "prob_ash"]).all()):
        raise ArithmeticError("Non-finite entry before aggregation")
    index = KEYS + ["block", "source_id"]
    first, second = (rows[rows.power == power].set_index(index).sort_index() for _, power in RUNS[stage])
    if not first.index.is_unique or not first.index.equals(second.index):
        raise ValueError("Missing predictions")
    delta = second.crps - first.crps
    by_block = delta.groupby(KEYS + ["block"]).mean()
    tests = pd.DataFrame(dict(power=RUNS[stage][1][1],
                              efficiency=rows.groupby(KEYS).efficiency.min(),
                              worst_delta=delta.abs().groupby(KEYS).max(),
                              mean_delta=by_block.groupby(KEYS).mean().abs(),
                              n=delta.groupby(KEYS).size(),
                              blocks=by_block.groupby(KEYS).size()))
    if (not (tests.n == 37).all() or not (tests.blocks == 15).all() or
            not np.isfinite(tests.to_numpy()).all()):
        raise ArithmeticError("Incomplete comparison")
    tests["passed"] = ((tests.efficiency >= .01) & (tests.worst_delta <= .05)
                       & (tests.mean_delta <= .01))
    return second.reset_index(), tests.reset_index()


def summaries(results):
    blocks = results.groupby(KEYS + ["block"])[METRICS].mean()
    average = blocks.groupby(KEYS).mean()
    n = len(FOLDS)
    average["section_crps"] = results.groupby(KEYS).crps.mean()
    average["min_delete"] = (n*average.crps-blocks.crps.groupby(KEYS).max())/(n-1)
    average["max_delete"] = (n*average.crps-blocks.crps.groupby(KEYS).min())/(n-1)
    avg = average.reset_index()
    for panel in ("sums", "omit", "pairs"):
        part = avg[(avg.panel == panel) & (avg.model == "fractions") & (avg.target == "total")]
        ref = "sums" if panel == "pairs" else panel
        value = average.loc[(ref, "cumulative", "none", "total"), "crps"]
        if not len(part) or max(abs(part.crps-value)) > .01:
            raise ArithmeticError("Failure of Gaussian total identity")
    return avg


def contrasts(results):
    """Subtract each comparator from the joint law on the same withheld sections."""
    totals = results[results.target == "total"]
    scores = totals.pivot(index=["block", "source_id"], columns=KEYS[:3], values="crps")
    coverage = totals.groupby(KEYS[:3]+["block"]).covered.mean().groupby(KEYS[:3]).mean()
    rows = []
    for panel in PANELS[:3]:
        for assignment in ("mixture", "ash", "main", "tight"):
            candidate = (panel, "joint", assignment)
            for ref in ((panel, "fractions", assignment), (panel, "threshold", "none"),
                        (panel, "point", "none"), ("omit", "cumulative", "none")):
                delta = scores[candidate]-scores[ref]
                grouped = delta.groupby(level="block").mean()
                delete = (grouped.sum()-grouped)/(len(grouped)-1)
                rows.append(dict(panel=panel, assignment=assignment,
                                 reference="omit" if ref[0] == "omit" else ref[1],
                                 equal_blocks=grouped.mean(), equal_sites=delta.mean(),
                                 min_delete=delete.min(), max_delete=delete.max(),
                                 wins=int((grouped < 0.).sum()),
                                 coverage_change=coverage[candidate]-coverage[ref]))
    return pd.DataFrame(rows)


def run(jobs):
    sites, data, latitude = survey()
    panels = (*PANELS, "sums", "omit", "reported")
    diagnostics = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for stage in range(2):
            args = [(sites, data, latitude, block, panels, stage) for block in FOLDS]
            fine, tests = check(pd.concat(pool.map(experiment, args), ignore_index=True), stage)
            if stage == 0:
                results = fine
            else:
                results = pd.concat([results[~results.panel.isin(panels)], fine], ignore_index=True)
            diagnostics.append(tests)
            panels = tuple(tests.loc[~tests.passed, "panel"].unique())
            if not panels:
                break
    diagnostics = pd.concat(diagnostics, ignore_index=True)
    if len(results) != 37*91 or results.duplicated(KEYS+["source_id"]).any():
        raise ValueError(f"Review the forecast roster ({len(results)} predictions)")
    results = results.sort_values(KEYS + ["block", "source_id"])
    return {"sites": sites[["source_id", "workbook_row", "fitting_row", "block", "paired",
                            "group", "erosion_flag", "x", "y", "radius", "bearing", "near"]],
            "support": support(sites), "scores": results, "precision": diagnostics,
            "average": summaries(results), "contrasts": contrasts(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    tables = run(args.jobs)
    for name, frame in tables.items():
        path = args.output / (name+".csv")
        csv = frame.to_csv(index=False, float_format="%.8f", lineterminator="\n")
        if args.write:
            path.write_text(csv, encoding="utf-8")
        else:
            expected = pd.read_csv(path, keep_default_na=False)
            pd.testing.assert_frame_equal(expected, pd.read_csv(StringIO(csv), keep_default_na=False),
                                          atol=2e-7, rtol=0.)
    checks = tables["precision"].drop_duplicates(KEYS, keep="last")
    print(f"{len(tables['scores'])} scores, {len(checks)} comparisons, "
          f"{sum(~checks.passed)} unresolved")


if __name__ == "__main__":
    main()
