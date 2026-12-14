"""Cross-check low-dimensional event calculations with two independent probability brackets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr, ndtri

from src.empirical_isopach.core.earth import EarthDomain
from .calibration_blocks import load
from .calibration_design import LATITUDE, MODES
from .calibration_events import COUNTS, bivariate, components, pair_coordinates
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json
from .calibration_screen import SURVEYS, location_choices
from .calibration_selection import posterior, selection
from .enco_censored import components as box_components, event_box

BOX_TABLE = STUDY.parent / "enco-censored/bounded-surveys.csv"
RESULTS = STUDY / "screen/results.csv"
TINY = 1.e-12
RATIO = 1.005
SIZES = (1, *COUNTS)
PLAN = STUDY / "screen/CHECKS.md"
PINS = {
    PLAN: "813e06d64d734eef439a3aee8b4d8ca34a0d4c66220bbf6772b4aa5da6f0e90f",
    BOX_TABLE: "03ca3aa4d3d927fa4e00aed94c6b45a1dcf4feb9b6395573fbc22a1c97089a5c",
    RESULTS: "64e5acce80549aa2e5521e9eeede5edbaf886be9b588b6b4a9ff687ed4f3d206",
}


def archive_checks(root):
    records = json.loads((root / "data/datasets.json").read_text())["datasets"]
    original = pd.read_csv(BOX_TABLE)
    for row in sorted(records, key=lambda r: r["slug"]):
        name = row["slug"]
        if name not in SURVEYS:
            continue
        _, data, meta, _, _, _, report = load(root, row)
        latitude = meta["vent_lonlat"][1]
        domain = EarthDomain.wgs84(latitude)
        for requested in MODES:
            print(name, requested, flush=True)
            panel = components(data, latitude, requested)
            box = np.vstack(list(box_components(data, domain, panel.mode)))
            a, lo, hi = box[:, :3].T
            constant = .5*(~data.censored).sum()*np.log(2.*np.pi)
            np.testing.assert_allclose(a-constant, panel.point, atol=2e-8, rtol=2e-10)
            if data.censored.sum() == 1:
                p = panel.logp[:, 0]
            else:
                p = bivariate(pair_coordinates(panel), 128)
            floor, estimate, ceiling = [logsumexp(panel.point+x)-logsumexp(panel.point) for x in (lo, p, hi)]
            ref = original.loc[(original.slug == name) & (original["mode"] == panel.mode)]
            require(len(ref) == 1 and ref.input_sha256.iloc[0] == report["input_sha256"], "Wrong box reference")
            np.testing.assert_allclose([floor, ceiling], [ref.log_event_floor.iloc[0], ref.log_event_ceiling.iloc[0]],
                                       atol=1.e-8, rtol=1.e-10)
            bad = (p < lo-1.e-7) | (p > hi+1.e-7)
            require(np.isfinite(p).all() and floor-1.e-7 <= estimate <= ceiling+1.e-7, "Aggregate box failure")
            top, bottom = int(np.argmax(p-hi)), int(np.argmin(p-lo))
            yield dict(
                survey=name, requested=requested, effective=panel.mode, input_sha256=report["input_sha256"],
                components=len(p), log_floor=floor, log_estimate=estimate, log_ceiling=ceiling,
                worst_log_point_weight_difference=np.max(np.abs(a-constant-panel.point)),
                smallest_log_gap_above_floor=np.min(p-lo), smallest_log_gap_below_ceiling=np.min(hi-p),
                nearest_floor_component=bottom, nearest_floor_logp=p[bottom], nearest_floor_bound=lo[bottom],
                nearest_ceiling_component=top, nearest_ceiling_logp=p[top], nearest_ceiling_bound=hi[top],
                violations=int(bad.sum()),
            )


def cluster_box(limit, rho, size, block):
    """Work in standard deviations with each event shifted to an upper limit of zero."""
    floor = np.empty_like(limit)
    ceiling = np.empty_like(limit)
    require(len(limit) % block == 0, "Invalid covariance group size")
    for j in range(0, len(limit), block):
        s = slice(j, j+block)
        r = rho[j]
        require(np.all(rho[s] == r), "Different correlation within a covariance group")
        factor = np.linalg.cholesky((1.-r)*np.eye(size) + r*np.ones((size, size)))
        means = np.repeat(-limit[s, None], size, axis=1)
        box = event_box(means, factor, np.full(size, -np.inf), np.zeros(size))
        floor[s], ceiling[s] = np.exp(box.log_floor), np.exp(box.log_ceiling)
    return floor, ceiling


def monotone(limit, rho, point):
    """Left and right sums for the common normal integral, with explicit bounds for skipped mass."""
    require((rho >= 0.).all() and (rho < 1.).all(), "Expected nonnegative, nonsingular correlations")
    n = len(point)
    threshold = TINY/n
    active = np.flatnonzero(point >= threshold)
    edges = np.geomspace(TINY, 1., 1+int(np.ceil(-np.log(TINY)/np.log(RATIO))))
    left = np.diff(edges)
    z = ndtri(edges[:-1])
    lower, upper = np.zeros((n, len(SIZES))), np.ones((n, len(SIZES)))
    step = max(1, 524288 // len(left))
    for j in range(0, len(active), step):
        k = active[j:j+step]
        r = rho[k, None]
        p = ndtr((limit[k, None]-np.sqrt(r)*z) / np.sqrt(1.-r))
        for ix in range(len(SIZES)):
            # The upper bound on the first tiny interval is one. Zero is valid
            # for the omitted final right endpoint, including at rho=0.
            lower[k, ix] = p[:, 1:] @ left[:-1]
            upper[k, ix] = p @ left + TINY
            if ix < len(SIZES)-1:
                p *= p
    # The final endpoint has mass zero when rho>0. Use the tighter exact
    # constant integral for independent events, to test that limiting case.
    independent = active[rho[active] == 0.]
    lower[independent] = upper[independent] = ndtr(limit[independent, None])**np.array(SIZES)
    return lower, upper, n-len(active)


def loss(point, selected, floor, ceiling):
    require(np.all(floor <= ceiling + 1.e-12), "Event bounds inverted")
    lo, hi = point*floor, point*ceiling
    inside_lo, inside_hi = lo[selected].sum(), hi[selected].sum()
    outside_lo, outside_hi = lo[~selected].sum(), hi[~selected].sum()
    return outside_lo/(outside_lo+inside_hi), outside_hi/(outside_hi+inside_lo)


def cluster_checks():
    baseline = pd.read_csv(RESULTS)
    trials, _, _ = read(STUDY / "synthetic/inputs.npz")
    for name, _, seed, arm, data in trials:
        if seed != 72437 or arm != "inspected":
            continue
        for info, subset in location_choices(data):
            location = info["location"]
            print(name, location, flush=True)
            panel = components(subset, LATITUDE, MODES[0])
            point, _ = posterior(panel.point)
            a, r = panel.upper[:, 0], panel.correlation
            lower, upper, skipped = monotone(a, r, point)
            for j, size in enumerate(SIZES):
                ref = baseline.loc[(baseline.survey == name) & (baseline.location == location)
                                   & (baseline.dependence == "conditional") & (baseline.readings == size)]
                rule = selection(panel.point, panel.logp, size)
                require(len(ref) == 1 and int(rule.screen.sum()) == ref.screen_selected.iloc[0]
                        and info["bounded_ids"] == ref.bounded_ids.iloc[0], "Different cluster setup")
                floor, ceiling = cluster_box(a, r, size, panel.group_size)
                low, high = loss(point, rule.screen, lower[:, j], upper[:, j])
                box_low, box_high = loss(point, rule.screen, floor, ceiling)
                actual = ref.actual_loss.iloc[0]
                require(max(low, box_low)-1.e-12 <= actual <= min(high, box_high)+1.e-12, "Cluster loss mismatch")
                yield dict(case=ref.case.iloc[0], survey=name, location=location, readings=size,
                           actual_loss=actual, integral_lower=low, integral_upper=high, trivial_bounds=skipped,
                           box_lower=box_low, box_upper=box_high)


def check_summaries(output, save=False):
    """Replay threshold counts and compare both bracket sets against the original results."""
    paths = [output / name for name in ("component-checks.csv", "loss-brackets.csv")]
    table, clusters = (pd.read_csv(path) for path in paths)
    expected = {(survey, mode) for survey in SURVEYS for mode in MODES}
    require(set(zip(table.survey, table.requested, strict=True)) == expected and len(table) == len(expected)
            and (table.components == 225792).all() and (table.violations == 0).all(),
            "Incorrect component audit")
    archived = pd.read_csv(BOX_TABLE)
    for row in table.itertuples():
        [ref] = archived.loc[(archived.slug == row.survey) & (archived["mode"] == row.effective)].itertuples()
        require(row.input_sha256 == ref.input_sha256 and row.log_floor-1.e-7 <= row.log_estimate <= row.log_ceiling+1.e-7
                and min(row.smallest_log_gap_above_floor, row.smallest_log_gap_below_ceiling) >= -1.e-7,
                "Unresolved probability discrepancy")
        np.testing.assert_allclose([row.log_floor, row.log_ceiling], [ref.log_event_floor, ref.log_event_ceiling],
                                   atol=1.e-8, rtol=1.e-10)
        np.testing.assert_allclose(
            [row.nearest_floor_logp-row.nearest_floor_bound, row.nearest_ceiling_bound-row.nearest_ceiling_logp],
            [row.smallest_log_gap_above_floor, row.smallest_log_gap_below_ceiling], atol=1.e-9, rtol=1.e-11,
        )
    reference = pd.read_csv(RESULTS)
    ref = reference.loc[(reference.context == "cluster") & (reference.dependence == "conditional")]
    require(len(ref) == len(clusters) == 48, "Different cluster test")
    paired = clusters.merge(ref, on=["case", "survey", "location", "readings"], how="inner",
                            validate="one_to_one", suffixes=("", "_ref"))
    require(len(paired) == len(ref), "Wrong cluster comparisons")
    np.testing.assert_allclose(paired.actual_loss, paired.actual_loss_ref, rtol=1.e-10)
    counts = {}
    for key in ("integral", "box"):
        lo, hi = paired[f"{key}_lower"], paired[f"{key}_upper"]
        require(((lo-1.e-12 <= paired.actual_loss) & (paired.actual_loss <= hi+1.e-12)).all(),
                "Cluster point estimate outside numerical brackets")
        for ppm in (10, 20):
            above, below = int((lo > ppm*1.e-6).sum()), int((hi < ppm*1.e-6).sum())
            counts[f"{key}_{ppm}ppm"] = dict(above=above, below=below, unresolved=len(lo)-above-below)
    files = {path.name: digest(path) for path in [*PINS, *paths]}
    content = dict(counts=counts, files=files, component_checks=int(table.components.sum()))
    receipt = output / "brackets.json"
    if save:
        write_json(receipt, content)
    require(content == json.loads(receipt.read_text()), "Different bracket comparisons")
    print("Verified", content["component_checks"], "components and", len(clusters), "cluster estimates")


def run(root, output, archive_only=False):
    output.mkdir(parents=True, exist_ok=True)
    a = pd.DataFrame(archive_checks(root))
    a.to_csv(output / "component-checks.csv", index=False, float_format="%.17g", lineterminator="\n")
    require(len(a) == 12 and a.violations.sum() == 0, "Investigate component bounds")
    if archive_only:
        return
    b = pd.DataFrame(cluster_checks())
    require(len(b) == 48, "Missing cluster bracket")
    b.to_csv(output / "loss-brackets.csv", index=False, float_format="%.14g", lineterminator="\n")
    check_summaries(output, save=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    require(all(digest(p) == expected for p, expected in PINS.items()), "Different bracket protocol or input")
    if args.root:
        run(args.root, args.output, args.archive_only)
    else:
        check_summaries(args.output, save=args.summarize)
