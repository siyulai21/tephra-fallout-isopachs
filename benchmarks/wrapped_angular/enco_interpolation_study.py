"""Compare perturbed-vertex and cellwise ceilings under the registered Enco law."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from .enco_censored import CANDIDATES, CROSSWIND_POLAR
from .enco_envelope import mesh
from .enco_filters import STUDIES
from .enco_interpolation import PASSES, TOL, vertex_subset, vertices, weights
from .enco_moments import ORDERS, thresholds
from .enco_rearrangement import STEPS, aggregate
from .enco_rearrangement_study import DIGEST, SLUG, fingerprint, frozen, full_comparisons
from .enco_tail import archived, cases
from .enco_tilt import grouped


PRIOR = STUDIES / "enco-rearrangement"
HASH = "0bb517dab43180a6ffa8d19486e4aa5481fdcf493cf9ffea286dd2cd4bd8cf56"


def version():
    """Protect intermediate results from changed computational inputs."""
    folder = Path(__file__).resolve().parent
    paths = [folder/"enco_interpolation.py", Path(__file__), STUDIES/"enco-interpolation/design.md",
             PRIOR/"comparison.csv", STUDIES/"enco-tilt/bounds.csv"]
    return sha256(fingerprint().encode()+b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def controls():
    path = PRIOR/"comparison.csv"
    if sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("The registered previous probability comparison changed")
    summary = pd.read_csv(path)
    orders = pd.read_csv(PRIOR/"orders.csv")
    expectation = pd.read_csv(STUDIES/"enco-envelope/ceilings.csv")
    lower = pd.read_csv(STUDIES/"enco-tilt/bounds.csv")
    expectation = expectation[expectation.slug == SLUG]
    lower = lower[lower.slug == SLUG]
    for frame, n in ((summary, 32), (orders, 112), (expectation, 4), (lower, 4)):
        if (len(frame) != n or set(frame.input_sha256) != {DIGEST} or set(frame.slug) != {SLUG}
                or ("components" in frame and set(frame.components) != {225792})):
            raise ValueError("Missing control or different historical edition")
    return summary, orders, expectation, lower


def evaluate(data, domain, mode, level, subdivisions, strips):
    """Supply vertex masses and perturbed basis rows to the existing aggregation."""
    if data.censored.any() or mode not in CANDIDATES or (subdivisions, strips) not in PASSES:
        raise ValueError("Require the registered point data and integration rule")
    law = Continuation.from_training(mode, data.xy, domain.axis_scale)
    grid = mesh(domain, law.inner_radius_km, level)
    nested = subdivisions == PASSES[1][0]
    checks = dict(mass_error=0., transport_excess=[], basis_excess=[])

    def stream():
        previous = None
        for group in grouped(data, domain, law):
            if previous is None or previous[0] != group.design[0]:
                base, _, mass_error, excess = weights(grid, group.design[0], law, subdivisions, check_nested=nested)
                checks["mass_error"] = max(checks["mass_error"], mass_error)
                checks["transport_excess"].append(excess)
            if previous != group.design:
                fine = vertices(grid, group.design, law, strips)
                if nested:
                    coarse = vertices(grid, group.design, law, PASSES[0][1])
                    checks["basis_excess"].append(vertex_subset(coarse, fine))
                c, d, _ = fine
                previous = group.design
            yield group, base, c, d

    result = aggregate(stream(), thresholds(domain), len(grid.area))
    n = grid.count*len(grid.edges)
    if (result["components"] != 225792 or result["cells"] != 512*4**level
            or n != (544, 2112)[level] or len(checks["transport_excess"]) != 4
            or (nested and len(checks["basis_excess"]) != 16)):
        raise ArithmeticError("Incomplete historical component sequence or vertex mesh")
    return dict(**result, vertices=n, area_km2=grid.area.sum(), mass_error=checks["mass_error"],
                transport_excess=max(checks["transport_excess"]) if nested else np.nan,
                basis_excess=max(checks["basis_excess"]) if nested else np.nan)


def compare(data, mode, level, subdivisions, strips, reference):
    earlier, baseline, expectation, lower = reference
    prior = earlier[(earlier["mode"] == mode) & (earlier.level == level)]
    old = baseline[(baseline["mode"] == mode) & (baseline.level == level)].sort_values(["order", "threshold_km3"])
    previous = expectation[(expectation["mode"] == mode) & (expectation.level == level)].upper_km3.item()
    floor = lower[lower["mode"] == mode].best_floor_km3.max()*(1.-1.e-11)
    t = data["levels"]
    np.testing.assert_allclose(old.threshold_km3, np.tile(t, len(ORDERS)), rtol=1.e-12)
    np.testing.assert_array_equal(old.order, np.repeat(ORDERS, len(t)))
    key = dict(slug=SLUG, input_sha256=DIGEST, mode=mode, level=level, cells=data["cells"],
               vertices=data["vertices"], components=data["components"], steps=subdivisions, strips=strips)
    rows = []
    for i, order in enumerate(ORDERS):
        for j, value in enumerate(t):
            control = old.iloc[i*len(t)+j]
            raw = data["raw"][i, j]
            clipped = data["clipped"][i, j]
            rows.append(dict(**key, order=order, threshold_km3=value, log_global_ratio=raw,
                             log_component_ratio=clipped, global_log_change=raw-control.log_global_ratio,
                             component_log_change=clipped-control.log_component_ratio))
    upper = np.exp(data["raw"][0]+np.log(t))
    np.testing.assert_allclose(upper, upper[0], rtol=1.e-11)
    if upper[0] < floor or max(data["mass_error"], data["transport_excess"], data["basis_excess"]) > TOL:
        raise ArithmeticError("Incompatible bounds or geometric controls")
    totals = dict(**key, area_km2=data["area_km2"], mass_error=data["mass_error"],
                  transport_excess=data["transport_excess"], basis_excess=data["basis_excess"],
                  lower_km3=floor, upper_km3=upper[0], previous_upper_km3=previous)
    probabilities = []
    for row in full_comparisons(data, mode, level):
        matched = prior[(prior.step == row["step"])
                        & np.isclose(prior.threshold_km3, row["threshold_km3"], rtol=1.e-12, atol=0.)]
        if len(matched) != 1:
            raise ValueError("Missing previous probability comparison")
        old_row = matched.iloc[0]
        np.testing.assert_allclose(row["probability_lower"], old_row.probability_lower, rtol=1.e-11)
        probabilities.append(dict(**row, steps=subdivisions, strips=strips, vertices=data["vertices"],
                                  previous_moment=old_row.moment_upper, previous_combined=old_row.combined_upper,
                                  moment_log_change=np.log(row["moment_upper"]/old_row.moment_upper),
                                  combined_log_change=row["log_combined_upper"]-old_row.log_combined_upper))
    return totals, rows, probabilities


def decisions(comparisons):
    """Strongest valid aggregate controls across all meshes, for each law separately."""
    lower = frozen("lower")
    if not (lower.sectors == 32).all() or len(lower) != 12:
        raise ValueError("Missing 32-sector occurrence floors")
    rows = []
    for r in lower.itertuples(index=False):
        floor = r.lower_probability*(1.-1.e-13)
        if r.mode == CROSSWIND_POLAR:
            ceiling, winner = 1., "unit"
        else:
            x = comparisons[(comparisons["mode"] == r.mode)
                            & np.isclose(comparisons.threshold_km3, r.threshold_km3, atol=0., rtol=1.e-12)]
            if len(x) != 8:
                raise ValueError("An integration or score rule is missing")
            # Previously serialized receipts include rounding to 15 significant figures.
            earlier = min(1., min(x.previous_moment.min(), x.previous_combined.min())*(1.+1.e-13))
            k = x.combined_upper.idxmin()
            run = x.loc[k]
            ceiling = min(earlier, run.combined_upper)
            winner = ("earlier" if ceiling == earlier else
                      f"vertices-{int(run.vertices)}-steps-{int(run.steps)}-scores-{run.step:g}")
        if floor > ceiling:
            raise ArithmeticError("Upper probability below the established occurrence floor")
        verdict = "above" if floor > .025 else "at most" if ceiling <= .025 else "unresolved"
        rows.append(dict(slug=SLUG, input_sha256=DIGEST, mode=r.mode, threshold_km3=r.threshold_km3,
                         lower=floor, upper=ceiling, upper_source=winner, percentile_975=verdict))
    result = pd.DataFrame(rows)
    order = []
    for threshold, by_mode in result.groupby("threshold_km3"):
        for a in by_mode.itertuples():
            for b in by_mode.itertuples():
                if a.mode != b.mode:
                    order.append(dict(threshold_km3=threshold, first=a.mode, second=b.mode,
                                      lower_minus_upper=a.lower-b.upper, established_larger=a.lower > b.upper))
    return result, pd.DataFrame(order)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    folder = args.output/"parts"
    folder.mkdir(parents=True, exist_ok=True)
    record = cases(args.root)[SLUG]
    data, meta = audited_data(record["path"])
    _, domain, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != DIGEST or report["input_sha256"] != DIGEST
            or meta["vent_lonlat"] != report["vent_lonlat"] or data.censored.any()
            or data.reported_minimum.sum() != 1 or len(data.xy) != 42):
        raise ValueError("Require original Enco observations and vent")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    reference = controls()
    code = version()
    totals, orders, probabilities = [], [], []
    for mode in CANDIDATES:
        for level in (0, 1):
            for subdivision, radial in PASSES:
                base = f"{mode}-{level}-{subdivision}-{radial}"
                path = folder/(base+".npz")
                if args.resume and path.is_file():
                    with np.load(path, allow_pickle=False) as saved:
                        if (str(saved["version"]) != code or str(saved["digest"]) != DIGEST
                                or str(saved["trial"]) != base or not np.array_equal(saved["scores"], STEPS)):
                            raise ValueError("Changed computational sources or study parameters")
                        res = {k: v.item() if v.ndim == 0 else v for k, v in saved.items()}
                else:
                    start = process_time()
                    res = evaluate(data, domain, mode, level, subdivision, radial)
                    print(base, "CPU s", process_time()-start, flush=True)
                    temp = path.with_suffix(".partial.npz")
                    np.savez(temp, version=code, trial=base, digest=DIGEST, scores=STEPS, **res)
                    temp.replace(path)
                item, q, p = compare(res, mode, level, subdivision, radial, reference)
                totals.append(item)
                orders.extend(q)
                probabilities.extend(p)
                print(base, "upper", item["upper_km3"], "fine score upper", np.exp(res["mixed"][1]), flush=True)
    trial = pd.DataFrame(probabilities)
    summary, order = decisions(trial)
    for name, frame in (("expectations", pd.DataFrame(totals)), ("orders", pd.DataFrame(orders)),
                        ("comparison", trial), ("decisions", summary), ("ordering", order)):
        frame.to_csv(args.output/(name+".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
