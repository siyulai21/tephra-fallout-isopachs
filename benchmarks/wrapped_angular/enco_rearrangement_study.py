"""Registered whole-disk rearrangement comparison for the 29-survey Enco edition."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from .enco_censored import CANDIDATES, CROSSWIND_POLAR
from .enco_filters import POPULATIONS, STUDIES, restrict
from .enco_moments import ORDERS, thresholds
from .enco_rearrangement import STEPS, envelope
from .enco_tail import archived, cases


SLUG = "mocho-enco"
DIGEST = "57d3bf731a7a881109fd04a0f81baf782ba8d7a2ff51bbe83cbccb267c7fddac"
HISTORY = STUDIES / "enco-moments"


def fingerprint():
    """Restrict checkpoint reuse to the same calculation and registered protocol."""
    directory = Path(__file__).resolve().parent
    source = [directory / (name+".py") for name in (
        "enco_rearrangement", "enco_rearrangement_study", "enco_moments",
        "enco_envelope", "enco_tilt", "sector_probability")]
    model = directory.parents[1] / "src/empirical_isopach"
    source.extend((model / "models/wrapped_angular/geometry.py", model / "core/earth.py",
                   STUDIES / "enco-rearrangement/design.md"))
    return sha256(b"".join(sha256(x.read_bytes()).digest() for x in source)).hexdigest()


def frozen(filename):
    table = pd.read_csv(HISTORY / (filename+".csv"))
    part = table[table.slug == SLUG]
    if set(part.input_sha256) != {DIGEST} or set(part.components) != {225792}:
        raise ValueError("Survey or prior differs from the registered comparison")
    return part


def verify_controls(result, mode, level, domain):
    """Return fresh order receipts only after comparison to the earlier independently summed tables."""
    if result["components"] != 225792 or result["cells"] != 512*4**level:
        raise ValueError("Changed component count or mesh")
    t = thresholds(domain)
    np.testing.assert_array_equal(result["levels"], t)
    index = ["mode", "level"]
    old = frozen("orders").set_index(index).sort_index().loc[(mode, level)]
    previous = frozen("comparison").set_index(index).sort_index().loc[(mode, level)]
    old = old.sort_values(["order", "threshold_km3"])
    previous = previous.sort_values("threshold_km3")
    if (set(old.cells) != {result["cells"]} or len(old) != len(t)*len(ORDERS)
            or len(previous) != len(t) or set(previous.cells) != {result["cells"]}):
        raise ValueError("Missing order or mesh")
    np.testing.assert_allclose(previous.threshold_km3, t, rtol=1.e-12)
    np.testing.assert_allclose(old.threshold_km3, np.tile(t, len(ORDERS)), rtol=1.e-12)
    np.testing.assert_array_equal(old.order, np.repeat(ORDERS, len(t)))
    np.testing.assert_allclose(result["raw"].ravel(), old.log_global_ratio, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(result["clipped"].ravel(), old.log_component_ratio, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(result["best"], previous.log_upper, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(np.exp(np.minimum(0., result["raw"][0])), previous.global_first, rtol=1.e-9)
    np.testing.assert_allclose(np.exp(result["clipped"][0]), previous.component_first, rtol=1.e-9)
    rows = []
    for i, order in enumerate(ORDERS):
        for j, value in enumerate(t):
            earlier = old.iloc[i*len(t)+j]
            raw, clipped = result["raw"][i, j], result["clipped"][i, j]
            rows.append(dict(slug=SLUG, input_sha256=DIGEST, mode=mode, level=level, cells=result["cells"],
                             threshold_km3=value, order=order, log_global_ratio=raw, log_component_ratio=clipped,
                             global_log_difference=raw-earlier.log_global_ratio,
                             component_log_difference=clipped-earlier.log_component_ratio))
    return rows


def full_comparisons(result, mode, level):
    """Compare both score spacings without confusing the secant with an occurrence floor."""
    floors = frozen("lower").set_index("mode").loc[mode].sort_values("threshold_km3")
    np.testing.assert_allclose(floors.threshold_km3, result["levels"], rtol=1.e-12)
    rows = []
    for k, step in enumerate(STEPS):
        for j, value in enumerate(result["levels"]):
            lower = floors.lower_probability.iloc[j]*(1.-1.e-13)
            line, chord = result["lines"][k, j], result["chords"][k, j]
            combined = result["mixed"][k, j]
            if np.log(lower) > combined+1.e-9 or chord > line+1.e-9:
                raise ArithmeticError("Inconsistent occurrence or implicit bounds")
            rows.append(dict(
                slug=SLUG, input_sha256=DIGEST, mode=mode, level=level, step=step,
                cells=result["cells"], components=result["components"], threshold_km3=value,
                probability_lower=lower, moment_upper=np.exp(result["best"][j]),
                global_first=np.exp(min(0., result["raw"][0, j])),
                component_first=np.exp(result["clipped"][0, j]),
                log_implicit_secant=chord, log_implicit_tangent=line, log_implicit_gap=line-chord,
                unresolved_components=result["unresolved_count"][k, j],
                unresolved_log_contribution_upper=result["unresolved_log_upper"][k, j],
                moment_better_components=result["moment_improves_count"][k, j],
                log_combined_upper=combined, combined_upper=np.exp(combined),
                log_improvement=result["best"][j]-combined))
    return rows


def restrictions(filters, full):
    """Conservative implications for one population and model at a time."""
    if (set(filters.input_sha256) != {DIGEST} or set(filters.slug) != {SLUG}
            or set(filters["mode"]) != {CROSSWIND_POLAR, *CANDIDATES} or len(filters) != 3):
        raise ValueError("Require all filter receipts for the same Enco edition")
    filters = filters.set_index("mode")
    selected = full[(full.level == 1) & (full.step == .25)]
    rows = []
    for mode in (CROSSWIND_POLAR, *CANDIDATES):
        old = frozen("lower").set_index("mode").loc[mode].sort_values("threshold_km3")
        if mode == CROSSWIND_POLAR:
            upper = np.ones(len(old))
        else:
            bounds = selected[selected["mode"] == mode].sort_values("threshold_km3")
            np.testing.assert_allclose(bounds.threshold_km3, old.threshold_km3, rtol=1.e-12)
            upper = bounds.combined_upper.to_numpy()
        first = filters.loc[mode, "first_lost_mass"]
        both = filters.loc[mode, "cumulative_lost_mass"]
        for pop, missing in zip(POPULATIONS, (0., first, both), strict=True):
            for i, item in enumerate(old.itertuples(index=False)):
                lower = item.lower_probability*(1.-1.e-13)
                a, b = restrict(lower, upper[i], missing)
                rows.append(dict(slug=SLUG, input_sha256=DIGEST, mode=mode, population=pop,
                                 omitted_mass=missing, threshold_km3=item.threshold_km3,
                                 lower_probability=a, upper_probability=b,
                                 percentile_975=("above" if a > .025 else
                                                 "at most" if b <= .025 else "unresolved")))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse complete mode and mesh parts in this run")
    args = parser.parse_args()
    target = args.output / "parts"
    target.mkdir(parents=True, exist_ok=True)
    filters = pd.read_csv(args.output / "filters.csv",
                          converters=dict(first_lost_mass=float, cumulative_lost_mass=float))
    record = cases(args.root)[SLUG]
    data, meta = audited_data(record["path"])
    _, domain, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != DIGEST or report["input_sha256"] != DIGEST
            or meta["vent_lonlat"] != report["vent_lonlat"] or data.censored.any()
            or data.reported_minimum.sum() != 1 or len(data.xy) != 42):
        raise ValueError("Require original Enco observations and vent")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    comparisons, controls = [], []
    version = fingerprint()
    for mode in CANDIDATES:
        for level in (0, 1):
            path = target / f"{mode}-{level}.npz"
            if args.resume and path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    if (str(saved["version"]) != version or str(saved["digest"]) != DIGEST
                            or str(saved["mode"]) != mode
                            or int(saved["level"]) != level or not np.array_equal(saved["steps"], STEPS)):
                        raise ValueError("Different trial checkpoint")
                    res = {k: v.item() if v.ndim == 0 else v for k, v in saved.items()}
            else:
                start = process_time()
                res = envelope(data, domain, mode, level)
                print(mode, level, "CPU s", process_time()-start, flush=True)
                temp = path.with_suffix(".partial.npz")
                np.savez(temp, version=version, mode=mode, level=level, digest=DIGEST, steps=STEPS, **res)
                temp.replace(path)
            controls.extend(verify_controls(res, mode, level, domain))
            comparisons.extend(full_comparisons(res, mode, level))
            print(mode, level, "fine score upper", np.exp(res["mixed"][1]), flush=True)
    full = pd.DataFrame(comparisons)
    for name, rows in (("orders", pd.DataFrame(controls)), ("comparison", full),
                       ("populations", restrictions(filters, full))):
        rows.to_csv(args.output / (name+".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
