"""Compare the archived Novarupta realizations with conditions for adding layers."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.novarupta_layers import aggregate
from benchmarks.novarupta_sensitivity import ENGINE, FITTING, INPUT, PACKET, ROOT, SLUG
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256

HOME = ROOT / "comparisons" / SLUG
RULES = ((20, 144, .25), (40, 288, .75), (80, 576, .125))
ACCUMULATION = 5.10 + 2.33 + 2.70 + 7.05  # Fierstein & Hildreth (1992), Table 5a


def partition(bank, domain, edges, shape, rule):
    """Integrate the first centimetre of each column and the rest in every draw."""
    order, angles, phase = rule
    cap, excess = np.zeros((2, *shape))
    for points, area in earth_cells(domain, edges, order, angles, 8., phase):
        for start in range(0, len(points), 256):
            s = slice(start, start + 256)
            cm = np.exp(bank(points[s]))
            cap += np.minimum(cm, 1.) @ area[s] * 1.e-5
            excess += np.maximum(cm - 1., 0.) @ area[s] * 1.e-5
    if not np.isfinite(cap + excess).all():
        raise ArithmeticError("Nonfinite integrated volumes")
    return np.stack([cap, excess])


def summaries(expected, results):
    if not np.allclose(results[0].sum(axis=0), expected, rtol=1.e-9, atol=0):
        raise ValueError("Failed to recover the original coherent draws")
    cap_max = aggregate(1)["cap"]
    excess_min = aggregate(-1)["excess"]
    near = abs(expected / ACCUMULATION - 1.) <= .1
    # Supplemental after review. The planned 10% window allows some totals
    # outside the entire box of rounded coefficients. Keep both comparisons.
    within = (expected >= aggregate(-1)["total"]) & (expected <= aggregate(1)["total"])
    previous = None
    for rule, pair in zip(RULES, results, strict=True):
        cap, excess = pair
        check = (cap <= cap_max) & (excess >= excess_min)
        for label, subset in (("all", np.ones_like(near)), ("near", near), ("coefficient_totals", within)):
            for population, keep in enumerate(subset):
                if not keep.any():
                    raise ValueError("No matching draws")
                c, e = cap[population, keep], excess[population, keep]
                row = dict(radial_order=rule[0], bearings=rule[1], phase=rule[2], group=label,
                           population=population + 1, draws=len(c), cap_ok=int((c <= cap_max).sum()),
                           excess_ok=int((e >= excess_min).sum()), both_ok=int(check[population, keep].sum()))
                for name, values in (("cap", c), ("excess", e)):
                    for key, value in zip(("lo", "median", "hi"), np.quantile(values, [.025, .5, .975]),
                                          strict=True):
                        row[f"{name}_{key}_km3"] = value
                if previous is not None:
                    change = abs(pair[:, population, keep] - previous[:, population, keep])
                    row["max_change_fraction"] = (change / expected[population, keep]).max()
                    row["cap_switched"] = int(((c <= cap_max) != (previous[0, population, keep] <= cap_max)).sum())
                    row["excess_switched"] = int(((e >= excess_min) != (previous[1, population, keep] >= excess_min)).sum())
                    row["both_switched"] = int((check[population, keep] != was_ok[population, keep]).sum())
                yield row
        previous, was_ok = pair, check


def replay():
    data, meta = audited_data(FITTING)
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    report = json.loads((PACKET / "report.json").read_bytes())
    if (report["engine_sha256"] != ENGINE or engine_sha256() != ENGINE
            or meta["input_sha256"] != INPUT or report["input_sha256"] != INPUT):
        raise ValueError("Revisit engine or input edition")
    for f in ("posterior.npz", "earth-integrals.json"):
        if digest(PACKET / f) != report["artifacts_sha256"][f]:
            raise ValueError(f"Changed release file {f}")
    earth = json.loads((PACKET / "earth-integrals.json").read_bytes())
    expected = np.array(earth["joint_volume"]["final_draws_km3"])
    fitted = read(PACKET / "posterior.npz", meta)
    edges = [0., 3., 30., 300., float(max(domain.rho(data.xy))), domain.rho_max]
    if (fitted.source is not None or expected.shape != (2, 1024)
            or not np.allclose(earth["annulus_edges_km"], edges, rtol=1e-10, atol=0)):
        raise ValueError("Revisit draw design or survey radii")
    bank = fitted.regional.coherent(expected.shape[1], 72821)
    results = [partition(bank, domain, edges, expected.shape, rule) for rule in RULES]
    return pd.DataFrame(summaries(expected, results)), results[-1], expected


def plot(parts, expected, destination):
    """Show the preselected subset, keeping membership fixed at the archived totals."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    cap, excess = parts
    xmax, ymin = aggregate(1)["cap"], aggregate(-1)["excess"]
    meet = (cap <= xmax) & (excess >= ymin)
    near = abs(expected / ACCUMULATION - 1.) <= .1
    if (np.min(cap[near]) < 2 or np.max(cap[near]) > 12
            or np.min(excess[near]) < 4 or np.max(excess[near]) > 15):
        raise ValueError("Revise axis limits to include all selected draws")
    dark, ink, green, accent = "#142f42", "#44617a", "#07635e", "#ac4021"
    fig = plt.figure(figsize=(11, 5.9), facecolor="white")
    fig.text(.04, .906, "Novarupta 1912  ·  Similar volumes, different thicknesses",
             fontsize=19, color=dark, weight="bold")
    fig.text(.04, .844, f"Each point is one simulated deposit within 10% of the published {ACCUMULATION:.2f} km³ of accumulated fallout.",
             fontsize=11, color=dark)
    ax = fig.add_axes([.09, .16, .54, .60])
    ax.set(xlim=(2, 12), ylim=(4, 15), xticks=np.arange(2, 13, 2), yticks=np.arange(4, 15, 2))
    ax.set_xlabel("Volume up to the first centimetre of each column (km³)", color=dark, labelpad=8)
    ax.set_ylabel("Volume above the first centimetre (km³)", color=dark, labelpad=8)
    ax.tick_params(axis="both", length=0, labelcolor=dark, pad=7)
    ax.grid(color="#e3eaef", linewidth=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Rectangle((2, ymin), xmax - 2, 15 - ymin, color="#c6e7da", lw=0))
    ax.axvline(xmax, lw=1, ls="--", color=green)
    ax.axhline(ymin, lw=1, ls="--", color=green)
    ax.text(11.9, ymin + .17, f"Minimum {ymin:.2f}", color=green, ha="right", va="bottom", fontsize=10)
    ax.text(xmax + .13, 4.12, f"Maximum {xmax:.2f}", color=green, va="bottom", fontsize=10)
    other = near & ~meet
    ax.scatter(cap[other], excess[other], c=ink, alpha=.55, s=21, edgecolors="none")
    ax.scatter(cap[near & meet], excess[near & meet], c=green, s=40, marker="D", edgecolors="white", lw=.6)
    fig.text(.67, .718, f"{(near & meet).sum()} of {near.sum()} draws", color=green, fontsize=17, weight="bold")
    fig.text(.67, .668, "meet both conditions", color=green, fontsize=13, weight="bold")
    fig.text(.67, .595, "Adding the four published layers\nrequires a point in the green region.\nA point there may still disagree\nwith their geography or total.",
             va="top", linespacing=1.45, color=dark, fontsize=11)
    fig.text(.67, .335, f"{(near & ~meet).sum()} miss at least one limit", color=accent, weight="bold", fontsize=12)
    fig.text(.67, .285, "The limits allow for rounding of the\npublished thinning curves. The true\nlayer shapes remain uncertain.",
             va="top", linespacing=1.45, color=dark, fontsize=11)
    fig.text(.04, .032, f"All {expected.size:,} draws were checked. {meet.sum()} meet both conditions. The comparison uses model estimates from overlapping surveys.",
             color=ink, fontsize=9.5)
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path, help="New scratch directory for results")
    args = parser.parse_args()
    current, parts, expected = replay()
    if args.verify:
        pd.testing.assert_frame_equal(pd.read_csv(HOME / "draws.csv"), current, check_dtype=False,
                                      atol=1.e-9, rtol=1.e-7)
    else:
        args.output.mkdir(parents=True)
        current.to_csv(args.output / "draws.csv", index=False, float_format="%.10g")
        plot(parts, expected, args.output / "partition.png")
    print(current.to_string(index=False))
