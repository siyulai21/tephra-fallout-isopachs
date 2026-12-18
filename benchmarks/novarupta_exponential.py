"""Compare whole thin columns on the 35 released grids and their exponential continuations."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.survey_extent import TAU, angular_rays, radial_integral, sublevel_pieces
from src.empirical_isopach.thickness_area.area_laws import exponential_integral
from src.empirical_isopach.visualization.deposit_field import read_grid

ROOT = Path(__file__).resolve().parents[1]
CASE = "novarupta-1912"
HOME = ROOT / "comparisons" / CASE
METHOD = "multi-segment exponential"


def packet(slug):
    return ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"


def distal(x, cm, rate, stop, level):
    """Area at or above the level and volume below it for a decreasing continuation."""
    if not (0 < level <= cm and rate > 0 and 0 < x < stop):
        raise ValueError("Need a positive rate and a level at or below the anchor")
    edge = min(stop, x + log(cm / level) / rate)
    return edge**2, exponential_integral(log(level), edge, stop, rate)


def checked_csv(folder, info, name):
    path = folder / name
    if sha256(path.read_bytes()).hexdigest() != info["artifacts_sha256"][name]:
        raise ValueError(f"Changed volume artifact {path}")
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(row):
    slug = row["eruption"]
    folder = packet(slug) / "volume-methods"
    fit = json.loads((folder / "volume-methods.json").read_bytes())
    direct, thin = float(row["grid_km3"]), float(row["thin_km3"])
    if (fit["input_sha256"] != row["input_sha256"] or fit["native_median_grid_sha256"] != row["grid_sha256"]
            or not isclose(fit["direct_km3"], direct, rel_tol=1.e-5)):
        raise ValueError(f"Grid or input mismatch for {slug}")
    stop = sqrt(fit["whole_earth_area_km2"])
    contours = checked_csv(folder, fit, "contour-selection.csv")
    methods = [m for m in checked_csv(folder, fit, "volume-methods.csv") if m["method"] == METHOD]
    if sum(m["principal"] == "True" for m in methods) != 1:
        raise ValueError(f"Check principal choice for {slug}")
    for m in methods:
        screen = m["screen"]
        if m["input_sha256"] != row["input_sha256"]:
            raise ValueError(f"Changed method input for {slug}")
        result = dict(eruption=slug, screen=screen, principal=m["principal"] == "True",
                      direct_total_km3=direct, direct_thin_km3=thin, direct_area_km2=float(row["area_ge_1cm_km2"]))
        if not m["volume_km3"]:
            if screen != "insufficient evidence":
                raise ValueError(f"Unexpected missing exponential for {slug}")
            yield result
            continue
        rate = fit["fits"][screen]["parameters"][METHOD]["rates"][-1]
        x, t = float(m["outer_sqrt_area_km"]), float(m["outer_cm"])
        _, beyond = distal(x, t, rate, stop, t)
        total = float(m["mapped_core_km3"]) + beyond
        if (not isclose(beyond, float(m["distal_km3"]), rel_tol=1.e-7)
                or not isclose(total, float(m["volume_km3"]), rel_tol=1.e-7)):
            raise ValueError(f"Failed archived integral for {slug} {screen}")
        if t >= 1:
            area, amount = distal(x, t, rate, stop, 1.)
        else:
            # This continuation begins in the thin part. Retain all mapped
            # columns from 1 cm down to the anchor, once.
            one, = [c for c in contours if float(c["thickness_cm"]) == 1.]
            area = float(one["area_km2"])
            thick = float(one["enclosed_km3"])
            if abs(thick - (direct - thin)) > 1.e-5 * direct:
                raise ValueError(f"Recheck 1 cm core for {slug}")
            amount = total - thick
        if not (0 <= amount <= total and amount + 1.e-5 * area <= total * 1.00001):
            raise ValueError(f"Invalid split for {slug}")
        yield dict(result, anchor_cm=t, anchor_sqrt_km=x, rate_per_km=rate, exponential_total_km3=total,
                   exponential_thin_km3=amount, exponential_area_km2=area)


def grid_below(field, level, order):
    """Clip on every ray. Subdivide where a knot moves across the level."""
    r, y = field.radii, field.log10_cm
    following = np.roll(y, -1, axis=1)
    h = np.log10(level)
    i, j = np.where((y < h) != (following < h))
    crossings = (j + (y[i, j] - h) / (y[i, j] - following[i, j])) * TAU / y.shape[1]
    cuts = np.unique(np.r_[field.angles, crossings, TAU])
    total = 0.
    for _, weights, ray in angular_rays(field, cuts, order):
        cell = radial_integral(*sublevel_pieces(r, ray, ray, h * np.log(10.)))
        total += cell.sum(axis=0) @ weights
    return total * 1.e-5


def corner_limits(field, level):
    """Independent bounds from corner extrema of each log-bilinear cell."""
    t = 10.**field.log10_cm
    corners = [t[:-1], t[1:], np.roll(t[:-1], -1, axis=1), np.roll(t[1:], -1, axis=1)]
    lo, hi = np.minimum.reduce(corners), np.maximum.reduce(corners)
    area = np.pi * np.diff(field.radii**2)[:, None] / t.shape[1]
    return (1.e-5 * np.sum(area * np.where(hi < level, lo, 0.)),
            1.e-5 * np.sum(area * np.where(lo < level, np.minimum(hi, level), 0.)))


def details(principal):
    folder = packet(CASE)
    fit = json.loads((folder / "volume-methods/volume-methods.json").read_bytes())
    path = folder / "median-grid.npz"
    if sha256(path.read_bytes()).hexdigest() != fit["native_median_grid_sha256"]:
        raise ValueError("Changed Novarupta grid")
    field = read_grid(path)
    x, t, rate = principal.anchor_sqrt_km, principal.anchor_cm, principal.rate_per_km
    x1 = sqrt(principal.direct_area_km2)
    secant = log(t) / (x1 - x)
    for h in (1., .1, .01):
        coarse, direct = (grid_below(field, h, n) for n in (4, 12))
        low, high = corner_limits(field, h)
        _, standard = distal(x, t, rate, field.radii[-1], h)
        _, moved = distal(x1, 1., rate, field.radii[-1], h)
        _, local = distal(x1, 1., secant, field.radii[-1], h)
        if not (low <= direct <= high and abs(direct - coarse) < .001):
            raise ArithmeticError("Check direct integration")
        yield dict(level_cm=h, direct_km3=direct, archived_slope_km3=standard, translated_km3=moved,
                   secant_km3=local, direct_lower_km3=low, direct_upper_km3=high,
                   refinement_km3=abs(direct - coarse))


def tables():
    with (ROOT / "comparisons/survey-extent.csv").open(encoding="utf-8") as stream:
        rows = [result for row in csv.DictReader(stream) for result in compare(row)]
    all_fits = pd.DataFrame(rows)
    nova = all_fits[all_fits.principal & (all_fits.eruption == CASE)].iloc[0]
    bands = pd.DataFrame(details(nova))
    if not np.allclose(bands.iloc[0][["direct_km3", "archived_slope_km3"]],
                       [nova.direct_thin_km3, nova.exponential_thin_km3], rtol=1.e-7, atol=0):
        raise ArithmeticError("Revisit the 1 cm comparison")
    return all_fits, bands


def plot(cases, bands, path):
    """Compare the published thickness–area curves and volumes at the same thresholds."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator, StrMethodFormatter

    folder = packet(CASE) / "volume-methods"
    fit = json.loads((folder / "volume-methods.json").read_bytes())
    profile = pd.DataFrame(checked_csv(folder, fit, "profiles.csv")).astype(float)
    nova = cases[cases.principal & (cases.eruption == CASE)].iloc[0]
    x, t = nova.anchor_sqrt_km, nova.anchor_cm
    xx = np.linspace(x, 2900, 300)
    dark, gray, direct, law = "#132e40", "#415769", "#006d70", "#bf4a1c"
    fig = plt.figure(figsize=(12.2, 5.95), facecolor="white")
    fig.text(.045, .90, "Novarupta 1912  ·  How much fallout lies in thin beds?",
             fontsize=20, weight="bold", color=dark)
    fig.text(.045, .837, f"Both estimates use the same map through its {t:g} cm contour. Beyond it, the exponential thins faster.",
             fontsize=12, color=dark)
    fig.legend([Patch(color=c) for c in (direct, law)], ["Direct map integral", "Exponential continuation"],
               frameon=False, ncol=2, fontsize=11, loc="upper left", bbox_to_anchor=(.036, .815), labelcolor=dark)
    ax = fig.add_axes([.087, .228, .37, .43])
    bar = fig.add_axes([.627, .228, .32, .43])
    for a in (ax, bar):
        for spine in a.spines.values():
            spine.set_visible(False)
        a.tick_params(colors=gray, length=0, pad=6, labelsize=10)
        a.set_axisbelow(True)
    ax.set_title("Thickness (cm, log scale)", loc="left", fontsize=12, color=dark, pad=13, weight="bold")
    ax.set_yscale("log")
    ax.set(xlim=(0, 2800), ylim=(.007, 8), xticks=np.arange(0, 2801, 700), yticks=[.01, .1, 1, 2, 5])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Square root of enclosed area (km)", labelpad=8, color=gray, fontsize=10.5)
    ax.grid(axis="y", color="#dae3e6", linewidth=.8)
    ax.plot(np.sqrt(profile.direct_area_km2), profile.thickness_cm, lw=2.5, color=direct)
    ax.plot(xx, t * np.exp(-nova.rate_per_km * (xx-x)), lw=2.5, color=law, ls="--")
    ax.scatter([x], [t], color=dark, s=30, zorder=5)
    ax.annotate(f"{t:g} cm anchor", (x, t), (x+420, t*1.65), color=gray, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=gray))
    levels = np.arange(len(bands))[::-1]
    bar.set_title("Volume in beds below each level (km³)", loc="left", fontsize=12,
                  color=dark, pad=13, weight="bold")
    bar.set(yticks=levels, yticklabels=["< 1 cm", "< 1 mm", "< 0.1 mm"], xlim=(0, 7.6),
            ylim=(-.52, 2.52), xticks=[0, 2, 4, 6])
    bar.grid(axis="x", color="#dae3e6", linewidth=.8)
    for values, y, color in ((bands.direct_km3, levels+.15, direct), (bands.archived_slope_km3, levels-.15, law)):
        bars = bar.barh(y, values, height=.245, color=color)
        bar.bar_label(bars, labels=[f"{v:.3f}" if v < 1 else f"{v:.2f}" for v in values],
                      color=color, padding=5, weight="bold", fontsize=10)
    bar.set_xlabel("Each threshold includes all thinner beds.", color=gray, fontsize=10.5, labelpad=8)
    moved = bands.translated_km3.iloc[0]
    fig.text(.045, .048, f"Starting the same exponential slope at the mapped 1 cm contour instead gives {moved:.2f} km³ below 1 cm.",
             fontsize=11.5, color=dark)
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="New directory for the comparison")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cases, bands = tables()
    if args.output:
        args.output.mkdir(parents=True)
    for name, data in (("exponentials.csv", cases), ("thin-thresholds.csv", bands)):
        if args.verify:
            pd.testing.assert_frame_equal(data, pd.read_csv(HOME / name), rtol=1.e-7, atol=1.e-10)
        else:
            data.to_csv(args.output / name, index=False, float_format="%.12g")
    if args.output:
        plot(cases, bands, args.output / "exponential.png")
    print(bands.to_string(index=False))
    for screen, frame in [("principal", cases[cases.principal]), *cases.groupby("screen")]:
        usable = frame.dropna(subset=["exponential_total_km3"])
        if len(usable):
            print(screen, (usable.exponential_thin_km3 < usable.direct_thin_km3).sum(), "smaller of", len(usable))
