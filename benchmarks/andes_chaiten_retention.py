"""Can the retained tephra measurements near Esquel be assigned to the map symbols?

The input vectors are constructed counterexamples. They must never enter an
observational inventory, a fallout likelihood or a site-specific comparison.
"""
import argparse
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
from math import factorial, isclose
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import linregress, rankdata, spearmanr, t

from benchmarks.andes_chaiten import AUDIT, FOLDER, GEOD, VENT
from benchmarks.andes_chaiten_weather import csv_data
from benchmarks.european_airfall import json_bytes, read_csv

SOURCE = FOLDER / "retention"
OUT = AUDIT / "retention"
FIG5 = "d4feaceb2494f46acf673e0ee1a05db55284e00c07a95f05ce4096b83ca90ae4"
TICKS = np.array([271.49, 228.55, 185.95, 143.10, 100.20, 57.48, 14.53])
PIXELS_PER_MM, ZERO = np.polyfit(np.arange(7), TICKS, 1)
TRIALS = ("demo1", "demo2", "tied")
GEOGRAPHY = ("latitude", "longitude", "volcano_distance")
SPANS = ("mean", "se", "min", "max")
DENSITY = .77


def image_check(path, marks):
    if sha256(path.read_bytes()).hexdigest() != FIG5:
        raise ValueError("Wrong Fig. 5 image")
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"))
    if gray.shape != (329, 622):
        raise ValueError("Fig. 5 resolution changed")
    y, x = np.indices(gray.shape)
    for row in marks:
        r2 = (x-int(row["rough_x"]))**2 + (y-int(row["rough_y"]))**2
        weight = np.where((r2 < 6.6**2) & (gray < 188), 255.-gray, 0.)
        for array, key in ((x, "centre_x"), (y, "centre_y")):
            if abs(np.average(array, weights=weight)-float(row[key])) > .00501:
                raise ValueError("Fig. 5 marker mismatch")


def record(data):
    return dict(mean=data.mean(), se=data.std(ddof=1)/np.sqrt(len(data)), min=data.min(), max=data.max())


def matches(value, printed, decimals=2):
    if not np.isfinite(value) or abs(value-float(printed)) >= .5*10**(-decimals):
        raise ValueError(f"Out of rounding range: {value}, {printed}")


def check_record(group, field, data, summaries):
    row = summaries[group, field]
    if int(row["n"]) != len(data):
        raise ValueError("Changed survey size")
    values = record(data)
    for key in SPANS:
        if row[key]:
            matches(values[key], row[key])
    return values


def all_densities(summaries):
    """Necessary simultaneous conversion interval given printed volumes and masses."""
    bounds = []
    d = Decimal(".005")
    for group in ("paired_grass", "paired_plantations", "plantations"):
        volume, mass = (summaries[group, "ash_"+k] for k in ("volume", "mass"))
        for name in SPANS:
            if not volume[name]:
                continue
            x, y = Decimal(volume[name]), Decimal(mass[name])
            low, high = (y-d)/(x+d), (y+d)/(x-d)
            bounds.append(dict(group=group, statistic=name, low=str(low), high=str(high),
                               includes_077=low < Decimal(".77") < high))
    return bounds


def pair_test(summaries):
    """Conditional checks. The publication provides no matched individual thicknesses."""
    plant, grass = (summaries[g, "ash_volume"] for g in ("paired_plantations", "paired_grass"))
    a, b = float(plant["mean"])/10, float(grass["mean"])/10
    s, u = float(plant["se"])/10, float(grass["se"])/10
    n = int(plant["n"])
    mean = n*(n+1)/4
    sd = np.sqrt(n*(n+1)*(2*n+1)/24)
    return dict(plantation_mm=a, grass_mm=b, mean_ratio=a/b, mean_difference_mm=a-b,
                possible_paired_se_bounds_mm=[abs(s-u), s+u],
                z_all_positive_no_ties_no_correction=mean/sd,
                smallest_exact_one_sided=2.**-n, smallest_exact_two_sided=2.**(1-n))


def spearman_prob(rho, n=15):
    return float(2*t.sf(abs(rho)*np.sqrt((n-2)/(1-rho**2)), n-2))


def probabilities(correlations):
    for name, r in correlations.items():
        rho = abs(float(r["rho"]))
        low, high = (spearman_prob(value, int(r["n"])) for value in (rho+.005, rho-.005))
        p = float(r["p"])
        yield dict(variable=name, displayed_rho=r["rho"], displayed_p=r["p"],
                   min_p=round(low, 8), max_p=round(high, 8), p_compatible=max(low, p-.005) < min(high, p+.005))


def exact_null(ash):
    """Permutation frequencies for Spearman with ash midranks and a tie-free coordinate.

    Each state enumerates the score distribution for bijections onto one
    subset of destination ranks. Adding the next ash mark extends every
    partial bijection exactly once for each available rank. The rows remain
    distinguishable even when they share an ash value.
    """
    n = len(ash)
    if n > 15 or n < 3:
        raise ValueError("Only small permutation distributions are supported")
    a = doubled(ash)
    b = doubled(np.arange(n))
    a //= np.gcd.reduce(abs(a))
    b //= np.gcd.reduce(abs(b))
    denom2 = int((a@a)*(b@b))
    # Rearrangement bounds every partial score by the full ordered dot
    # product of the absolute ranks. Scores can therefore be shifted safely.
    limit = int(np.sort(abs(a))@np.sort(abs(b)))
    one = np.zeros(2*limit+1, np.int64)
    one[limit] = 1
    masks = {0: one}
    full = (1 << n)-1
    for value in a:
        following = {}
        for mask, partial in masks.items():
            unused = full ^ mask
            while unused:
                bit = unused & -unused
                unused -= bit
                key = mask | bit
                bump = int(value*b[bit.bit_length()-1])
                if key not in following:
                    following[key] = np.zeros_like(one)
                target = following[key]
                if bump > 0:
                    target[bump:] += partial[:-bump]
                elif bump < 0:
                    target[:bump] += partial[-bump:]
                else:
                    target += partial
        masks = following
    counts = masks[full]
    if counts.sum() != factorial(n) or not np.array_equal(counts, counts[::-1]):
        raise ValueError("Incomplete or asymmetric exact rank distribution")
    return np.arange(-limit, limit+1), counts, denom2


def exact_probabilities(rows, reported):
    for label in ("demo1", "tied"):
        ash = np.array([float(r[label+"_mm"]) for r in rows])
        score, count, denom2 = exact_null(ash)
        for key in GEOGRAPHY:
            goal = float(reported[key]["rho"])
            rho = score/np.sqrt(denom2)
            for i in np.flatnonzero((abs(rho-goal) <= .005+1.e-12) & (count > 0)):
                tail = count[abs(score) >= abs(score[i])].sum()
                yield dict(synthetic=label, variable=key, score=score[i], denom_squared=denom2,
                           rho=f"{rho[i]:.9f}", strict=bool(abs(rho[i]-goal) < .005-1.e-12),
                           two_sided_count=tail, n_labelings=count.sum(), p=f"{tail/count.sum():.9f}")


def log_check(ages, y):
    """A plausible reconstruction of Table 6 under a log-linear fit and delta method."""
    fit = linregress(ages, np.log(y))
    scale = np.exp(fit.intercept)
    error = scale*fit.intercept_stderr
    vals = dict(scale=scale, scale_se=error, scale_t=scale/error, slope=fit.slope, slope_se=fit.stderr,
                slope_t=fit.slope/fit.stderr, r2=fit.rvalue**2)
    for key, target in zip(vals, [.21, .12, 1.810, .15, .04, 3.823, .53], strict=True):
        matches(vals[key], target, 3 if key.endswith("_t") else 2)
    matches(2*t.sf(scale/error, len(ages)-2), .09)
    if fit.pvalue >= .01:
        raise ValueError("Slope p-value changed")
    return vals


def check_vector(name, rows, marks, summaries, correlations):
    """Certify a witness from raw image residuals, rank and annual constraints."""
    ash = np.array([float(r[name+"_mm"]) for r in rows])
    group = np.flatnonzero([int(r[name+"_gray"]) for r in rows])
    age0 = np.array([int(r["age_2008"]) for r in marks])
    age1 = np.array([int(r[name+"_age2015"]) for r in rows])
    x = np.array([float(r["centre_x"]) for r in marks])
    y = np.array([float(r["centre_y"]) for r in marks])
    discrepancy = abs(y-(ZERO+PIXELS_PER_MM*ash)).max()
    if (discrepancy >= 1.5 or abs(x-(74.5+21.04*age0)).max() > 1.
            or len(group) != 7 or not np.isin(age1-age0, [6, 7, 8]).all()):
        raise ValueError("Outside plot or age conditions")
    np.testing.assert_allclose(ash/.0004, np.rint(ash/.0004), rtol=0., atol=1e-9)
    values = dict(synthetic=name, max_vertical_error_px=discrepancy)
    for label, v in (("plantations", ash), ("paired_plantations", ash[group])):
        if label == "plantations":
            check_record(label, "ash_depth", v, summaries)
        check_record(label, "ash_volume", v*10, summaries)
        check_record(label, "ash_mass", v*10*DENSITY, summaries)
        values[label+"_mm"] = record(v)
    for key, ages in (("age_2008", age0), ("age_2015", age1)):
        check_record("plantations", key, ages, summaries)
        rho, p = spearmanr(ash, ages)
        matches(rho, correlations[key]["rho"])
        matches(p, correlations[key]["p"])
        values[key] = dict(rho=rho, p=p)
    values["log_fit"] = log_check(age0, ash)
    return ash, group, values


def group_filter(marks):
    """Necessary seven-site moment conditions, no normality or regression assumptions."""
    centres = np.array([float(r["centre_y"]) for r in marks])
    lower = np.maximum(.2475, (centres+1.5-ZERO)/PIXELS_PER_MM)
    upper = np.minimum(5.3205, (centres-1.5-ZERO)/PIXELS_PER_MM)
    sets = np.array(list(combinations(range(15), 7)))
    lo, hi = lower[sets], upper[sets]
    # Eqs from sum(x) and sum(x²) = n mean² + n(n−1) SE².
    possible = ((lo.sum(axis=1) <= 7*2.4135) & (hi.sum(axis=1) >= 7*2.4125)
                & ((lo**2).sum(axis=1) <= 7*2.4135**2+42*.8165**2)
                & ((hi**2).sum(axis=1) >= 7*2.4125**2+42*.8155**2))
    return ["".join(marks[k]["mark"] for k in s) for s in sets[possible]]


def geography(points, version):
    xy = np.array([[float(r["x"]), float(r["y"])] for r in points])
    if version == "snapped":
        # Coalescing close coordinate pairs tests ties. Opposite sign
        # conventions are evaluated independently below.
        for column, groups in [(0, [[0, 7], [1, 8], [5, 9, 11]]), (1, [[12, 13]])]:
            for pair in groups:
                xy[pair, column] = xy[pair, column].mean()
    elif version not in ("tips", "centres"):
        raise ValueError("Unknown map reading")
    x, y = xy.T
    lon = -71-(32-(x-361)*18/525)/60
    lat = -42-(50+(y+(0 if version == "centres" else 10)-34)*10/405)/60
    km = GEOD.inv(np.full_like(lon, VENT[0]), np.full_like(lat, VENT[1]), lon, lat)[2]/1000
    return np.column_stack((lat, lon, km))


def doubled(values):
    """Twice the mean-centred midrank. This is an integer even for tied coordinates."""
    mid = 2*rankdata(values, axis=0, method="average")-(len(values)+1)
    np.testing.assert_array_equal(mid, mid.astype(np.int64))
    return mid.astype(np.int64)


@lru_cache(maxsize=2)
def arrangements(n):
    return np.asarray(list(permutations(range(n))), dtype=int)


def compatible(ash, group, mapped, rho):
    """Meet in the middle on rank cross-products, exact apart from rounded-rho tests."""
    g = np.asarray(group)[arrangements(len(group))]
    w = np.setdiff1d(np.arange(len(ash)), group)[arrangements(len(ash)-len(group))]
    r, q = doubled(ash), doubled(mapped)
    denom = np.sqrt((r@r)*(q*q).sum(axis=0))
    if not np.all(denom > 0) or len(ash) != 15:
        raise ValueError("Constant rank or unexpected number of plots")
    # 2 × 1120 < 4096. Each partial coordinate is bounded by 1120
    # (Cauchy–Schwarz). No other valid pair can produce this packed sum.
    weights = np.array([4096**2, 4096, 1], dtype=np.int64)
    left = (r[g]@q[:len(group)])@weights
    right = (r[w]@q[len(group):])@weights
    order = np.argsort(right, kind="stable")
    axis = right[order]
    step = np.gcd.reduce(abs(r))*np.gcd.reduce(abs(q), axis=0)
    choices = []
    for i, value in enumerate(rho):
        grid = np.arange(-1120, 1121)
        eligible = (grid % step[i] == 0) & (abs(grid/denom[i]-value) <= .005+1.e-12)
        choices.append(grid[eligible])
    for a, b in product((1, -1), repeat=2):
        sign = np.array([a, b, 1])
        goal = np.array(list(product(*choices)), dtype=int).reshape(-1, 3)*sign
        want = (goal@weights)[None, :]-left[:, None]
        first = np.searchsorted(axis, want)
        last = np.searchsorted(axis, want, side="right")
        i, j = np.nonzero(last > first)
        matched = np.empty((0, 15), dtype=int)
        if len(i):
            paired = np.repeat(i, (last-first)[i, j])
            other = np.concatenate([order[lo:hi] for lo, hi in zip(first[i, j], last[i, j], strict=True)])
            matched = np.column_stack((g[paired], w[other]))
        actual = (r[matched]@q/denom)*sign
        error = abs(actual-rho)
        if np.any(error > .005+1.e-12):
            raise ValueError("Inconsistent rank join")
        keep = np.all(error < .005-1.e-12, axis=1)
        yield a, b, matched[keep], actual[keep], len(matched)


def assignments(name, ash, group, points, marks, reported):
    counts, examples, ranges = [], [], []
    rho = np.array([float(reported[k]["rho"]) for k in GEOGRAPHY])
    for version in ("tips", "centres", "snapped"):
        xy = geography(points, version)
        for a, b, indices, actual, total in compatible(ash, group, xy, rho):
            meta = dict(synthetic=name, map=version, latitude_multiplier=a, longitude_multiplier=b)
            counts.append(dict(**meta, strict=len(indices), with_boundaries=total))
            if not len(indices) or version != "tips" or a != -1 or b != -1:
                continue
            # Two explicit incompatible allocations of the extrema at one and the same symbol.
            spread = []
            for j, point in enumerate(points):
                depths = ash[indices[:, j]]
                span = [depths.min(), depths.max()]
                spread.append(span[1]-span[0])
                ranges.append(dict(synthetic=name, symbol=point["key"], possible_marks=len(set(indices[:, j])),
                                   min_synthetic_mm=f"{span[0]:.4f}", max_synthetic_mm=f"{span[1]:.4f}"))
            focal = int(np.argmax(spread))
            # Strengthen the counterexample by requiring *exactly the same*
            # unrounded correlation triple for both allocations as well.
            tags = np.unique(actual, axis=0, return_inverse=True)[1].ravel()
            groups = [np.flatnonzero(tags == k) for k in np.unique(tags)]
            block = max(groups, key=lambda ix: np.ptp(ash[indices[ix, focal]]))
            if np.ptp(ash[indices[block, focal]]) != spread[focal]:
                raise ValueError("No full-span example for equal unrounded correlations")
            for pick in (np.argmin, np.argmax):
                row = block[pick(ash[indices[block, focal]])]
                match = indices[row]
                independent = [spearmanr(ash[match], sign*col).statistic
                               for sign, col in zip((-1, -1, 1), xy.T, strict=True)]
                np.testing.assert_allclose(independent, actual[row], rtol=0., atol=1e-12)
                examples.append(dict(synthetic=name, focal_symbol=points[focal]["key"],
                                     focal_demo_mm=f"{ash[match[focal]]:.4f}",
                                     **{k+"_rho": f"{v:.8f}" for k, v in zip(GEOGRAPHY, independent, strict=True)},
                                     **{p["key"]: marks[m]["mark"] for p, m in zip(points, match, strict=True)}))
    return counts, ranges, examples


def build(jpeg=None, *, exact=False):
    measurements = {(r["group"], r["field"]): r for r in read_csv(SOURCE / "measurements.csv")}
    correlations = {r["variable"]: r for r in read_csv(SOURCE / "correlations.csv")}
    points, marks = (read_csv(SOURCE / f"figure{i}.csv") for i in (1, 5))
    trials = read_csv(OUT / "synthetic.csv")
    if ([int(r["gray"]) for r in points] != [1]*7+[0]*8
            or [r["figure5"] for r in trials] != [r["mark"] for r in marks] or len(marks) != 15):
        raise ValueError("Missing plot marks or changed legend")
    if jpeg:
        image_check(jpeg, marks)
    summaries, counters, spans, examples = [], [], [], []
    for name in TRIALS:
        ash, group, report = check_vector(name, trials, marks, measurements, correlations)
        summaries.append(report)
        counts, ranges, matched = assignments(name, ash, group, points, marks, correlations)
        counters.extend(counts)
        spans.extend(ranges)
        examples.extend(matched)
    density = all_densities(measurements)
    distribution = (csv_data(exact_probabilities(trials, correlations)) if exact
                    else (OUT / "exact-p.csv").read_bytes())
    low = max(Decimal(r["low"]) for r in density)
    high = min(Decimal(r["high"]) for r in density)
    files = {"exact-p.csv": distribution, "counts.csv": csv_data(counters), "examples.csv": csv_data(examples),
             "ranges.csv": csv_data(spans), "mass.csv": csv_data(density),
             "p-values.csv": csv_data(probabilities(correlations))}
    report = dict(study="Synthetic counterexamples only", paper="https://hdl.handle.net/11336/155406",
                  station_checks=summaries, paired=pair_test(measurements), eligible_gray_sets=group_filter(marks),
                  common_conversion_open_interval=[str(low), str(high)],
                  sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "check.json": json_bytes(report)}


RECEIPT = "6202e10bf822b13762ae2b623f0e188aef2d854ada0595139e7252aa99904cec"


def same_diagnostics(a, b):
    """Compare unrounded recomputations after authenticating the stored diagnostics."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_diagnostics(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_diagnostics(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return np.isfinite(a) and isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def verified_diagnostics(original, recovered):
    return (sha256(original).hexdigest() == RECEIPT and
            same_diagnostics(json.loads(original), json.loads(recovered)))


def run(verify=True, jpeg=None, *, exact=False):
    for key, value in build(jpeg, exact=exact or not verify).items():
        path = OUT / key
        if verify:
            stored = path.read_bytes()
            same = verified_diagnostics(stored, value) if key == "check.json" else stored == value
            if not same:
                raise ValueError(f"Changed ash retention test at {key}")
        else:
            path.write_bytes(value)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--figure5", type=Path, help="Optional JPEG extracted from the source PDF")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--exact", action="store_true", help="Recompute both 15! permutation laws")
    args = cli.parse_args()
    run(args.verify, args.figure5, exact=args.exact)
