"""How much evidence comes from seeing ash and from measuring the detected beds?

Use standard Python and the signed reporting geometry only, with no simulation.
Log likelihood ratios are in nats. A rival shift h is measured in noise SD.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import erfc, exp, fsum, isfinite, log, log1p, pi, sqrt
from pathlib import Path
from struct import pack
from typing import NamedTuple

HERE = (
    Path(__file__).resolve().parents[2]
    / "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information"
)
SEEDS = 72437, 191411, 333667
PLAN = "abcf057b83a0a7b6762f326cd286c8564c27eda433a4100db1620ad86326f2f2"
TABLE = "ddbc21321bb978c81c9a51d1de426a5f504f521b5d5d1be3e2bb61827b04b1ae"
RECEIPT = "764ccac8b8fa551b531d5a6ab9b5c531e5f8deacf274174f3b8e8762e48685e5"
SCATTER = 0.4
CUTOFF = log(0.2)
DESIGNS = {"inner": slice(72), "outer": slice(72, 96), "all": slice(96)}
NAMES = "binary", "reported", "exact"


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def checked(path, key):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == key, "Different input " + str(path))
    return data


def fields(path=HERE):
    checked(path / "PLAN.md", PLAN)
    receipt = json.loads(checked(path.parent / "receipt.json", RECEIPT))
    data = checked(path.parent / "fields.csv", TABLE)
    source = csv.DictReader(StringIO(data.decode("ascii")))
    result = {(s, t): [] for s, t in product(SEEDS, (0, 1))}
    for (s, t, j), r in zip(product(SEEDS, (0, 1), range(96)), source, strict=True):
        check([int(r[k]) for k in ("layout", "truth", "site_index")] == [s, t, j], "Station order")
        result[s, t].append(float.fromhex(r["log_cm"]))
    for s in SEEDS:
        values = pack("<192d", *result[s, 0], *result[s, 1])
        check(sha256(values).hexdigest() == receipt["design"]["fields"][str(s)], "Different binary64 input")
    return result


def density(x):
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def logcdf(x):
    """The fixed fields have no remote tails beyond binary64 erfc support."""
    u = 0.5 * erfc(abs(x) / sqrt(2.0))
    check(u > 0, "Use a method for more extreme tails")
    return log(u) if x < 0 else log1p(-u)


class Observation(NamedTuple):
    z: float
    gap: float
    low: float
    high: float
    log_low: float
    log_high: float
    pdf: float


class Divergence(NamedTuple):
    binary: float
    reported: float
    exact: float


def position(m, n, limit=CUTOFF):
    z = (limit - m) / SCATTER
    p, s = logcdf(z), logcdf(-z)
    return Observation(z, (m - n) / SCATTER, exp(p), exp(s), p, s, density(z))


def station(x, h=0.0):
    d = x.gap - h
    w = x.z + d
    mass = x.low * (x.log_low - logcdf(w))
    unbounded = 0.5 * d * d
    return Divergence(
        fsum((mass, x.high * (x.log_high - logcdf(-w)))),
        fsum((mass, x.pdf * d, x.high * unbounded)),
        unbounded,
    )


def values(points, h=0.0):
    columns = zip(*(station(x, h) for x in points), strict=True)
    return Divergence(*(fsum(col) for col in columns))


def slope(x, h, k):
    d = x.gap - h
    if k == 2:
        return -d
    # Compute tail odds in log space. This avoids dividing by small CDFs.
    w = x.z + d
    logpdf = -0.5 * w * w - 0.5 * log(2 * pi)
    below = exp(x.log_low + logpdf - logcdf(w))
    if k == 1:
        return fsum((below, -x.pdf, -x.high * d))
    return below - exp(x.log_high + logpdf - logcdf(-w))


def minimize(points, k):
    left = min(x.gap for x in points)
    right = max(x.gap for x in points)

    def derivative(h):
        return fsum(slope(x, h, k) for x in points)

    check(derivative(left) <= 1e-11 and derivative(right) >= -1e-11, "Derivative bracket")
    for _ in range(72):
        mid = left + (right - left) * 0.5
        if mid in (left, right):
            break
        if derivative(mid) < 0:
            left = mid
        else:
            right = mid
    h = min((left, right), key=lambda a: abs(derivative(a)))
    residual = derivative(h)
    check(abs(residual) < 1e-9, "Derivative residual")
    if k == 2:
        check(abs(h - fsum(x.gap for x in points) / len(points)) < 1e-12, "Analytic shift mismatch")
    return h, residual


def ratio(a, b):
    return a / b if b >= 1e-10 else ""


def terms(v):
    b, r, e = v
    check(all(isfinite(x) for x in v), "Non-finite divergence")
    check(min(b, r - b, e - r) >= -1e-10, "Inconsistent information")
    return dict(
        binary=b,
        depth=r - b,
        below=e - r,
        reported=r,
        exact=e,
        binary_share=ratio(b, r),
        retained=ratio(r, e),
    )


def part(all_sites, k):
    return tuple(x for j, x in enumerate(all_sites) if 12 * k <= j < 12 * (k + 1))


def profiles(s, t, points):
    minima = {}
    rows = []
    details = []
    for name, select in DESIGNS.items():
        sites = points[select]
        base = values(sites)
        answers = []
        for k, label in enumerate(NAMES):
            h, err = minimize(sites, k)
            v = values(sites, h)
            terms(v)
            check(v[k] <= base[k] + 1e-10, "Loss increased under minimization")
            answers.append(v)
            rows.append(
                dict(
                    layout=s,
                    truth=t,
                    mask=name,
                    experiment=label,
                    h=h,
                    log_shift=SCATTER * h,
                    derivative=err,
                    minimum=v[k],
                    unshifted=base[k],
                )
            )
        b, r, e = (answers[k][k] for k in range(3))
        minima[name] = Divergence(b, r, e)
        conditional = r - answers[1].binary
        change = answers[1].binary - b
        check(
            min(conditional, change) >= -1e-10 and abs(conditional + change - r + b) < 1e-10,
            "Failure to decompose",
        )
        details.append(
            dict(layout=s, truth=t, mask=name, **terms(minima[name]), conditional=conditional, refit=change)
        )
    difference = [a - b - c for a, b, c in zip(minima["all"], minima["inner"], minima["outer"], strict=True)]
    check(min(difference) >= -1e-10, "Unshared fit was worse")
    return rows, details, dict(layout=s, truth=t, **dict(zip(NAMES, difference, strict=True)))


def products():
    data = fields()
    positions, rings, surveys, shifts, profiled, cost = [], [], [], [], [], []
    for s, t in data:
        points = tuple(position(a, b) for a, b in zip(data[s, t], data[s, 1 - t], strict=True))
        for j, x in enumerate(points):
            positions.append(dict(layout=s, truth=t, site_index=j, ring=1 + j // 12, **terms(station(x))))
        group = [values(part(points, j)) for j in range(8)]
        total = values(points)
        for j, v in enumerate(group):
            rings.append(dict(layout=s, truth=t, ring=j + 1, **terms(v)))
        for mask, select in DESIGNS.items():
            v = values(points[select])
            lo, hi, _ = select.indices(96)
            for k, d in enumerate(v):
                check(abs(d - fsum(g[k] for g in group[lo // 12 : hi // 12])) < 1e-10, "Ring sums")
            surveys.append(
                dict(
                    layout=s, truth=t, mask=mask, **terms(v), share_reported=ratio(v.reported, total.reported)
                )
            )
        fit, metric, penalty = profiles(s, t, points)
        shifts.extend(fit)
        profiled.extend(metric)
        cost.append(penalty)
    return dict(
        stations=positions, rings=rings, coverage=surveys, shifts=shifts, profiled=profiled, common=cost
    )


def encoded(table):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for r in table:
        writer.writerow({k: format(v, ".16g") if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue().encode("ascii")


def verify(table, path):
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == list(table[0]), "Column roster")
        worst = 0.0
        for r, w in zip(table, reader, strict=True):
            check(list(r) == list(w), "Extra values")
            for k, v in r.items():
                if isinstance(v, float):
                    diff = abs(v - float(w[k]))
                    check(diff < 1e-10, f"Check {path} line {reader.line_num} column {k}")
                    worst = max(worst, diff)
                else:
                    check(str(v) == w[k], "Identity mismatch")
        return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create a new directory for the six tables")
    opt = parser.parse_args()
    if opt.out is not None:
        opt.out.mkdir(parents=True, exist_ok=False)
    for name, table in products().items():
        if opt.out is not None:
            with (opt.out / (name + ".csv")).open("xb") as f:
                f.write(encoded(table))
        else:
            peak = verify(table, HERE / (name + ".csv"))
            print(f"{name} · {len(table)} rows · max absolute change {peak:.3g}")


if __name__ == "__main__":
    main()
