"""Check saturation claims from two small tables. No packages, fit or archive needed."""

import csv
from itertools import product
from math import exp, factorial, fsum, isclose, isfinite, log
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/calibration/instrument"
# Input to this independent calculation is the specified radial law and archived map integrals.
# Each pulse gives bulk km³, radial gamma shape, radial scale in km.
PULSES = {
    "single": [(24, 2, 30)],
    "fork": [(22, 2, 36), (15, 2, 64), (8, 2, 120)],
    "secondary": [(11, 2, 19), (10, 11, 22)],
    "diffuse": [(25, 2, 28), (25, 2, 1250)],
}
SEEDS = ("72437", "191411", "333667")
ARMS = ("event", "capped", "inspected")
BLOCKS = tuple(product(PULSES, SEEDS))


def check(test, key):
    if not test:
        raise ValueError(f"Check failed for {key}")


def table(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[x] for x in ("shape", "seed", "arm"))
            check(key not in rows, key)
            rows[key] = row
    check(set(rows) == set(product(PULSES, SEEDS, ARMS)), path.name)
    return rows


def true_tail(shape, r):
    """Integer gamma survival on a finite authalic disk, from the WGS84 parameters."""
    a = 6378.137
    f = 1 / 298.257223563
    e = (f * (2 - f)) ** 0.5
    rim = a * (2 + (1 - e * e) * log((1 + e) / (1 - e)) / e) ** 0.5
    check(0 <= r <= rim, "radius")

    def survival(x, k):
        return exp(-x) * fsum(x**j / factorial(j) for j in range(k))

    def beyond(v, k, s):
        end = survival(rim / s, k)
        return v * (survival(r / s, k) - end) / (1 - end)

    return fsum(beyond(*pulse) for pulse in PULSES[shape])


def close(a, b, key):
    check(isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), key)


def audit(folder=HERE):
    data = table(folder / "units.csv")
    resolution = table(folder / "resolution.csv")
    scores = {}
    for shape, seed in BLOCKS:
        event = data[shape, seed, "event"]
        other = data[shape, seed, "capped"]
        check(0 < int(event["lower"]) == int(other["minima"]) < 96, (shape, seed))
        for arm in ARMS:
            key = shape, seed, arm
            row = data[key]
            check(
                row["sites"] == "96" and row["passed"] == "1" and row["effective_mode"] == "local-direction",
                key,
            )
            check(all(row[k] == event[k] for k in ("upper", "max_radius_km")), key)
            check((arm == "event" or row["lower"] == "0") and (arm == "capped" or row["minima"] == "0"), key)
            total = sum(v for v, _, _ in PULSES[shape])
            real = true_tail(shape, float(row["max_radius_km"]))
            close(total, float(row["truth_km3"]), key)
            close(real, float(row["true_beyond_km3"]), key)
            estimate = float(row["map_km3"])
            beyond = float(row["map_beyond_km3"])
            check(estimate >= beyond >= 0 and estimate > 0, key)
            inside = (estimate - beyond) - (total - real)
            outside = beyond - real
            close(inside, float(row["inside_error_km3"]), key)
            close(outside, float(row["outside_error_km3"]), key)
            ratio = estimate / total
            error = abs(log(ratio))
            close(ratio, float(row["ratio"]), key)
            close(error, float(row["abs_log_error"]), key)
            low, high = float(row["draw_q025"]), float(row["draw_q975"])
            check(0 < low <= high < float("inf"), key)
            check(int(low <= total <= high) == int(row["covered"]), key)
            penalty = log(high / low) + 40 * max(0.0, log(low / total), log(total / high))
            close(penalty, float(row["interval_score"]), key)
            split = (abs(inside) + abs(outside)) / total
            check(split + 1e-11 >= abs(ratio - 1), key)
            scores[key] = dict(log_loss=error, total_loss=abs(ratio - 1), split_loss=split, interval=penalty)
            for level in ("0.5", "1", "8", "32"):
                name = "iou_" + level
                values = tuple(float(resolution[key][name + "_" + s]) for s in ("75109", "91397"))
                check(0 <= min(values) <= max(values) <= 1, key)
                close(fmean(values), float(row[name]), key)
                scores[key][name] = values
    return scores


def report(scores):
    for arm in ARMS:
        values = [scores[s, z, arm] for s, z in BLOCKS]
        print(
            arm,
            " ".join(
                f"{k} {fmean(x[k] for x in values):.6f}"
                for k in ("log_loss", "total_loss", "split_loss", "interval")
            ),
        )
    for arm in ARMS[1:]:
        pair = [(scores[s, z, "event"], scores[s, z, arm]) for s, z in BLOCKS]
        change = [x["log_loss"] - y["log_loss"] for x, y in pair]
        omit = {
            shape: fmean(v for (s, _), v in zip(BLOCKS, change, strict=True) if s != shape)
            for shape in PULSES
        }
        print(
            "event minus",
            arm,
            f"{fmean(change):+.9f}",
            sum(v < 0 for v in change),
            "lower absolute log errors",
        )
        print("omit one field", " ".join(f"{s} {v:+.6f}" for s, v in omit.items()))
        if arm == "inspected":
            d = fmean(v for (s, _), v in zip(BLOCKS, change, strict=True) if s == "diffuse")
            a = omit["diffuse"]
            if d * a < 0:
                print(f"tie at diffuse weight {a / (a - d):.6f} with other fields equally weighted")
        for level in ("0.5", "1", "8", "32"):
            k = "iou_" + level
            deltas = [(x[k][0] - y[k][0], x[k][1] - y[k][1]) for x, y in pair]
            print(
                k,
                *(f"{fmean(g):+.6f}" for g in zip(*deltas, strict=True)),
                sum(a * b < 0 for a, b in deltas),
                "opposite signs",
                sum(a * b == 0 for a, b in deltas),
                "with a tie",
            )
    last = scores["diffuse", "333667", "event"]
    print("diffuse 333667 event", f"total {last['total_loss']:.6f}  split {last['split_loss']:.6f}")


if __name__ == "__main__":
    report(audit())
