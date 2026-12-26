"""Check the released replication without NumPy, fitting, or private files.

Checks public identities and independently evaluates the scalar decisions. This
is not a replay of the conditional fields, integration or test statistics.
"""

from collections import Counter
import csv
from decimal import Decimal as D
from hashlib import sha256
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
STUDY = BASE / "comparisons" / "wrapped-angular-covariance" / "volume-prior"
CASES = {
    "enco": "mocho-enco-field-sections-fitting.csv",
    "pollena": "vesuvius-pollena-472-di-vito-2024-fitting.csv",
    "caulle": "cordon-caulle-2011-unit-i-fitting.csv",
}
SHAPES = {"local-direction": ("original", "planar"), "tapered-advection": ("tapered",)}
INDEPENDENT = ("small", "reference", "large")
QUANTILES = ("log_q025", "log_q500", "log_q975")
TAILS = ("gt100", "gt10000", "gt1000000", "gt_earth")
TARGETS = (*QUANTILES, *TAILS)
SIDES = {"gt100": D("0.025"), "log_q975": D(100).ln()}
RUNS = (("all", "final"), ("all", "coarse"), *((str(i), "final") for i in range(4)))


def require(ok, context):
    if not ok:
        raise ValueError(f"Volume record mismatch at {context}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(path, n, *extra):
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    indexed = {tuple(r[k] for k in ("case", "shape", "prior", *extra)): r for r in rows}
    require(len(indexed) == len(rows) == n, path)
    return indexed


def bundle(study, i, case, j, shape, input_hash):
    stem = f"{case}-{shape}"
    pilot = study / "draws" / stem
    old = json.loads(pilot.with_suffix(".json").read_bytes())
    require(old["input"] == input_hash and old["sha256"] == digest(pilot.with_suffix(".npz")), stem)
    hashes = []
    for s in range(4):
        path = study / "replication" / "draws" / f"{stem}-{s}"
        record = json.loads(path.with_suffix(".json").read_bytes())
        require(record["seed"] == [20261214, 3, i, j, s], path)
        require(record["size"] == 16384 and record["width"] == 119, path)
        require(all(record[k] == old[k] for k in ("input", "plateaus", "checks")), path)
        hashes.append(digest(path.with_suffix(".npz")))
        require(hashes[-1] == record["sha256"], path)
    return old["sha256"], hashes


def pair(row, estimate, pilot):
    """Read decimal CSV endpoints independently of the binary inversion."""
    t = row["target"]
    context = "-".join(row[k] for k in ("case", "shape", "prior", "target"))
    a, x, b, y = [D(row[k]) for k in ("lower", "estimate", "upper", "pilot")]
    require(a.is_finite() and b.is_finite() and a <= x <= b, context)
    require(x == D(estimate[t]) and y == D(pilot[t]), context)
    require(abs(D(row["second_minus_first"])) <= D("1e-8"), context)
    require(abs(D(row["estimate_minus_pilot"]) - (x - y)) <= D("1e-13"), context)
    require(row["contains_pilot"] == str(a <= y <= b), context)
    require(a <= D(row["left_inner"]) <= D(row["right_inner"]) <= b, context)
    if t in TAILS:
        require(0 <= a <= b <= 1, context)
        log_p = float(estimate["log_" + t])
        require(math.isfinite(log_p) and log_p <= 0, context)
        require(math.isclose(float(x), math.exp(log_p), rel_tol=1e-11, abs_tol=1e-315), context)
    for key, edge, limit in (("left", a, 0), ("right", b, 1)):
        accept, reject = [row[f"{key}_{k}_margin"] for k in ("accept", "reject")]
        width = abs(D(row[key + "_inner"]) - edge)
        if not accept or not reject:
            require(
                not accept and not reject and t in TAILS and edge == limit and width == D("1e-12"), context
            )
        else:
            require(D(accept) < 0 <= D(reject), context)
            require(0 < width <= D("1e-8" if t in TAILS else "1e-7"), context)
    side = ""
    if t in SIDES:
        side = "above" if a > SIDES[t] else "below" if b < SIDES[t] else "unresolved"
    require(row["side"] == side, context)
    return side


def pooling(rows):
    main, coarse, *parts = rows
    for r, n in zip(rows, (65536, 65536, 16384, 16384, 16384, 16384), strict=True):
        require(int(r["n"]) == n and 0 < float(r["ess"]) <= n, "draw count")
        require(math.isclose(float(r["relative_ess"]), float(r["ess"]) / n, rel_tol=1e-13), "ESS")
        require(float(r["p_failed"]) == 0 and float(r["p_refined"]) == 0, "disk check")
    weights = [math.exp(float(r["log_weight"])) for r in parts]
    total = math.fsum(weights)
    require(math.isclose(math.exp(float(main["log_weight"])), total / 4, rel_tol=1e-13), "weights")
    inv = math.fsum((w / total) ** 2 / float(r["ess"]) for w, r in zip(weights, parts, strict=True))
    require(math.isclose(1 / float(main["ess"]), inv, rel_tol=1e-13), "pooled ESS")
    for k in TAILS:
        # Recover even tails that underflowed in the linear columns.
        terms = [math.log(w / total) + float(r["log_" + k]) for w, r in zip(weights, parts, strict=True)]
        top = max(terms)
        log_p = top + math.log(math.fsum(math.exp(x - top) for x in terms))
        require(abs(float(main["log_" + k]) - log_p) < 1e-10, k)
    flags = []
    for k in TARGETS:
        values = [float(r[k]) for r in parts]
        if max(values) - min(values) > (0.1 if k in QUANTILES else 0.005):
            flags.append(k)
    return " | ".join(flags) or "none"


def audit(study=STUDY):
    root = study / "replication"
    pilot = table(study / "estimates.csv", 162, "stream", "resolution")
    pooled = table(root / "estimates.csv", 162, "stream", "resolution")
    intervals = table(root / "intervals.csv", 189, "target")
    flags = table(root / "sensitivity.csv", 27)
    contrasts = table(root / "comparisons.csv", 27)
    replay = table(root / "draws" / "pilot_replay.csv", 27)
    old_table = digest(study / "estimates.csv")
    distinct = set()
    decisions, warnings = Counter(), Counter()
    for i, (case, source) in enumerate(CASES.items()):
        raw = digest(BASE / "data" / ("replay" if source.startswith("cordon-caulle-") else "inputs") / source)
        for j, (shape, controls) in enumerate(SHAPES.items()):
            old, fresh = bundle(study, i, case, j, shape, raw)
            distinct.update((old, *fresh))
            for prior in (*controls, *INDEPENDENT):
                key = (case, shape, prior)
                name = "-".join(key)
                record = json.loads((root / "models" / (name + ".json")).read_bytes())
                require(
                    record["source"] == dict(model=name, pilot=old_table, pilot_draws=old, draws=fresh), name
                )
                require(all(abs(D(replay[key][k])) < D("1e-8") for k in (*TARGETS, "log_evidence")), name)
                samples = [pooled[(*key, *run)] for run in RUNS]
                bounds = [intervals[(*key, t)] for t in TARGETS]
                for k, rows in (("estimates", samples), ("intervals", bounds), ("sensitivity", [flags[key]])):
                    for row, saved in zip(rows, record[k], strict=True):
                        require(row == {k: "" if x is None else str(x) for k, x in saved.items()}, name)
                warning = pooling(samples)
                require(flags[key]["flags"] == warning, name)
                warnings[warning] += 1
                main = samples[0]
                sides = {r["target"]: pair(r, main, pilot[(*key, *RUNS[0])]) for r in bounds}
                require(sides["gt100"] == sides["log_q975"], name)
                decisions[sides["gt100"]] += 1
                evidence = float(main["log_evidence"])
                require(contrasts[key]["log_evidence"] == main["log_evidence"], name)
                other = tuple(SHAPES)[1 - j]
                for field, compare in (
                    ("log_vs_original", ("local-direction", "original")),
                    ("log_vs_own_amplitude", (shape, controls[0])),
                    ("log_vs_other_shape_same_prior", (other, prior) if j and prior in INDEPENDENT else None),
                ):
                    delta = contrasts[key][field]
                    if compare is None:
                        require(not delta, name)
                    else:
                        ref = float(contrasts[(case, *compare)]["log_evidence"])
                        require(abs(evidence - ref - float(delta)) < 1e-13, name)
    require(len(distinct) == 30, "non-distinct archives")
    return dict(decisions), dict(warnings)


if __name__ == "__main__":
    split, flags = audit()
    print("6 pilot archives, 24 fresh streams, 27 models and 189 numerical intervals checked")
    print("P(V > 100 km³) relative to 2.5%", split)
    print("Stream diagnostics", flags)
