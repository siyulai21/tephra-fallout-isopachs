"""Rebuild the 16 historical comparisons with only the standard library."""

import argparse
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite, log
from pathlib import Path

from . import tambora_effects as earlier
from . import tambora_numeric as numeric
from .tambora_effects import digest, encode, read, require

HOME = earlier.AUDIT / "accounts"
PLAN = "e067ac8fd124040a12460a078f94286bde92d47087ba27e1f60a6b10054d3c7a"
DRIVER = "bc6a95e1dfa335e5b91e390ed551856a71e76d33fbbdf052c742c1a2c8329076"
SUMMARY = "d044041e52dc9a5f083e25eaee72b156af5c4041d8c4562572697871e8ba2ec9"
BIMA = {"compiled": 10.0, "letter": 3.75 * 2.54, "later": 1.5 * 30, "omit": None}
# Binary64 inputs of the two additional readings, checked against independent logs.
DEPTH = {"letter": 2.2539199210127645, "later": 3.8066624897703196}
BOTH = (1, 0)
RULES = ("coarse_km3", "standard_km3")


def roster(old):
    """Recover numeric hashes from row positions and the three independent source choices."""
    with (old / "numeric.csv").open(newline="") as stream:
        numeric_rows = numeric.table(stream)
    positions = {
        int(r["line"]): numeric_rows[numeric.key(r)]
        for r in read(old / "conditions.csv")
        if r["survey"] == "factorial-07" and r["included"] == "True"
    }
    require(len(positions) == 22 and all(i in positions for i in (2, 4, 19)), "Wrong base")
    for label, f, j in product(BIMA, BOTH, BOTH):
        points = positions.copy()
        if not f:
            del points[2]
        if not j:
            del points[19]
        if label == "omit":
            del points[4]
        elif label in DEPTH:
            require(abs(log(BIMA[label]) - DEPTH[label]) < 1e-15, "Wrong Bima unit")
            points[4] = (*positions[4][:2], DEPTH[label])
        arm = {("compiled", 1, 1): "factorial-07", ("compiled", 0, 0): "factorial-15"}.get((label, f, j), "")
        yield dict(
            survey=f"{label}-F{f}-J{j}",
            foot=f,
            jakarta=j,
            bima=label,
            bima_cm=BIMA[label],
            legacy_arm=arm,
            lines=sorted(points),
            evidence=numeric.fingerprint(list(points.values())),
        )


def diagnose(row):
    require(
        row["passed"] is True
        and row["posterior_checks"] is True
        and row["n"] == len(row["lines"])
        and row["proposed"] == 225792
        and 0 < row["retained"] <= row["refined"] <= row["proposed"]
        and 0.99998 <= row["retained_mass"] <= 1,
        "Review fit diagnostics",
    )
    require(
        row["final_bearings"] == 144
        and row["volume_km3"] == row["standard_km3"]
        and 0 <= row["refinement"] <= 0.01
        and isclose(row["refinement"], abs(row["coarse_km3"] / row["standard_km3"] - 1), abs_tol=2e-15),
        "Check integration or refinement",
    )
    mass = [row[f"core_{km}km"] for km in (3, 12, 48, 192)]
    require(
        all(0 <= x <= 1 for x in mass)
        and abs(sum(mass) - 1) < 1e-10
        and 0 < row["first_km"] < row["last_km"]
        and isfinite(row["vent_cm"])
        and row["vent_cm"] > 0
        and 0 < row["beyond_km3"] < row["volume_km3"]
        and isclose(row["beyond_fraction"], row["beyond_km3"] / row["volume_km3"]),
        "Inconsistent field",
    )


def recover(home=HOME, old=earlier.OUT):
    original = earlier.fits(old)
    summary = (home / "accounts.json").read_bytes()
    require(sha256(summary).hexdigest() == SUMMARY, "Changed account summary")
    index = json.loads(summary)
    common = dict(
        reference=json.loads((old / "experiment.json").read_bytes()), account_plan=PLAN, driver=DRIVER
    )
    require(
        index["identity"] == common
        and sha256((home / "PLAN.md").read_bytes()).hexdigest() == PLAN
        and sha256(Path(__file__).with_name("tambora_accounts.py").read_bytes()).hexdigest() == DRIVER,
        "Wrong design or driver",
    )
    expected = set()
    out = {}
    for pattern, row in zip(roster(old), index["rows"], strict=True):
        if name := pattern["legacy_arm"]:
            values = original[name]
            require(
                next(r["evidence"] for r in read(old / "surveys.csv") if r["survey"] == name)
                == pattern["evidence"],
                "Wrong data for reused fit",
            )
        else:
            identity = {**common, **pattern}
            checkpoint = home / "checkpoints" / (digest(identity) + ".json")
            expected.add(checkpoint)
            data = json.loads(checkpoint.read_bytes())
            values = data["data"]
            require(
                data["identity"] == identity and digest(values) == data["sha256"],
                "Damaged account checkpoint",
            )
        require(digest(row) == digest({**pattern, **values}), "Different report or evidence")
        diagnose(row)
        out[row["bima"], row["foot"], row["jakarta"]] = row
    require(
        len(out) == len({v["evidence"] for v in out.values()}) == 16
        and len(expected) == 14
        and expected == set((home / "checkpoints").glob("*.json")),
        "Unexpected evidence or checkpoint roster",
    )
    return out


def change(name, first, second, reference):
    """Effect of going from first to second, compared with Bima rounding at the starting mask."""
    before, after = reference
    row = dict(change=name, start=first["survey"], end=second["survey"])
    for rule in RULES:
        ratio = second[rule] / first[rule]
        delta = log(ratio)
        prefix = rule.split("_")[0] + "_"
        row[prefix + "ratio"] = ratio
        row[prefix + "log_change"] = delta
        row[prefix + "percent"] = 100 * (ratio - 1)
        row[prefix + "over_ten"] = abs(ratio - 1) > 0.1
        row[prefix + "rounding_percent"] = 100 * (after[rule] / before[rule] - 1)
        row[prefix + "larger_than_rounding"] = abs(delta) > abs(log(after[rule] / before[rule]))
    row["threshold_stable"] = row["coarse_over_ten"] == row["standard_over_ten"]
    row["vent_percent"] = 100 * (second["vent_cm"] / first["vent_cm"] - 1)
    row["radius_change_km"] = second["last_km"] - first["last_km"]
    return row


def results(data):
    def rounding(f, j):
        return data["compiled", f, j], data["letter", f, j]

    contrasts = []
    aggregate = []
    for l in BIMA:
        for p in BOTH:
            contrasts.append(change("omit_foot", data[l, 1, p], data[l, 0, p], rounding(1, p)))
            contrasts.append(change("omit_batavia", data[l, p, 1], data[l, p, 0], rounding(p, 1)))
        for basis in RULES:
            a, b, c, d = [data[l, f, j][basis] for f, j in product(BOTH, BOTH)]
            foot_1, foot_0 = log(c / a), log(d / b)
            bat_1, bat_0 = log(b / a), log(d / c)
            f = (foot_1 + foot_0) / 2
            j = (bat_1 + bat_0) / 2
            require(
                abs(f + j - log(d / a)) < 1e-13 and abs((foot_0 - foot_1) - (bat_0 - bat_1)) < 1e-13,
                "Inconsistent order decomposition",
            )
            aggregate.append(
                dict(
                    bima=l,
                    rule=basis,
                    foot_with_batavia=foot_1,
                    foot_without_batavia=foot_0,
                    batavia_with_foot=bat_1,
                    batavia_without_foot=bat_0,
                    mean_foot=f,
                    mean_batavia=j,
                    log_interaction=log(a * d / (b * c)),
                    joint_log=log(d / a),
                    joint_percent=100 * (d / a - 1),
                    joint_over_ten=abs(d / a - 1) > 0.1,
                    foot_dominant=min(abs(foot_0), abs(foot_1)) > max(abs(bat_1), abs(bat_0)),
                )
            )
    for f, j in product(BOTH, BOTH):
        for l in ("letter", "later", "omit"):
            contrasts.append(change("bima_" + l, data["compiled", f, j], data[l, f, j], rounding(f, j)))
    surveys = ({k: v for k, v in row.items() if k != "lines"} for row in data.values())
    return {
        "profiles.csv": encode(list(surveys)),
        "effects.csv": encode(contrasts),
        "orders.csv": encode(aggregate),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Create a fresh summary directory instead of checking the archive"
    )
    args = parser.parse_args()
    tables = results(recover())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            (args.output / name).write_bytes(table)
    else:
        for name, table in tables.items():
            require((HOME / name).read_bytes() == table, "Different summaries in " + name)
        print("Verified 16 account profiles, 28 matched effects and eight order decompositions")


if __name__ == "__main__":
    main()
