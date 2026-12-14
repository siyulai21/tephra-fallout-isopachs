"""Replay Tambora's order-averaged log effects from all 25 independent fit records.

No fitting or external resources. Reconstruct the registered arms independently of
the numerical driver. Also compare the permutation decomposition to the weighted
subset formula. No survey is selected as the true deposit by this calculation.
"""

import argparse
import csv
from hashlib import sha256
import io
from itertools import permutations, product
import json
from math import comb, expm1, fsum, isclose, isfinite, log
from pathlib import Path

from . import tambora_numeric

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/sources/tambora-1815"
AUDIT = ROOT / "data/audits/tambora-1815"
OUT = AUDIT / "legacy"
OLD = "76a07a260bdc4b6430b5c0034075a3be91f7c7f762f6d1f46d985fc9ae7883cf"
PLAN = "f793c0a9db84baeb3049a8f6ded77678b7f5ad7ecf06d18ee265859f64f1ca6c"
ENGINE = "e9f5ad1d914be1dc683fa8efef5ccbf967502390b643287c78c7e0b941d2423e"
NAMES = ("coordinates", "ternate", "dust", "historical")
SHIPS = ("167", "172", "173", "180")
DISTANT = ("Banda Island", "Brunei", "Bengkulu")
PROXY = ("Foot of Tambora", "Jakarta")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(rows and all(None not in r and None not in r.values() for r in rows), "Incomplete table")
    return rows


def encode(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})
    return f.getvalue().encode()


def designs():
    for h, d, t, c in product([0, 1], repeat=4):
        yield f"factorial-{8 * h + 4 * d + 2 * t + c:02d}", (c, c, t, d, h, "")
    for reduced, label in enumerate(("original", "reduced")):
        yield label + "-167", (1, 0, reduced, reduced, reduced, "")
        yield label + "-T84-27", (0, 1, reduced, reduced, reduced, "")
    for name in ("wire", "start", "end", "wire_no180", "omit"):
        yield "snellius-" + name, (1, 1, 1, 1, 1, name)


def check_conditions(path):
    data = ROOT / "data/inputs/tambora-supplied-observations.csv"
    require(sha256(data.read_bytes()).hexdigest() == OLD, "Different supplied survey")
    old = read(data)
    require([i for i, r in enumerate(old, 2) if r["Pseudo"]] == [28, 29], "Unexpected pseudo rows")
    table = [r for r in read(SOURCE / "KS2014-T1.csv") if r["compiled_cm"]]
    points = {i: (r, s) for i, (r, s) in enumerate(zip(old[:26], table, strict=True), 2)}
    marine = {r["station"]: r for r in read(AUDIT / "snellius.csv")}
    raw = read(path / "conditions.csv")
    records = {(r["survey"], int(r["line"])): r for r in raw}
    require(len(raw) == len(records) == 25 * 26, "Need one row per supplied point and design")
    counts = {}
    for name, (first, second, t, d, h, where) in designs():
        excluded = set()
        for drop, which in (
            (t, ["Ternate"]),
            (d, DISTANT),
            (h, PROXY),
            (where == "omit", SHIPS),
            (where == "wire_no180", ["180"]),
        ):
            if drop:
                excluded.update(which)
        counts[name] = len(points) - len(excluded)
        for i, (sup, compiled) in points.items():
            r = records.get((name, i))
            site = compiled["location"]
            require(
                r and r["location"] == site and r["included"] == str(site not in excluded),
                "Position or inclusion mismatch in " + name,
            )
            lon, lat = float(sup["Lon"]), float(sup["Lat"])
            if site == "167" and first:
                lat = -7.82
            if site == "T84-27" and second:
                lon = 117.8
            if site in SHIPS and where and where != "omit":
                key = where.split("_")[0]
                lon, lat = (float(marine[site][key + "_" + a]) for a in ("lon", "lat"))
            require(
                (float(r["lon"]), float(r["lat"]), float(r["cm"])) == (lon, lat, float(sup["Thickness"])),
                "Wrong measurement or coordinate in " + name,
            )
    return counts


def fits(path):
    settings = json.loads((path / "experiment.json").read_bytes())
    require(
        settings["engine"] == ENGINE and settings["legacy"] == OLD and settings["numerics"] == "accelerated",
        "Mismatch to numerical protocol",
    )
    require(
        settings["plan"] == PLAN == sha256((OUT / "PLAN.md").read_bytes()).hexdigest(), "Plan has changed"
    )
    for filename in ("KS2014-T1.csv", "snellius-positions.csv", "snellius-sediments.csv"):
        require(
            settings["sources"][filename] == sha256((SOURCE / filename).read_bytes()).hexdigest(),
            "Source has changed",
        )
    require(
        digest(settings) == "00253d14769cb85854e3b628a10e3a06ab792749783e9a9c9cd8a9d2828b2b81",
        "Unrecognized driver or settings",
    )
    counts = check_conditions(path)
    tambora_numeric.check(path, (path / "numeric.csv").read_text())
    expected_files = set()
    rows = read(path / "surveys.csv")
    require([r["survey"] for r in rows] == list(counts), "Incomplete or reordered survey roster")
    complete = {}
    for r in rows:
        key = r["survey"]
        identity = {**settings, "survey": key, "evidence": r["evidence"]}
        checkpoint = path / "checkpoints" / (digest(identity) + ".json")
        expected_files.add(checkpoint)
        packet = json.loads(checkpoint.read_bytes())
        v = packet["data"]
        require(packet["identity"] == identity and digest(v) == packet["sha256"], "Corrupt fit " + key)
        require(set(r) == {"survey", "evidence"} | set(v), "Unexpected summary fields")
        for column, value in v.items():
            original = format(value, ".12g") if isinstance(value, float) else str(value)
            require(original == r[column], f"Summary disagrees with {key} {column}")
        require(
            v["n"] == counts[key]
            and v["proposed"] == 225792
            and 0 < v["retained"] <= v["refined"] <= v["proposed"],
            "Changed survey size or grid",
        )
        require(
            v["retained_mass"] >= 0.99998
            and v["posterior_checks"] is True
            and v["passed"] is True
            and 0 <= v["refinement"] <= 0.01,
            "Flagged fit, review before comparing " + key,
        )
        require(
            isclose(fsum(v["core_" + str(k) + "km"] for k in (3, 12, 48, 192)), 1, abs_tol=1e-10),
            "Missing scale weight",
        )
        require(
            0 < v["first_km"] < v["last_km"]
            and 0 < v["beyond_km3"] < v["volume_km3"]
            and v["vent_cm"] > 0
            and isclose(v["beyond_fraction"], v["beyond_km3"] / v["volume_km3"]),
            "Inconsistent extent",
        )
        require(
            v["volume_km3"] == v["standard_km3"]
            and v["final_bearings"] == 144
            and isclose(v["refinement"], abs(v["coarse_km3"] / v["standard_km3"] - 1), abs_tol=2e-15)
            and all(0 <= v["core_" + str(k) + "km"] <= 1 for k in (3, 12, 48, 192)),
            "Unexpected final rule, refinement or scale weight",
        )
        complete[key] = v
    require(expected_files == set((path / "checkpoints").glob("*.json")), "Unexpected checkpoint inventory")
    require(
        sha256((path / "surveys.csv").read_bytes()).hexdigest()
        == "8bdfd3ba1fa7d45313a78bf590e011695e2a1eac98b85b58024b2ca86bf6c69e",
        "This is not the recorded fit summary",
    )
    require(len({r["evidence"] for r in rows}) == 25, "Repeated fitted input")
    require(
        isclose(complete["factorial-00"]["standard_km3"], 118.90931282709525, rel_tol=2e-7),
        "Signed baseline not reproduced",
    )
    return complete


def decompose(volumes):
    require(
        len(volumes) == 16 and all(isfinite(v) and v > 0 for v in volumes), "Expected 16 positive integrals"
    )
    steps = []
    for order in permutations(range(4)):
        mask = 0
        for step, j in enumerate(order, 1):
            new = mask | (1 << j)
            u, v = volumes[mask], volumes[new]
            steps.append(
                dict(
                    order=" ".join(NAMES[k] for k in order),
                    step=step,
                    switch=NAMES[j],
                    before=mask,
                    after=new,
                    from_km3=u,
                    to_km3=v,
                    increment_ln=log(v / u),
                )
            )
            mask = new
    effects = []
    for j, name in enumerate(NAMES):
        increments = [s["increment_ln"] for s in steps if s["switch"] == name]
        avg = fsum(increments) / 24
        bit = 1 << j
        independent = fsum(
            (log(volumes[i + bit]) - log(volumes[i])) / (4 * comb(3, i.bit_count()))
            for i in range(16)
            if not i & bit
        )
        require(isclose(avg, independent, abs_tol=2e-14), "Order and subset results differ")
        effects.append(
            dict(
                switch=name,
                mean_ln=avg,
                min_ln=min(increments),
                max_ln=max(increments),
                geometric_change_pct=100 * expm1(avg),
                min_pct=100 * expm1(min(increments)),
                max_pct=100 * expm1(max(increments)),
                orders_positive=sum(d > 0 for d in increments),
                orders_negative=sum(d < 0 for d in increments),
            )
        )
    require(
        abs(fsum(i["mean_ln"] for i in effects) - log(volumes[-1] / volumes[0])) < 2e-14,
        "Net change not recovered",
    )
    return steps, effects


def coordinates(totals):
    rows = []
    for base, label in ((0, "original"), (14, "reduced")):
        u = totals[f"factorial-{base:02d}"]
        s = totals[label + "-167"]
        t = totals[label + "-T84-27"]
        b = totals[f"factorial-{base + 1:02d}"]
        rows.append(
            dict(
                others=label,
                initial_km3=u,
                only167_km3=s,
                onlyT84_km3=t,
                both_km3=b,
                delta_167_ln=log(s / u),
                delta_T84_ln=log(t / u),
                both_ln=log(b / u),
                interaction_ln=log(b * u / (s * t)),
                interaction_km3=(b - u) - (s - u) - (t - u),
            )
        )
    return rows


def interactions(values):
    """Exploratory. Hold the other two switches fixed, then vary the distal pair."""
    rows = []
    for base in (0, 1, 8, 9):
        both, dust_only, ternate_only, neither = [
            values[f"factorial-{base + shift:02d}"]["volume_km3"] for shift in (0, 2, 4, 6)
        ]
        rows.append(
            dict(
                start=base,
                table_coordinates=bool(base & 1),
                without_historical=bool(base & 8),
                all_proxies=both,
                drop_ternate=dust_only,
                drop_dust=ternate_only,
                drop_both=neither,
                ternate_omission_if_dust_in_pct=100 * (dust_only / both - 1),
                ternate_omission_if_dust_out_pct=100 * (neither / ternate_only - 1),
                interaction_ln=log(neither * both / (dust_only * ternate_only)),
                interaction_km3=neither - dust_only - ternate_only + both,
            )
        )
    return rows


def partitions(values):
    """Exploratory. Compare differences across a common radius only."""
    rows = []
    for before, after in [
        ("snellius-omit", "snellius-wire"),
        ("snellius-wire_no180", "snellius-wire"),
        ("snellius-omit", "snellius-wire_no180"),
        ("snellius-start", "snellius-end"),
    ]:
        a, b = values[before], values[after]
        require(a["last_km"] == b["last_km"], "Cannot compare different outer radii")
        delta = b["volume_km3"] - a["volume_km3"]
        outer = b["beyond_km3"] - a["beyond_km3"]
        rows.append(
            dict(
                before=before,
                after=after,
                common_outer_rho_km=b["last_km"],
                change_km3=delta,
                inside_change_km3=delta - outer,
                outside_change_km3=outer,
                outside_over_net=outer / delta if delta else "",
            )
        )
    return rows


def results(values):
    totals = {name: r["volume_km3"] for name, r in values.items()}
    steps, effects = decompose([totals[f"factorial-{i:02d}"] for i in range(16)])
    marine = []
    for label in (
        "factorial-15",
        "snellius-wire",
        "snellius-start",
        "snellius-end",
        "snellius-wire_no180",
        "snellius-omit",
    ):
        v = totals[label]
        marine.append(
            dict(
                survey=label,
                n=values[label]["n"],
                map_km3=v,
                vs_reduced_pct=100 * (v / totals["factorial-15"] - 1),
                vs_wire_pct=100 * (v / totals["snellius-wire"] - 1),
            )
        )
    return {
        k + ".csv": encode(r)
        for k, r in [
            ("orders", steps),
            ("effects", effects),
            ("coordinates", coordinates(totals)),
            ("marine", marine),
            ("distal-pair", interactions(values)),
            ("extent", partitions(values)),
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT, help="Directory with original driver outputs")
    parser.add_argument(
        "--write", action="store_true", help="Update the six derived tables next to these outputs"
    )
    a = parser.parse_args()
    values = fits(a.input)
    tables = results(values)
    for k, v in tables.items():
        target = a.input / k
        if a.write:
            target.write_bytes(v)
        require(v == target.read_bytes(), "Table drift in " + k)
    print("25 arms, 650 inclusion decisions, 24 orders and six tables checked")
    print(tables["effects.csv"].decode().strip())


if __name__ == "__main__":
    main()
