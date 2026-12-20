"""Check the holdout challenge against the released partitions with Python alone.

This verifies the evidence and reconstructs the denominators. It does not
recompute a geodesic distance, call the model, or use a forecast or score.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/fold-independence"
FIRST = "725eaac914f49beab26b70b55f170d66476266aba5da7ee8c7326c66912cb65f"
REGISTRY = "7681033c0780abcdc6ccd46cdfef8c22eae2fb8da9163bd6d33d1513122a050a"
DESIGNS = ("geographic", "quadrants", "distal")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, expected):
    content = path.read_bytes()
    require(digest(content) == expected, f"Check the edition of {path}")
    return content


def receipt(path, expected):
    obj = json.loads(checked(path, expected))
    result = obj["result"]
    data = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    require(digest(data) == obj["sha256"], f"Broken record at {path}")
    return result


def published(root, slug, identity):
    path = root / "eruptions" / slug / "results/wrapped-angular-covariance/partitions.json"
    raw = path.read_bytes()
    expected = identity["split_sha256"]
    if slug == "tambora" and digest(raw) != expected:
        # The field edition superseded the original packet. Use the same
        # pinned historical source as the distance-control comparison.
        revision = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
        raw = subprocess.check_output(["git", "cat-file", "blob",
                                       f"{revision}:{path.relative_to(root).as_posix()}"], cwd=root)
    require(digest(raw) == expected, f"Check the edition of {path}")
    blocks = json.loads(raw)
    require(identity["available"] == len(blocks), "Wrong number of available blocks")
    for key, b in blocks.items():
        require(b["train"] and b["test"], "Empty released block " + key)
        require(not set(b["train"]).intersection(b["test"]), "Training overlap " + key)
        for part in ("train", "test"):
            require(len(b[part]) == len(set(b[part])), "Repeated station ID " + key)
    return blocks


def read_one(study, slug, entry, plan):
    result = receipt(study / "cases" / (slug + ".json"), entry["receipt"])
    ident = result["identity"]
    require(ident["slug"] == slug and ident["design"] == plan, "Wrong survey or design")
    require(ident["fraction"] == 1 and ident["buffer_km"] > 0, "Unexpected baseline spacing")
    n = ident["rows"]
    require(sum(ident["counts"].values()) == n and result["comparisons"] == 3 * n, "Wrong denominator")
    require(result["events"] == [] and entry["rechecked"] == [], "Investigate an individual change")
    return result


def check_example(root=ROOT, study=STUDY, *, rebuilt=None):
    evidence = json.loads(checked(study / "evidence.json", FIRST))
    action = evidence["surveys"]["tambora"]
    result = read_one(study, "tambora", action, evidence["base"])
    identity = result["identity"]
    stations = root / "data/inputs/tambora-supplied-observations.csv"
    raw = checked(stations, identity["input_sha256"])
    records = dict(enumerate(csv.DictReader(raw.decode("utf-8-sig").splitlines()), 2))
    excluded = {i for i, r in records.items() if r["Pseudo"] == "Yes"}
    require(excluded == {28, 29}, "Unexpected pseudo records")
    admitted = {i for i, r in records.items() if not r["Pseudo"]}
    require(len(admitted) == identity["rows"] == 26 and len(records) == 28, "Unexpected Tambora size")
    key = "geographic-2"
    if rebuilt is None:
        archive = published(root, "tambora", identity)
    else:
        # Tests can reconstruct these ordered IDs even in a shallow checkout.
        expected = "5dea11f5103d07b55f4c1e35b5b40f691d7ff5f77508ebaf433ff120c245e874"
        require(digest(json.dumps(rebuilt, sort_keys=True).encode()) == expected, "Changed study folds")
        archive = rebuilt
    tested = [i for k, b in archive.items() if k.startswith("geographic-") for i in b["test"]]
    require(Counter(tested) == Counter(admitted), "Geographic targets inconsistent with real records")
    require(
        all(set(b["train"] + b["test"]) <= admitted for b in archive.values()), "Pseudo station in a split"
    )
    base = archive[key]
    a = action["stress"]
    require(action["first_weakest"] == "3.2" and a["failed_training"] == ["3.2"], "Check the nested trigger")
    before = action["point_counts"]["3.2"]
    after = a["point_counts"]["3.2"]
    require((before, after) == (7, 5) and a["fraction"] == 0.5, "Unexpected spacing reaction")
    (diff,) = [d for d in a["changes"] if d["block"] == key]
    require(set(a["targets"]) == {5, 6} <= set(base["test"]), "Rows not held out")
    require(diff["held_affected"] == [5, 6] and diff["training_added"] == [4], "Membership")
    require(not (diff["training_removed"] or diff["test_added"] or diff["test_removed"]), "Unmatched change")
    require(4 not in base["train"] + base["test"], "Added site not buffered")
    km = identity["buffer_km"]
    print(f"Tambora  {result['comparisons']} individual interventions, no changed blocks")
    print(f"Constructed joint change  {before} to {after} points in nested set 3.2")
    print(f"Buffer  {km:.6f} to {km / 2:.6f} km")
    print(
        f"{key}  {len(base['train'])} to {len(base['train']) + 1} in training, same {len(base['test'])} held out"
    )
    for i in (5, 6, 4):
        r = records[i]
        role = "held out" if i in a["targets"] else "added to training"
        print(f"Line {i}  {r['Lon']}, {r['Lat']}  {r['Thickness']} cm  {role}")


def changes(blocks, act):
    ids = act["targets"]
    require(ids == sorted(set(ids)), "Repeated stress sites")
    if act["unavailable"]:
        require(set(act["lost"]) == set(blocks), "Wrong lost blocks")
        return ["none", len(blocks), 0, 0, 0]
    events = act["changes"]
    require(len(events) == len({e["block"] for e in events}), "Duplicate response")
    count = 0
    for e in events:
        b = blocks[e["block"]]
        require(e["before"] and e["after"], "Availability changed")
        require(not (e["training_removed"] or e["test_removed"] or e["test_added"]), "Non-nested change")
        additions = set(e["training_added"])
        require(additions and not additions.intersection(b["train"] + b["test"]), "Training additions")
        held = set(b["test"]).intersection(ids)
        require(sorted(held) == e["held_affected"], "Wrong number affected")
        count += len(held)
    return [act["fraction"], 0, 0, len(events), count]


def compare_table(path, expected):
    with path.open(encoding="utf-8", newline="") as f:
        header, *body = csv.reader(f)
    require(all(len(r) == len(header) for r in body), "Table width")
    require(body == [list(map(str, r)) for r in expected], f"Recount failed {path}")


def recount(root=ROOT, study=STUDY):
    evidence = json.loads(checked(study / "evidence.json", FIRST))
    checked(study / "PLAN.md", evidence["base"])
    checked(study / "MINIMA.md", evidence["supplement"])
    for path, expected in evidence["hashes"].items():
        checked(root / path, expected)
    surveys = json.loads(checked(root / "data/datasets.json", REGISTRY))["datasets"]
    catalogue = {d["slug"]: d for d in surveys}
    require(
        len(surveys) == len(catalogue) == 31 and catalogue.keys() == evidence["surveys"].keys(),
        "Survey roster",
    )
    counts, changed_order = Counter(), Counter()
    summary, exposures, group = [], [], []
    for slug, entry in evidence["surveys"].items():
        result = read_one(study, slug, entry, evidence["base"])
        ident = result["identity"]
        info = catalogue[slug]
        checked(root / "data" / info["file"], ident["input_sha256"])
        if info.get("reported_file"):
            checked(root / "data" / info["reported_file"], ident["reported_sha256"])
        else:
            require(ident["reported_sha256"] is None, "Unexpected field source")
        blocks = published(root, slug, ident)
        subtotal = Counter(ident["counts"])
        counts.update(subtotal)
        order = Counter(result["reordered"])
        changed_order.update(order)
        min_count = min(entry["point_counts"].values())
        require(len(entry["point_counts"]) == 16 and min_count >= 6, "Incomplete support")
        require(min_count == entry["point_counts"][entry["first_weakest"]], "Wrong stress choice")
        summary.append(
            [
                slug,
                ident["rows"],
                subtotal["measurement"] + subtotal["minimum"],
                subtotal["minimum"],
                len(blocks),
                order["half"],
                order["double"],
                order["type"],
                0,
                min_count,
                min_count - 6,
            ]
        )
        for kind in DESIGNS:
            active = [b for k, b in blocks.items() if k.startswith(kind + "-")]
            targets = Counter(i for b in active for i in b["test"])
            require(all(n == 1 for n in targets.values()), "Repeated test rows")
            nominal = sum(result["opportunities"][kind].values())
            # Hudson has all sites in one quadrant. Its one nonempty test
            # has no corresponding public forecast.
            unsupported = int((slug, kind) == ("hudson-1991", "quadrants"))
            require(nominal == len(targets) + unsupported * ident["rows"], "Wrong nonempty denominator")
            exposures.append(
                [slug, kind, len(active), len(active) + unsupported, nominal, len(targets), 0, 0, 0, 0]
            )
        for kind, expected in [("minima", subtotal["minimum"]), ("stress", min_count - 5)]:
            obs = entry[kind]
            require(len(obs["targets"]) == expected, "Incomplete collective challenge")
            minimum = min(obs["point_counts"].values())
            if kind == "minima":
                require(
                    not obs["changes"] and not obs["failed_training"] and obs["fraction"] == 1,
                    "Minimum change",
                )
            else:
                require(minimum == 5 and entry["first_weakest"] in obs["failed_training"], "Stress target")
            group.append([slug, kind, expected, minimum, len(obs["failed_training"]), *changes(blocks, obs)])
    compare_table(study / "surveys.csv", summary)
    compare_table(study / "designs.csv", exposures)
    compare_table(study / "collective.csv", group)
    print(f"{len(summary)} surveys, {counts.total()} reports, {3 * counts.total()} individual interventions")
    print(
        f"{counts['minimum']} minima in {sum(r[3] > 0 for r in summary)} surveys, {changed_order.total()} order changes"
    )
    print(
        f"{sum(r[2] for r in exposures)} available blocks, {sum(r[5] for r in exposures)} held-out targets with training"
    )
    print(
        f"Stress only  {sum(r[8] for r in group)} changed blocks, {sum(r[6] for r in group)} lost, {sum(r[9] for r in group)} affected target-block pairs"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tambora", action="store_true", help="Check only the illustrative challenge in a small export"
    )
    args = parser.parse_args()
    if not args.tambora:
        recount()
    check_example()


if __name__ == "__main__":
    main()
