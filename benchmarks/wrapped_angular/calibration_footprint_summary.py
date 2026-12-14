"""Summarize paired historical grids, keeping duplicate truths and missing unions visible."""

import argparse
import csv
from collections import defaultdict
from io import StringIO
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


MODES = ("local-direction", "normalized-transport", "tapered-advection")
GRIDS = ("51071", "68389")
DISK = ("disk_coverage95", "disk_map_km3", "disk_truth_km3")
SCORES = ("coverage95", "iou_0.5", "iou_2", "iou_8", "iou_32") + DISK


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path, expected):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == expected, f"Unexpected number of rows in {path.name}")
    return rows


def value(score, text):
    if not text:
        return None
    x = float(text)
    require(isfinite(x) and x >= 0 and (score.endswith("_km3") or x <= 1),
            "Invalid historical score")
    return x


def paired_grids(rows):
    """Keyed checks before any aggregation. Two scrambles form one observation."""
    by_key = defaultdict(dict)
    for row in rows:
        mode, truth, name = row["mode"], row["truth"], row["survey"]
        target = by_key[mode, truth, name]
        grid = row["scramble"]
        require(grid in GRIDS and grid not in target, "Missing or repeated scramble")
        target[grid] = {key: value(key, row[key]) for key in SCORES}
    for (mode, truth, name), results in by_key.items():
        require(len(results) == 2, "Incomplete grid pair")
        if truth == "hidden":
            background = by_key.get((mode, "specified", name))
            require(background and len(background) == 2, "Missing indistinguishable reference")
            for grid in GRIDS:
                for metric in ("iou_0.5", "iou_2", "disk_map_km3"):
                    require(results[grid][metric] is not None and
                            results[grid][metric] == background[grid][metric],
                            f"Hidden lobe changed the {metric} comparison")
    summary = {}
    for key, grids in by_key.items():
        summary[key] = {}
        for score in SCORES:
            first, second = (grids[g][score] for g in GRIDS)
            if first is not None and second is not None:
                summary[key][score] = mean((first, second)), abs(first-second)
    return summary


def check_pairs(pairs, networks):
    """Reconcile independently averaged scores with the published paired contrasts."""
    seen = set()
    for pair in pairs:
        key = pair["mode"], pair["truth"], pair["survey"]
        baseline = pair["control"], *key[1:]
        require(key not in seen and key[0] != MODES[0] and baseline[0] == MODES[0],
                "Wrong comparator or repeated pair")
        seen.add(key)
        for score in SCORES[:-2]:
            delta = pair["delta_" + score]
            if score in networks[key] and score in networks[baseline]:
                computed = networks[key][score][0] - networks[baseline][score][0]
                require(delta and isclose(computed, float(delta), abs_tol=2e-11),
                        f"Incorrect paired difference in {score}")
            else:
                require(not delta, "Unresolved comparison must stay empty")
    require(seen == {k for k in networks if k[0] != MODES[0]}, "Missing paired differences")


def summaries(folder):
    networks = paired_grids(records(folder/"footprints.csv", 84))
    check_pairs(records(folder/"pairs.csv", 28), networks)
    for mode in MODES:
        for truth, count in (("specified", 12), ("hidden", 2)):
            part = {k[-1]: entry for k, entry in networks.items() if k[:2] == (mode, truth)}
            require(len(part) == count, "Unexpected historical survey count")
            for score in SCORES:
                values = {name: obs[score][0] for name, obs in part.items() if score in obs}
                spreads = {name: obs[score][1] for name, obs in part.items() if score in obs}
                require(values, "Every network is missing a historical metric")
                yield dict(mode=mode, truth=truth, metric=score, networks=count, scored=len(values),
                           average=mean(values.values()), minimum=min(values.values()),
                           maximum=max(values.values()), largest_grid_change=max(spreads.values()),
                           missing=" ".join(sorted(set(part)-set(values))))


def report(folder, verify):
    rows = list(summaries(folder))
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v
                         for k, v in row.items()})
    path = folder/"footprint-summary.csv"
    if not verify:
        path.write_bytes(out.getvalue().encode())
    require(path.read_bytes() == out.getvalue().encode(), "Summary differs from archive")
    print("Checked 84 grid evaluations and 28 paired contrasts across 12 networks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report(args.output, args.verify)
