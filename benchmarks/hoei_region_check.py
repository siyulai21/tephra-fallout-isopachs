"""Post hoc region exclusions for the paired Hōei predictions. No fitting."""

import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from math import isclose, log
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "data/audits/fuji-hoei-revision/opening-study"
HASHES = {
    "folds.csv": "d039788dc10840758e26e87f37857e9f1c469eaf506afe8073072ef2baf1c89d",
    "results/predictions.csv": "be4543186844db79636ce257184ac7676abc4fd5ea6f8a3e872cf1c0ee26d465",
}
REGIONS = tuple(f"geographic-{n}" for n in range(4))
PANELS = (
    "release",
    "release-at-opening",
    "revised-kml",
    "core",
    "candidate",
    "core-without-map",
    "core-without-gsj",
)
PAIRS = (
    ("core", "release"),
    ("release-at-opening", "release"),
    ("core", "release-at-opening"),
    ("candidate", "core"),
    ("core", "core-without-gsj"),
)


def require(flag, message):
    if not flag:
        raise ValueError(message)


def rows(file):
    blob = (ROOT / file).read_bytes()
    require(sha256(blob).hexdigest() == HASHES[file], f"Check revision of {file}")
    return [r for r in csv.DictReader(StringIO(blob.decode("utf-8"))) if r["design"] in REGIONS]


def read_design(forecasts, folds):
    members = defaultdict(set)
    group = {}
    design = {}
    observations = {}
    loss = defaultdict(dict)
    for r in forecasts:
        site, panel = r["target"], r["panel"]
        require(panel in PANELS and site not in loss[panel] and r["passed"] == "True", "Bad comparison row")
        require(group.setdefault(site, r["group"]) == r["group"], "Changed group")
        require(design.setdefault(site, r["design"]) == r["design"], "Changed region")
        require(observations.setdefault(site, r["observed_cm"]) == r["observed_cm"], "Changed depth")
        err = abs(log(float(r["bed_median_cm"]) / float(r["observed_cm"])))
        require(isclose(err, float(r["absolute_log_error"]), abs_tol=1e-10), "Depth check")
        loss[panel][site] = -float(r["log_score"])
        members[group[site]].add(site)
    require(
        len(group) == 63 and len(members) == 59 and all(set(loss[p]) == set(group) for p in PANELS),
        "Target roster",
    )
    checked = set()
    for r in folds:
        k = r["panel"], r["design"]
        require(k[0] in PANELS and k[1] in REGIONS and k not in checked, "Fold identity")
        checked.add(k)
        train = set(r["training"].split())
        held = {s for s in group if design[s] == k[1]}
        require(set(r["test"].split()) == held and len(held) == int(r["n_test"]), "Held roster")
        related = set().union(*(members[group[s]] for s in held))
        require(not (related & train), "Connected target in training")
        require(len(train) == int(r["n_train"]), "Training roster")
        require((related - held) <= set(r["excluded"].split()), "Missing companion exclusion")
    require(len(checked) == len(PANELS) * len(REGIONS), "Missing fold")
    return loss, members, design


def summarize(loss, members, design, first, second, excluded=None, whole=True):
    """Remove evaluation rows only. Use the original paired forecasts."""
    data = []
    for targets in members.values():
        kept = {t for t in targets if design[t] != excluded}
        if not kept or (whole and kept != targets):
            continue
        data.append(mean(loss[first][t] - loss[second][t] for t in sorted(kept)))
    return len(data), sum(x < 0 for x in data), mean(data)


def evaluate():
    loss, members, design = read_design(rows("results/predictions.csv"), rows("folds.csv"))
    split = [sorted(ids) for ids in members.values() if len({design[i] for i in ids}) > 1]
    print("Groups spanning regions", sorted(split))
    print("Loss change (first minus second), all then omitting regions 0, 1, 2, 3")
    for pair in PAIRS:
        for whole in (True, False):
            print(*pair, "whole groups" if whole else "rows", end="  ")
            for omit in (None, *REGIONS):
                n, wins, change = summarize(loss, members, design, *pair, omit, whole)
                print(f"{change:+.6f} ({wins}/{n})", end="  ")
            print()


if __name__ == "__main__":
    evaluate()
