"""Independent control arithmetic, row selection and archive comparison.

Run from any directory with CPython and pyproj. Shared file authentication
is delegated to the main replay. This check uses scalar geodesics, sorts
the full candidate list, and uses unscaled reciprocal squared distances.
It is a check on the real measurements, not an alternate model for extreme
floating-point ranges. It raises on an unavailable or invalid pair.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import median
import subprocess

from pyproj import Geod

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEOD = Geod(ellps="WGS84")
NAMES = ("input", "report.json", "partitions.json", "heldout.csv.gz")


def original():
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    for slug, case in manifest["cases"].items():
        files = {}
        for key in NAMES:
            row = case[key]
            path = ROOT / row["path"]
            data = path.read_bytes() if path.is_file() else b""
            historical = HERE / "baseline" / row["path"]
            if slug == "tambora" and key != "input":
                historical = ROOT / "data/audits/tambora-1815/legacy" / key
            if sha256(data).hexdigest() != row["sha256"] and historical.is_file():
                data = historical.read_bytes()
            if sha256(data).hexdigest() != row["sha256"]:
                blob = manifest["commit"] + ":" + row["path"]
                data = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT)
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed source {slug} {key}")
            files[key] = data
        yield slug, files


def later(slug, table, folder):
    files = {"input": Path(table).read_bytes()}
    files.update({name: (Path(folder) / name).read_bytes() for name in NAMES[1:]})
    wanted = {k: sha256(data).hexdigest() for k, data in files.items()}
    candidates = []
    for receipt in (HERE / "additional").glob("*/receipt.json"):
        if json.loads(receipt.read_bytes())["additional_cases"] == {slug: wanted}:
            candidates.append(receipt.parent)
    if len(candidates) != 1:
        raise ValueError(f"{slug} requires one exact digest match")
    return candidates[0], [(slug, files)]


def position(row):
    x, y = float(row["Lon"]), float(row["Lat"])
    return (0. if abs(y) == 90. else (-180. if x == 180. else x)), y


def point(row, allow_minimum):
    return ((row.get("Pseudo") or "").strip().lower() not in ("yes", "1", "true", "1.0")
            and (row.get("Kind") or "measurement").strip().lower() == "measurement"
            and (allow_minimum or not (row.get("Reported_lower_limit_cm") or "").strip()))


def locations(rows):
    by_site = defaultdict(list)
    for r in rows:
        by_site[position(r)].append(float(r["Thickness"]))
    means = {xy: (math.fsum(zs)/len(zs), math.fsum(map(math.log, zs))/len(zs))
             for xy, zs in by_site.items()}
    return means


def estimate(site, means):
    if not means:
        raise ValueError("No eligible training location")
    distances = sorted((GEOD.inv(*site, *xy)[2], *stats) for xy, stats in means.items())
    limit = distances[min(len(distances), 15)-1][0] + .000001 if distances[0][0] else 0.
    nearest = [(1/d**2 if d else 1, z, logz) for d, z, logz in distances if d <= limit]
    total = math.fsum(weight for weight, _, _ in nearest)
    return dict(neighbours=len(nearest), locations=len(means), nearest_m=distances[0][0],
                last_m=distances[len(nearest)-1][0],
                effective_k=total**2/math.fsum(w**2 for w, _, _ in nearest),
                arithmetic_cm=math.fsum(w*z for w, z, _ in nearest)/total,
                geometric_cm=math.exp(math.fsum(w*ln for w, _, ln in nearest)/total),
                constant_cm=math.exp(median(z[1] for z in means.values())))


def check(folder, packets):
    pending = {}
    with gzip.open(folder / "pairs.csv.gz", "rt") as source:
        for row in csv.DictReader(source):
            key = row["slug"], row["design"]+"-"+row["fold"], int(row["row_id"]), row["policy"]
            if key in pending or row["invalid"]:
                raise ValueError(f"Duplicate or unavailable {key}")
            pending[key] = row
    count = len(pending)
    for slug, raw in packets:
        table = csv.DictReader(io.StringIO(raw["input"].decode("utf-8-sig")))
        fields = dict(enumerate(table, 2))
        forecasts = csv.DictReader(io.StringIO(gzip.decompress(raw["heldout.csv.gz"]).decode()))
        wrapped = {(r["design"]+"-"+r["fold"], int(r["row_id"])): r for r in forecasts}
        for label, ids in json.loads(raw["partitions.json"]).items():
            for policy in ("measured", "fitted"):
                by_location = locations(fields[i] for i in ids["train"] if point(fields[i], policy == "fitted"))
                for i in ids["test"]:
                    target = fields[i]
                    if not point(target, False):
                        continue
                    key = slug, label, i, policy
                    stored = pending.pop(key)
                    values = estimate(position(target), by_location)
                    values["measured_cm"] = float(target["Thickness"])
                    for method in ("primary", "bed"):
                        values[method+"_cm"] = float(wrapped[label, i][method+"_median_cm"])
                    for name, value in values.items():
                        if not math.isclose(value, float(stored[name]), rel_tol=1e-10):
                            raise ValueError(f"{key} {name} {value} versus {stored[name]}")
    if pending or not count:
        raise ValueError(f"Source and forecasts do not align, {len(pending)} extra pairs")
    print(f"Confirmed {count} rows in {folder.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--additional", nargs=3, metavar=("SLUG", "INPUT", "FOLDER"))
    options.add_argument("--published", metavar="SLUG")
    args = parser.parse_args()
    if args.additional:
        check(*later(*args.additional))
    elif args.published:
        registry = json.loads((ROOT / "data/datasets.json").read_bytes())["datasets"]
        item, = [row for row in registry if row["slug"] == args.published]
        location = ROOT / "eruptions" / args.published / "results/wrapped-angular-covariance"
        check(*later(args.published, ROOT / "data" / item["file"], location))
    else:
        check(HERE, original())
