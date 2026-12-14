"""Match archived Helens measurements and diagnose training support.

Descriptive follow-up to the frozen 29-case analysis. No new fitting.
Does not import, tune or score a later candidate model.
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
from statistics import fmean, median, quantiles
import subprocess

from pyproj import Geod

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "mount-st-helens-1980"
NEW = HERE / "additional" / (SLUG + "-220e8829c503")
ARCHIVE = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
WGS = Geod(ellps="WGS84")
DESIGNS = ("geographic", "quadrants", "distal")
FORECASTS = ("bed", "primary", "arithmetic", "geometric", "measured_geometric")
METRICS = ("mean_abs_log", "mean_log", "below_half", "above_twice", "mean_abs_cm")


def table(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for row in records:
        if row.keys() != records[0].keys():
            raise ValueError("Missing or extra column")
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode()


def save(outputs, out, verify):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = out / name
        if verify:
            if path.read_bytes() != content:
                raise ValueError(f"Mismatch at {path}")
        else:
            temp = path.with_suffix(".tmp")
            temp.write_bytes(content)
            temp.replace(path)
    print(out, "verified" if verify else "written")


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def sources(archive):
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    old, new = {}, {}
    for key, rec in manifest["cases"][SLUG].items():
        local = ROOT / rec["path"]
        raw = local.read_bytes() if local.is_file() else b""
        historical = HERE / "baseline" / rec["path"]
        if sha256(raw).hexdigest() != rec["sha256"] and historical.is_file():
            raw = historical.read_bytes()
        if sha256(raw).hexdigest() != rec["sha256"]:
            ref = manifest["commit"]+":"+rec["path"]
            raw = subprocess.check_output(["git", "cat-file", "blob", ref], cwd=ROOT)
        if sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError("Old edition mismatch")
        old[key] = raw
    current = json.loads((NEW / "receipt.json").read_bytes())["additional_cases"][SLUG]
    for key, expected in current.items():
        source = ROOT / "data/inputs" / (SLUG+"-reinspection-fitting.csv") if key == "input" else archive / key
        new[key] = source.read_bytes()
        if sha256(new[key]).hexdigest() != expected:
            raise ValueError(f"Revision mismatch at {key}")
    rows = [dict(enumerate(csv_rows(r["input"]), 2)) for r in (old, new)]
    if [len(r) for r in rows] != [180, 206] or len({r["EvidenceID"] for r in rows[1].values()}) != 206:
        raise ValueError("Input count or ID mismatch")
    for idx, first in rows[0].items():
        later = rows[1][idx]
        if (first["Kind"] != "measurement" or not float(first["Thickness"]) > 0 or
                later["Reported_lower_limit_cm"] or any(later[k] != first[k] for k in first)):
            raise ValueError(f"Inconsistent legacy observation {idx}")
    return rows[1], [json.loads(r["partitions.json"]) for r in (old, new)]


def predictions(folder, rows, splits):
    key = "pairs.csv.gz"
    raw = gzip.decompress((folder / key).read_bytes())
    expected = json.loads((folder / "receipt.json").read_bytes())["uncompressed_sha256"][key]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Inconsistent IDW pair table")
    pair = {}
    for r in csv_rows(raw):
        if r["slug"] != SLUG:
            continue
        idx = int(r["row_id"])
        item = r["design"], idx, r["policy"]
        block = splits[r["design"]+"-"+r["fold"]]
        if (r["status"] != "passed" or r["invalid"] or item in pair or idx > 181
                or r["code"] != rows[idx]["EvidenceID"] or idx not in block["test"]
                or float(r["measured_cm"]) != float(rows[idx]["Thickness"])):
            raise ValueError(f"Unverified match at {item}")
        pair[item] = r
    wanted = {(label.split("-")[0], idx, policy) for label, split in splits.items()
              for idx in split["test"] if idx <= 181 for policy in ("fitted", "measured")}
    if set(pair) != wanted:
        raise ValueError("Incomplete forecast set")
    return pair


def distance_m(target, other):
    """Return geodesic metres. Inputs are WGS84 decimal-degree positions."""
    return WGS.inv(float(target["Lon"]), float(target["Lat"]), float(other["Lon"]), float(other["Lat"]))[2]


def nearest(rows, target, ids):
    return min((distance_m(target, rows[i]), i) for i in ids)


def measurement(target, reference):
    return float(target["Thickness"])/float(reference["Thickness"])


def contrast(ratio):
    return "over_2" if ratio > 2 or ratio < .5 else "within_2"


def fields(piece):
    if piece is None:
        return {k: None for k in ("fold", "train", "train_measured", "locations", "radial", "hull",
                                  "nearest_any_id", "nearest_any_km", "nearest_measured_id", "nearest_measured_km",
                                  "target_over_nearest", "contrast", *(k+"_cm" for k in FORECASTS))}
    return piece


def arm(rows, design, idx, blocks, forecasts):
    fit = forecasts.get((design, idx, "fitted"))
    if fit is None:
        return fields(None), None
    direct = forecasts[design, idx, "measured"]
    label = design+"-"+fit["fold"]
    train = set(blocks[label]["train"])
    old = {i for i in train if i <= 181}
    any_m, j = nearest(rows, rows[idx], train)
    distance, i = nearest(rows, rows[idx], old)
    if (not math.isclose(distance, float(direct["nearest_m"]), rel_tol=1e-10)
            or fit["fold"] != direct["fold"] or fit["bed_cm"] != direct["bed_cm"]):
        raise ValueError(f"Changed nearest neighbour or forecast for {design}-{idx}")
    ratio = measurement(rows[idx], rows[i])
    results = dict(fold=int(fit["fold"]), train=len(train), train_measured=len(old),
                   locations=int(fit["locations"]), radial=fit["radial"], hull=fit["hull"],
                   nearest_any_id=rows[j]["EvidenceID"], nearest_any_km=any_m/1000,
                   nearest_measured_id=rows[i]["EvidenceID"], nearest_measured_km=distance/1000,
                   target_over_nearest=ratio, contrast=contrast(ratio),
                   **{k+"_cm": float(fit[k+"_cm"]) for k in FORECASTS[:-1]},
                   measured_geometric_cm=float(direct["geometric_cm"]))
    return fields(results), train


def station_rows(rows, parts):
    prior = predictions(HERE, rows, parts[0])
    later = predictions(NEW, rows, parts[1])
    output, blocks = [], {}
    for design in DESIGNS:
        section = []
        for idx in range(2, 182):
            first, a = arm(rows, design, idx, parts[0], prior)
            second, b = arm(rows, design, idx, parts[1], later)
            if a is None and b is None:
                continue
            status = ("revision_only" if a is None else "old_only" if b is None else
                      ("same_label" if first["fold"] == second["fold"] else "changed_label"))
            key = (design, first["fold"], second["fold"])
            entry = blocks.setdefault(key, (a, b, []))
            if entry[:2] != (a, b):
                raise ValueError("Training set changes within one paired fold")
            entry[2].append(idx)
            target = rows[idx]
            # This comparison can include a fellow test site and is never a predictor.
            d, j = nearest(rows, target, (i for i in range(2, 182) if i != idx))
            ratio = measurement(target, rows[j])
            section.append(dict(design=design, row_id=idx, code=target["EvidenceID"], status=status,
                                lon=target["Lon"], lat=target["Lat"], measured_cm=float(target["Thickness"]),
                                all_sites_nearest_id=rows[j]["EvidenceID"], all_sites_nearest_km=d/1000,
                                target_over_all_sites_nearest=ratio, all_sites_contrast=contrast(ratio),
                                **{"old_"+k: v for k, v in first.items()},
                                **{"new_"+k: v for k, v in second.items()}))
        bounds = quantiles((r["new_nearest_measured_km"] for r in section if r["new_fold"] is not None),
                           n=4, method="inclusive")
        for r in section:
            distance = r["new_nearest_measured_km"]
            r["distance_quartile"] = None if distance is None else 1+sum(distance > d for d in bounds)
        output.extend(section)
    return output, blocks


def report_blocks(rows, blocks):
    def codes(ids):
        return "|".join(rows[i]["EvidenceID"] for i in sorted(ids))
    out = []
    for (design, k, j), (a, b, targets) in blocks.items():
        matched = a is not None and b is not None
        before = a or set()
        after = {i for i in b or set() if i <= 181}
        new = {i for i in b or set() if i > 181}
        minima = {i for i in new if rows[i]["Reported_lower_limit_cm"]}
        intervals = {i for i in new if rows[i]["Kind"] == "interval"}
        if minima & intervals or minima | intervals != new:
            raise ValueError("Revision classification changed")
        out.append(dict(design=design, old_fold=k, new_fold=j, targets=len(targets),
                        legacy_old=len(before) if a else None, legacy_new=len(after) if b else None,
                        retained=len(before & after) if matched else None,
                        removed=len(before-after) if matched else None, added=len(after-before) if matched else None,
                        new_minima=len(minima), new_intervals=len(intervals), target_ids=codes(targets),
                        retained_ids=codes(before & after) if matched else None,
                        removed_ids=codes(before-after) if matched else None, added_ids=codes(after-before) if matched else None,
                        new_minimum_ids=codes(minima), new_interval_ids=codes(intervals)))
    return out


def labels(row):
    yield "all", "all"
    yield "membership", row["status"]
    if row["new_fold"] is None:
        return
    yield "new_fold", row["new_fold"]
    yield "locations", "under_15" if row["new_locations"] < 15 else "at_least_15"
    for key in ("new_hull", "new_radial", "new_contrast", "distance_quartile", "all_sites_contrast"):
        yield key, row[key]
    if row["old_fold"] is not None:
        yield "transition", f"{row['old_fold']}_to_{row['new_fold']}"


def summary(records):
    groups = defaultdict(list)
    for r in records:
        population = "matched" if r["status"] in ("same_label", "changed_label") else r["status"]
        for key, value in labels(r):
            groups[r["design"], population, key, value].append(r)
    out = []
    for (design, pop, group, label), rows in groups.items():
        for arm_name in ("old", "new"):
            if rows[0][arm_name+"_fold"] is None:
                continue
            d = [r[arm_name+"_nearest_measured_km"] for r in rows]
            data = dict(design=design, targets=pop, group=group, label=label, arm=arm_name, n=len(rows),
                        nearest_measured_km_min=min(d), nearest_measured_km_median=median(d),
                        nearest_measured_km_max=max(d))
            for method in FORECASTS:
                key = arm_name+"_"+method+"_cm"
                v = [math.log(r[key]/r["measured_cm"]) for r in rows]
                data.update({method+"_"+m: result for m, result in zip(METRICS, (
                    fmean(map(abs, v)), fmean(v), sum(r[key] < .5*r["measured_cm"] for r in rows),
                    sum(r[key] > 2*r["measured_cm"] for r in rows), fmean(abs(r[key]-r["measured_cm"]) for r in rows)
                ), strict=True)})
            out.append(data)
    return out


def render(archive):
    rows, parts = sources(archive)
    targets, folds = station_rows(rows, parts)
    results = {"targets.csv": table(targets), "folds.csv": table(report_blocks(rows, folds)),
               "summary.csv": table(summary(targets))}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    save(render(args.archive), HERE / "helens-matched", args.verify)
