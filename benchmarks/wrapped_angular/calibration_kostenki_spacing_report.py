"""Replay section-spacing bounds, finite probes and fixed-threshold decisions."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from shutil import copyfile
import warnings

import numpy as np

from . import calibration_kostenki_bounds as base
from . import calibration_kostenki_report as original
from . import calibration_kostenki_spacing_archive as archive
from . import calibration_kostenki_spacing_bounds as bounds
from . import calibration_kostenki_spacing_geometry as geo
from .calibration_receipts import require
from .calibration_runs import digest, write_json


def selected(vectors, weights):
    """Highest component weight at each represented (sigma, f, length)."""
    grouped = {}
    for i, key in enumerate(zip(vectors["noise"], vectors["fraction"], vectors["length"], strict=True)):
        if key not in grouped or weights[i] > weights[grouped[key]]:
            grouped[key] = i
    return [grouped[k] for k in sorted(grouped)]


def load(root):
    record = json.loads((root/archive.FIT).read_text())
    path = root/archive.ARRAYS
    require(record["status"] == "complete" and "failure" not in record and record["file_sha256"] == digest(path),
            "Incomplete or modified archive")
    with np.load(path, allow_pickle=False) as file:
        vectors = dict(file)
    law, limits, probes, agreement = archive.checked(record, vectors)
    require(record["disk_agreement"] == agreement, "Changed geometry checks")
    return law, vectors, limits, probes


def compare_grids(rows):
    with (archive.nominal.DESTINATION/"grids.csv").open(encoding="utf-8", newline="") as stream:
        reference = {(float(r["thickness_cm"]), int(r["cells"])): r for r in csv.DictReader(stream)}
    own = {(r["thickness_cm"], r["cells"]): r for r in rows if r["radius_m"] == 0}
    require(own.keys() == reference.keys(), "Unexpected zero-radius refinements")
    maximum = max(abs(row[k]-float(reference[j][k])) for j, row in own.items()
                  for k in ("minus_left", "minus_right", "plus_left", "plus_right"))
    require(maximum <= base.TOL, "Changed nominal envelopes")
    return maximum


def decisions(results):
    out = []
    for t in base.READINGS:
        series = [r for r in results if r["thickness_cm"] == t]
        require([r["radius_m"] for r in series] == list(geo.RADII), "Missing or reordered disk")
        for a, b in zip(series, series[1:]):
            bounds.check_growth(a, b)
        directions = {r["status"] for r in series if r["status"] != "unresolved"}
        require(len(directions) <= 1, "Contradictory universal directions")
        sizes = [r["radius_m"] for r in series if r["status"] != "unresolved"]
        out.append(dict(thickness_cm=t, direction=next(iter(directions), "unresolved"),
                        largest_resolved_m=max(sizes, default=None), count=len(sizes)))
    for size in geo.RADII:
        series = [row for row in results if row["radius_m"] == size]
        for a, b in zip(series, series[1:]):
            require(a["plus_right"]+base.TOL >= b["plus_left"]
                    and a["minus_right"]+base.TOL >= b["minus_left"], "Survival increased with threshold")
    return out


def probes(sites, predictions, envelope):
    rows = []
    for site, estimate in zip(sites, predictions, strict=True):
        row = envelope[site["radius_m"]]
        lower, upper = row["minimum_survival"], row["maximum_survival"]
        require(lower <= estimate <= upper, "Sampled single-bed probability outside location envelope")
        rows.append(dict(site=site["site"], radius_m=site["radius_m"], azimuth_deg=site["azimuth_deg"],
                         thickness_cm=row["thickness_cm"], single=estimate, minimum_survival=lower,
                         maximum_survival=upper, lower_slack=estimate-lower, upper_slack=upper-estimate))
    return rows


def disk_data(law, disks):
    out = []
    for size in geo.RADII:
        d = disks[size]
        row = dict(radius_m=size, minimum_sd_margin=float(np.min(law.sd-np.sqrt(d["d2"]))))
        for name, x in d.items():
            row[name+"_maximum"] = float(x.max())
            row[name+"_weighted"] = float(law.weight @ x)
        out.append(row)
    return out


def tables(law, vectors, disk, sites):
    indices = selected(vectors, law.weight)
    results, checks, grids, sampled = [], [], [], []
    for t in base.READINGS:
        envelopes = {}
        for size in geo.RADII:
            item, runs, controls = bounds.evaluate(law, disk[size], size, t, indices)
            envelopes[size] = item
            results.append(item)
            grids.extend(runs)
            for entry in controls:
                i = entry["packet_index"]
                entry["weight"] = law.weight[i]
                for key in ("noise", "fraction", "length"):
                    entry[key] = vectors[key][i]
                checks.append(entry)
        sampled.extend(probes(sites, bounds.one_bed(law, vectors, t), envelopes))
    fixed = decisions(results)
    require(len(checks) == 2*len(indices)*len(results), "Missing scalar control")
    return dict(disks=disk_data(law, disk), sites=sites, survival=results,
                decisions=fixed, grids=grids, probes=sampled, controls=checks)


def report(out, bundle=None):
    root = out if bundle is None else bundle
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        data = tables(*load(root))
        discrepancy = compare_grids(data["grids"])
        inputs = (archive.FIT, archive.ARRAYS)
        names = [*inputs, *(key+".csv" for key in data)]
        if bundle is not None:
            out.mkdir(exist_ok=True, parents=True)
            require(not any((out/f).exists() for f in (*names, "receipt.json")), "Use new output paths")
            for filename in inputs:
                copyfile(bundle/filename, out/filename)
        for key, rows in data.items():
            path = out/(key+".csv")
            body = original.encode(rows)
            if bundle is not None:
                path.write_bytes(body)
            require(path.read_bytes() == body, f"Changed table {key}")
        controls = data["controls"]
        receipt = dict(protocol=archive.protocol(), implementation=digest(Path(__file__)),
                       files={k: digest(out/k) for k in names}, counts={k: len(v) for k, v in data.items()},
                       max_nominal_discrepancy=discrepancy,
                       max_control_overshoot=float(max(max(r["normal_integral"]-r["right"],
                                                            r["left"]-r["normal_integral"], 0.) for r in controls)),
                       max_quadrature_error_estimate=max(r["quad_error"] for r in controls),
                       warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in alerts])
        path = out/"receipt.json"
        if bundle is not None:
            write_json(path, receipt)
        require(json.loads(path.read_text()) == receipt, "Changed replay receipt")
        return data


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    try:
        result = report(args.output, args.bundle)
    except Exception as exc:
        if args.bundle:
            write_json(args.bundle/"spacing-failure.json", {"failure": f"{type(exc).__name__}: {exc}"})
        raise
    print("Checked", {key: len(rows) for key, rows in result.items()})
    for row in result["decisions"]:
        print(row)
