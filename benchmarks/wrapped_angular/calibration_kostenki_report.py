"""Replay the arithmetic-average bounds and distinguish report from bed populations."""

from argparse import ArgumentParser
import csv
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
import warnings

import numpy as np

from . import calibration_kostenki_archive as archive
from . import calibration_kostenki_bounds as b
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json


def load(folder):
    fit = json.loads((folder/archive.FIT).read_text())
    path = folder/archive.ARRAYS
    require(fit["status"] == "complete" and "failure" not in fit and fit["array_sha256"] == digest(path),
            "Missing fit status or damaged sections")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    law, checks = archive.replay(fit, arrays)
    require(checks == fit["checks"], "One-bed replay changed")
    return law, arrays


def control_indices(weights, noise, fraction):
    """One deterministic, highest-weight check within each represented noise pair."""
    best = {}
    for idx, (w, scale, f) in enumerate(zip(weights, noise, fraction, strict=True)):
        key = (scale, f)
        if key not in best or w > weights[best[key]]:
            best[key] = idx
    return [best[key] for key in sorted(best)]


def counts(table):
    eligible = [r for r in table if r["distal"] == "1"]
    require(len({r["row_id"] for r in eligible}) == len(eligible)
            and all(r["fold"] == "3" for r in eligible), "Incomplete distal crosswalk")
    for r in eligible:
        q = float(r["cdf"])
        require(0. <= q <= 1. and r["ambiguous"] == "0"
                and int(r["high"]) == (q > .975) and int(r["low"]) == (q < .025),
                "Changed historical point status")
    require(sum(r["evidence_id"] == archive.KEY for r in eligible) == 1, "Missing section mean")
    output = []
    for group in ("all", "named_land", "site_bed", "site_bed_land"):
        for omitted in (False, True):
            rows = [r for r in eligible if not omitted or r["evidence_id"] != archive.KEY]
            if group == "named_land":
                rows = [r for r in rows if r["trace"] == "named" and r["setting"] == "land"]
            if group.startswith("site_bed"):
                rows = [r for r in rows if r["site_bed"] == "1"]
                if group == "site_bed_land":
                    rows = [r for r in rows if r["setting"] == "land"]
            high = sum(int(r["high"]) for r in rows)
            low = sum(int(r["low"]) for r in rows)
            output.append(dict(group=group, omit_k14=int(omitted), count=len(rows), high=high, low=low,
                               covered=len(rows)-high-low, compiler=sum(r["trace"] == "compiler" for r in rows)))
    return output


def tables(law, arrays):
    indices = control_indices(law.weight, arrays["noise"], arrays["fraction"])
    results, runs, controls = [], [], []
    for t in b.READINGS:
        summary, trace, check = b.evaluate(law, t, indices)
        for entry in check:
            i = entry["packet_index"]
            entry.update(weight=law.weight[i], noise=arrays["noise"][i], fraction=arrays["fraction"][i])
        controls.extend(check)
        runs.extend(trace)
        results.append(summary)
    for k in ("single", "iid_limit", "markov_global", "markov_label", "markov_shared",
              "minus_left", "plus_left"):
        # Unequal grid sizes can reverse same-sided Riemann endpoints.
        compare = k.replace("left", "right")
        require(all(a[compare]+b.TOL >= c[k] for a, c in zip(results, results[1:])),
                "Increasing tail with thickness")
    source = STUDY/archive.fold.CROSSWALK
    require(digest(source) == archive.fold.IDENTITY[archive.fold.CROSSWALK], "Changed source crosswalk")
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 142 and sum(r["distal"] == "1" for r in rows) == 21, "Wrong Campanian roster")
    return dict(survival=results, grids=runs, controls=controls, populations=counts(rows))


def encode(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for entry in rows:
        writer.writerow({k: format(x, ".17g") if isinstance(x, (float, np.floating)) else x
                         for k, x in entry.items()})
    return stream.getvalue().encode()


def report(out, bundle=None):
    path = out if bundle is None else bundle
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        law, arrays = load(path)
        result = tables(law, arrays)
        controls = result["controls"]
        violation = max(max(row["left"]-row["normal_integral"], row["normal_integral"]-row["right"],
                            0.) for row in controls)
        names = [archive.FIT, archive.ARRAYS] + [k+".csv" for k in result]
        if bundle is not None:
            out.mkdir(exist_ok=True, parents=True)
            require(not any((out/name).exists() for name in (*names, "receipt.json")),
                    "Use a fresh destination")
            for name in (archive.FIT, archive.ARRAYS):
                copyfile(bundle/name, out/name)
        for name, rows in result.items():
            dest = out/(name+".csv")
            body = encode(rows)
            if bundle is not None:
                dest.write_bytes(body)
            require(dest.read_bytes() == body, f"Replay changed {name}")
        receipt = dict(plan=archive.protocol(), implementation=digest(Path(__file__)),
                       files={name: digest(out/name) for name in names},
                       counts={name: len(rows) for name, rows in result.items()},
                       maximum_control_violation=float(violation),
                       maximum_quadrature_error_estimate=max(row["quad_error"] for row in controls),
                       warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in alerts])
        dest = out/"receipt.json"
        if bundle is not None:
            write_json(dest, receipt)
        require(json.loads(dest.read_text()) == receipt, "Receipt mismatch")
        return result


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
            write_json(args.bundle/"comparison-failure.json", {"failure": f"{type(exc).__name__}: {exc}"})
        raise
    print("Checked", {key: len(items) for key, items in result.items()})
    for row in result["survival"]:
        print(row["thickness_cm"], row["minimum_survival"], row["maximum_survival"],
              row["single_status"], row["iid_limit_status"], row["all_averages"])
