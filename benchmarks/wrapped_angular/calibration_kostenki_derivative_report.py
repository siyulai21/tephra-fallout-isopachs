"""One fixed 8,192-cell post hoc replay of the unresolved K14 spatial envelope."""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import warnings

import numpy as np

from . import calibration_borshchevo_source as source
from . import calibration_kostenki_derivative as basis
from . import calibration_kostenki_report as original
from . import calibration_kostenki_spacing_archive as archive
from . import calibration_kostenki_spacing_bounds as bound
from . import calibration_kostenki_spacing_geometry as geo
from . import calibration_kostenki_spacing_report as earlier
from .calibration_receipts import require
from .calibration_runs import digest, write_json

PLAN = "92ade649c6e2a0ead2abcc1c5c9d495c4d0ea0b157a9ca8edcd0c1d7c6ed41ad"
PREVIOUS = "248b23b0fbe26b19e4dd3139c2342462c117fbabcc3a1c5034c69963834ce919"
DESTINATION = archive.nominal.DESTINATION/"derivative"
SIZE, THICKNESS, CELLS = 1000, 1.35, 8192


def protocol():
    path = archive.DESTINATION/"receipt.json"
    require(digest(path) == PREVIOUS and digest(DESTINATION/"PLAN.md") == PLAN, "Changed comparison")
    receipt = json.loads(path.read_text())
    require(receipt["protocol"] == archive.protocol() and receipt["implementation"] == digest(Path(earlier.__file__)),
            "Different spacing implementation")
    require(all(digest(path.parent/name) == sha for name, sha in receipt["files"].items()),
            "Changed spacing data")
    scripts = [Path(p) for p in (__file__, basis.__file__)]
    return dict(plan=PLAN, earlier=PREVIOUS, implementation={p.name: digest(p) for p in scripts})


def reference(name):
    with (archive.DESTINATION/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if int(row["radius_m"]) == SIZE
                and float(row["thickness_cm"]) == THICKNESS]


def consistency(inner, outer):
    for side in ("left", "right"):
        require(inner["minus_"+side] >= float(outer["minus_"+side])-1.e-9
                and inner["plus_"+side] <= float(outer["plus_"+side])+1.e-9, "Unexpected envelope expansion")
    require(inner["minimum_survival"] >= float(outer["minimum_survival"])-1.e-9
            and inner["maximum_survival"] <= float(outer["maximum_survival"])+1.e-9, "Non-nested result")
    return "high" if inner["maximum_survival"] < .025 else "unresolved"


def controls(law, limits, vectors, values):
    indices = earlier.selected(vectors, law.weight)
    result = []
    for i in indices:
        for sign in ("minus", "plus"):
            point = {k: v[i] for k, v in limits.items()}
            y, err = bound.adaptive(law.mean[i], law.sd[i], law.nu[i], THICKNESS, **point, upper=sign == "plus")
            left, right = values[sign+"_left"][i], values[sign+"_right"][i]
            require(left-1.e-9 <= y <= right+1.e-9, "Adaptive check failed")
            result.append(dict(packet_index=i, sign=sign, normal_integral=y, quad_error=err, left=left, right=right))
    prior = reference("controls")
    require(len(result) == len(prior) == 8 and all(x["packet_index"] == int(y["packet_index"])
            and x["sign"] == y["sign"] for x, y in zip(result, prior, strict=True)),
            "Changed scalar control indices")
    return result


def tables():
    spectra = basis.scalar_checks()
    fit = json.loads((archive.DESTINATION/archive.FIT).read_text())
    config = fit["train_geometry"]
    continuation = basis.geo.Continuation(config["mode"], config["inner_radius_km"], tuple(config["upwind_variance"]))
    radius = fit["geometry_checks"]["radius"]
    derivatives = list(basis.validate(radius, fit["axis"], continuation))
    require(len(derivatives) == 384, "Missing gradient checks")
    law, vectors, disks, _ = earlier.load(archive.DESTINATION)
    step, limits = basis.improve(radius, vectors, law, disks[SIZE])
    modified = dict(disks)
    modified[SIZE] = limits
    tested = [r for r in geo.probes(vectors, law, fit["sites"], modified) if r["radius_m"] == SIZE]
    require(len(tested) == 8, "Missing off-centre sites")
    old, = reference("survival")
    require(old["status"] == "unresolved" and int(old["cells"]) == CELLS, "Wrong starting result")
    components, sums, widths = bound.sums(law, limits, THICKNESS, CELLS)
    checks = controls(law, limits, vectors, components)
    lo, hi = bound.b.widened(sums["minus_left"], sums["plus_right"])
    answer = dict(radius_m=SIZE, thickness_cm=THICKNESS, cells=CELLS, **sums, **widths,
                  minimum_survival=lo, maximum_survival=hi)
    answer.update(status=consistency(answer, old),
                  earlier_minimum=float(old["minimum_survival"]), earlier_maximum=float(old["maximum_survival"]))
    single = bound.one_bed(law, vectors, THICKNESS)
    saved = reference("probes")
    require(len(saved) == len(tested), "Missing probe results")
    for site, prior in zip(tested, saved, strict=True):
        i = site["site"]
        y = single[i]
        require(int(prior["site"]) == i and abs(float(prior["single"])-y) <= 1.e-9 and lo <= y <= hi,
                "Inconsistent one-bed check")
        site.update(single=y, lower_slack=y-lo, upper_slack=hi-y)
    summary = []
    for key, value in dict(step=step, **limits).items():
        previous = np.full_like(step, basis.disk.basis_change(radius)) if key == "step" else disks[SIZE][key]
        summary.append(dict(term=key, mean=law.weight@value, earlier_mean=law.weight@previous,
                            maximum=value.max(), earlier_maximum=previous.max(),
                            smallest_improvement=(previous-value).min()))
    return dict(spectra=spectra, derivatives=derivatives, survival=[answer], controls=checks,
                probes=tested, limits=summary)


def report(out, verify):
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    try:
        require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
                "Use one BLAS thread")
        identity = source.identity()
        require(identity["commit"] == source.PRODUCTION, "Use the production snapshot")
        spec = protocol()
        with warnings.catch_warnings(record=True) as alerts:
            warnings.simplefilter("always")
            data = tables()
        hashes = {}
        for name, rows in data.items():
            p = out/(name+".csv")
            body = original.encode(rows)
            if not verify:
                p.write_bytes(body)
            require(p.read_bytes() == body, f"Changed {name}")
            hashes[p.name] = digest(p)
        checks = dict(study=spec, engine=identity, files=hashes, counts={k: len(v) for k, v in data.items()},
                      warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in alerts])
        receipt = out/"receipt.json"
        if not verify:
            write_json(receipt, checks)
        require(json.loads(receipt.read_text()) == checks, "Changed derivative receipt")
        return data["survival"][0]
    except Exception as exc:
        if not verify:
            write_json(out/"failure.json", dict(failure=f"{type(exc).__name__}: {exc}", status="unresolved"))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--produce", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(report(args.output, args.verify))
