"""Recover the historical training covariances needed for arbitrary section locations."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import warnings

import numpy as np

from . import calibration_borshchevo_archive as b5
from . import calibration_borshchevo_fold as fold
from . import calibration_borshchevo_source as source
from . import calibration_kostenki_archive as nominal
from . import calibration_kostenki_report as original
from . import calibration_kostenki_spacing_bounds as bounds
from . import calibration_kostenki_spacing_geometry as location
from .calibration_receipts import require
from .calibration_runs import digest, version_record, write_json

DESTINATION = nominal.DESTINATION/"spacing"
PLAN = "2bdfeb9d3f1358d8a1ad7c7bf44f575445bef055d432ca47a721ed73933fab28"
RECEIPT = "f3fe7eec512e5ccbd9015fc2ab019800d833ec1adff355b587522af0f02ad95b"
FIT = "fit.json"
ARRAYS = "positions.npz"


def protocol():
    receipt = nominal.DESTINATION/"receipt.json"
    require(digest(DESTINATION/"PLAN.md") == PLAN and digest(receipt) == RECEIPT, "Changed K14 comparison")
    meta = json.loads(receipt.read_text(encoding="utf-8"))
    require(meta["plan"] == nominal.protocol() and meta["implementation"] == digest(Path(original.__file__)),
            "Changed nominal protocol or analysis")
    require(all(digest(nominal.DESTINATION/k) == v for k, v in meta["files"].items()),
            "Missing or changed nominal evidence")
    paths = [Path(p) for p in (__file__, bounds.__file__, location.__file__)]
    return dict(plan=PLAN, nominal=RECEIPT, scripts={p.name: digest(p) for p in paths})


def assignments(vectors, base):
    require(np.array_equal(vectors["shape"], base["shape"]) and np.array_equal(vectors["noise"], base["noise"])
            and np.array_equal(vectors["fraction"], base["fraction"]), "Changed posterior ordering")
    for key in ("group", "shape", "noise", "fraction"):
        require(base[key].shape == (8192,), "Incomplete component indexing")


def checked(record, vectors):
    require(record["spacing"] == protocol() and record["geometry_sha256"] ==
            source.array_digest(sorted(vectors.items())), "Changed study or position arrays")
    nominal.check_fit(record, nominal.previous())
    law, base = original.load(nominal.DESTINATION)
    previous = json.loads((nominal.DESTINATION/nominal.FIT).read_text())
    require(record["array_identity"] == previous["array_identity"] and record["checks"] == previous["checks"]
            and record["section_index"] == previous["section_index"], "Changed nominal calculation")
    assignments(vectors, base)
    xy, sites = location.positions(record["vent"], nominal.POINT)
    require(np.array_equal(xy, vectors["xy"]) and sites == record["sites"], "Probe roster differs")
    metric = [1./record["axis"], record["axis"]]
    meta = record["geometry_checks"]
    require(abs(np.linalg.norm(xy[0]*metric)-meta["radius"]) < 1.e-9 and meta["training"] == 130,
            "Wrong chart distance or training set")
    require(all(vectors[k].shape == (8192, 25) for k in ("direct_mean", "diagonal", "center"))
            and all(vectors[k].shape == (8192, 4) for k in ("distance_alpha", "distance_lambda"))
            and all(vectors[k].shape == (25,) for k in ("mean_errors", "variance_errors")),
            "Missing conditional diagnostics")
    disk, residuals = location.compile_bounds(vectors, law, meta)
    probes = location.probes(vectors, law, sites, disk)
    return law, disk, probes, residuals


def run(root, out, preflight):
    out.mkdir(parents=True, exist_ok=False)
    record = dict(status="started")
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        try:
            require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "MKL_NUM_THREADS")), "Use one BLAS thread")
            record["spacing"] = protocol()
            record["study"] = nominal.protocol()
            expected = nominal.previous()
            original.load(nominal.DESTINATION)
            train, test, original_fit = fold.reconstruct(root)
            b5.verified(preflight, dict(original_fit, protocol=record["study"]["fold"]))
            require(original_fit["commit"] == source.PRODUCTION and original_fit["matches_report"],
                    "Run only on production snapshot")
            j = nominal.locate(root, test, original_fit)
            xy, sites = location.positions(original_fit["vent"], nominal.POINT)
            require(np.linalg.norm(test.xy[j]-xy[0]) <= 1.e-8, "Changed nominal location")
            record.update(original_fit, status="fold-verified", section_index=j, sites=sites,
                          engine=version_record(original_fit["default"]))
            write_json(out/FIT, record)
            _, posterior = fold.fit(train, test, record)
            nominal.check_fit(record, expected)
            arrays, probability = nominal.extract(posterior, test.xy[j])
            record.update(model_cdf=probability, array_identity=source.array_digest(sorted(arrays.items())))
            _, checks = nominal.replay(record, arrays)
            previous = json.loads((nominal.DESTINATION/nominal.FIT).read_text())
            require(previous["array_identity"] == record["array_identity"] and previous["checks"] == checks,
                    "Changed nominal arrays before spatial evaluation")
            record.update(status="nominal-verified", checks=checks, axis=float(posterior.axis))
            write_json(out/FIT, record)
            vectors, checks = location.joint(posterior, xy)
            record.update(geometry_sha256=source.array_digest(sorted(vectors.items())), geometry_checks=checks)
            _, _, _, agreement = checked(record, vectors)
            np.savez_compressed(out/ARRAYS, **vectors)
            record.update(status="complete", disk_agreement=agreement, file_sha256=digest(out/ARRAYS))
        except Exception as exc:
            record["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["warnings"] = [dict(category=w.category.__name__, message=str(w.message)) for w in alerts]
            write_json(out/FIT, record)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    opts = parser.parse_args()
    run(opts.root, opts.output, opts.preflight)
