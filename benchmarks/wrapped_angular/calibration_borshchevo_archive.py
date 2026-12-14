"""Generate one fold on either pinned numerical snapshot, after both prefit checks."""

from argparse import ArgumentParser
from math import fsum
import json
import os
from pathlib import Path
import warnings

import numpy as np

from . import calibration_borshchevo_fold as fold
from . import calibration_borshchevo_geometry as geo
from . import calibration_borshchevo_probability as probability
from . import calibration_borshchevo_source as source
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, version_record, write_json

DESTINATION = STUDY/"borshchevo"
METADATA = "fit.json"
MARGINALS = "marginals.npz"
PLAN = "7a2724493e680cdeebfa7f5a63d04f9175e33db9363253100196e18ca7f8b3f3"
ENVELOPE = "43ed333296282d5df15ead674b4f880c9db9b5284abe6bf6f51347d01018f4b6"
SOURCE = "965fc03a381ac05e59410ac1451a48020cee328385902045460afbd7cc6e2b3e"


def protocol():
    require(digest(DESTINATION/"PLAN.md") == PLAN and digest(DESTINATION/"ENVELOPE.md") == ENVELOPE
            and digest(DESTINATION/"SOURCE.md") == SOURCE,
            "Changed Borshchevo comparison plan")
    require(digest(STUDY/fold.CROSSWALK) == fold.IDENTITY[fold.CROSSWALK], "Changed historical crosswalk")
    paths = [Path(p) for p in (__file__, fold.__file__, geo.__file__, probability.__file__, source.__file__)]
    return dict(plan=PLAN, envelope=ENVELOPE, source=SOURCE, inputs=fold.IDENTITY,
                scripts={p.name: digest(p) for p in paths})


def model_cdf(law):
    """Use the production CDF and separately record its original weight scale."""
    return np.stack([law.cdf(np.log(t)) for t in probability.READINGS], axis=0)


def evaluate(deposit, posterior, test, record):
    xy, sites = geo.positions(record["vent"], record["origin"])
    j = record["target_index"]
    np.testing.assert_allclose(xy[0], test.xy[j], rtol=0., atol=1.e-10)
    axis = posterior.axis
    u = xy[0]*[1./axis, axis]
    np.testing.assert_allclose(u, [sites[0][k] for k in ("east_km", "north_km")], rtol=0., atol=1.e-10)
    params, spectrum = geo.summaries(posterior, u)
    n = len(posterior.data.xy)
    radius = float(np.linalg.norm(u))
    regional = deposit.regional.distribution(xy)
    other = posterior.distribution(xy)
    bed = posterior.distribution(xy, True, test.log_sd[j])
    np.testing.assert_array_equal(posterior.weights, bed.weights)
    np.testing.assert_array_equal(posterior.weights, regional.weights)
    np.testing.assert_array_equal(posterior.weights, other.weights)
    mean_error = float(np.max(np.abs(regional.means-other.means)))
    variance_error = float(np.max(np.abs(regional.variances-other.variances)))
    require(max(mean_error, variance_error) < probability.CDF_ERROR, "Latent posterior disagreement")
    record.update(sites=sites, spectral_moments=spectrum, axis=float(axis), radius=radius, training_count=n,
                  weight_total=fsum(posterior.weights), latent_mean_error=mean_error,
                  latent_variance_error=variance_error)
    arrays = dict(params, weights=posterior.weights, xy=xy)
    for field, law in zip(geo.FIELDS, (bed, regional), strict=True):
        arrays[field+"_mean"] = law.means
        arrays[field+"_variance"] = law.variances
        arrays[field+"_cdf"] = model_cdf(law)
        for key, value in geo.limits(params, radius, n, field).items():
            arrays[field+"_"+key] = value
    return arrays


def preflight(root, folder):
    folder.mkdir(parents=True, exist_ok=True)
    _, _, record = fold.reconstruct(root)
    record["protocol"] = protocol()
    target = folder/(record["commit"]+".json")
    require(not target.exists(), "Use a new preflight directory")
    write_json(target, record)
    print(record["commit"], "matches report", record["matches_report"], "fold verified")


def verified(folder, expected):
    for revision in source.SOURCES:
        record = json.loads((folder/(revision+".json")).read_text())
        source.verify_identity(record)
        require(record["commit"] == revision and record["protocol"] == protocol(), "Wrong preflight edition")
        for key in ("source_files", "source_sha256", "engine_sha256", "commit", "default", "matches_report"):
            del record[key]
        for key, value in record.items():
            require(expected[key] == value, f"Preflight disagreement at {key}")
        require(set(expected)-set(record) == {"commit", "source_files", "source_sha256", "engine_sha256",
                                              "default", "matches_report"}, "Incomplete preflight")


def run(root, work, preflight_folder):
    work.mkdir(parents=True, exist_ok=False)
    record = {"status": "started"}
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        try:
            record["protocol"] = protocol()
            variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            require(all(os.environ.get(key) == "1" for key in variables), "Use one BLAS thread")
            train, test, original = fold.reconstruct(root)
            verified(preflight_folder, dict(original, protocol=record["protocol"]))
            record.update(original, engine=version_record(original["default"]), status="fold-verified")
            write_json(work/METADATA, record)
            deposit, posterior = fold.fit(train, test, record)
            record["status"] = "fit-checked"
            write_json(work/METADATA, record)
            arrays = evaluate(deposit, posterior, test, record)
            record["array_identity"] = source.array_digest(sorted(arrays.items()))
            np.savez_compressed(work/MARGINALS, **arrays)
            record.update(status="complete", marginal_sha256=digest(work/MARGINALS))
        except Exception as exc:
            record.update(failure=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["warnings"] = [dict(category=a.category.__name__, message=str(a.message)) for a in alerts]
            write_json(work/METADATA, record)
    print("Verified the archived 55 forecasts and saved the 33 site marginals",
          "with", len(record["warnings"]), "warnings")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Reference data root")
    parser.add_argument("--preflight", type=Path, required=True, help="Directory of prefit checks")
    parser.add_argument("--work", type=Path, help="Fit into a new directory after checking both prefit records")
    args = parser.parse_args()
    if args.work is None:
        preflight(args.root, args.preflight)
    else:
        run(args.root, args.work, args.preflight)
