"""Replay the single-fold Borshchevo comparison and verify all held-out and numerical controls."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import fsum
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from . import calibration_borshchevo_analysis as analysis
from . import calibration_borshchevo_archive as archive
from . import calibration_borshchevo_fold as fold
from . import calibration_borshchevo_geometry as geo
from . import calibration_borshchevo_probability as probability
from . import calibration_borshchevo_source as source
from .calibration_receipts import require
from .calibration_runs import digest, write_json

PARAMETERS = ("scale", "amplitude", "power", "noise", "fraction", "length", "shape",
              "beta_norm", "local_sum", "local_norm")
SECOND = "archive-fit.json"


def metadata(path, revision):
    record = json.loads(path.read_text(encoding="utf-8"))
    require(record["status"] == "complete" and "failure" not in record, "Incomplete comparison")
    require(record["protocol"] == archive.protocol() and record["input_sha256"] == fold.IDENTITY
            and record["commit"] == revision,
            "Source or analysis mismatch")
    source.verify_identity(record)
    return record


def read(directory, revision):
    record = metadata(directory/archive.METADATA, revision)
    path = directory/archive.MARGINALS
    require(record["marginal_sha256"] == digest(path), "Changed site parameters")
    with np.load(path, allow_pickle=False) as file:
        arrays = dict(file)
    require(record["array_identity"] == source.array_digest(sorted(arrays.items())), "Changed numerical arrays")
    return record, arrays


def engines(first, second):
    """The two numerical laws must be the same before interpreting the Borshchevo wall."""
    require(first["commit"] == source.PRODUCTION and second["commit"] == source.REFERENCE,
            "Engine order changed")
    for k in ("array_identity", "posterior", "historical", "held", "train_sha256", "test_sha256", "sites",
              "full_geometry", "train_geometry", "excluded", "minimum", "vent", "origin", "target_index"):
        require(first[k] == second[k], f"Edition mismatch at {k}")
    fold.same(first["replicated"], second["replicated"])
    fold.same(first["summary"], second["summary"])
    fold.validate(second)
    return pd.DataFrame(fold.compare(second["predictions"], first["predictions"]))


def reconstruct(record, arrays):
    forecasts = fold.validate(record)
    original = record["historical"]
    n, j = record["training_count"], record["target_index"]
    require(n == len(original["train"]) == 130 and len(record["excluded"]) == 35
            and forecasts[j]["row_id"] == fold.ROW and record["origin"] == list(fold.ORIGIN),
            "Wrong training or target identity")
    sites = record["sites"]
    ids = [site["site"] for site in sites]
    require(len(set(ids)) == len(sites) == 33 and ids[0] == "nominal", "Wrong probe roster")
    xy, checks = geo.positions(record["vent"], record["origin"])
    fold.same(sites, checks, "locations")
    np.testing.assert_allclose(xy, arrays["xy"], rtol=0., atol=1.e-9)
    radius = np.linalg.norm(xy[0]*[1./record["axis"], record["axis"]])
    require(abs(radius-record["radius"]) <= 1.e-9 and 0. < radius < 2300., "Changed vent radius")
    require(record["weight_total"] == fsum(arrays["weights"]) and len(arrays["weights"]) == 8192
            and max(record["latent_mean_error"], record["latent_variance_error"]) < probability.CDF_ERROR,
            "Bad mixture size, latent check or weight sum")
    params = {k: arrays[k] for k in PARAMETERS}
    base = {"xy", "weights", *PARAMETERS}
    require(all(v.shape == (8192,) and np.isfinite(v).all() for v in params.values()),
            "Incomplete component summaries")
    tables = defaultdict(list)
    for field in geo.FIELDS:
        limits = geo.limits(params, record["radius"], n, field)
        for key in limits:
            np.testing.assert_array_equal(arrays[field+"_"+key], limits[key])
        mean, variance, cdf = (arrays[field+"_"+q] for q in ("mean", "variance", "cdf"))
        base.update(field+"_"+name for name in ("mean", "variance", "cdf", *limits))
        require(mean.shape == variance.shape == (8192, 33) and cdf.shape == (6, 33)
                and np.all(variance > 0.), "Malformed posterior predictions")
        law = probability.Curves(arrays["weights"], mean, np.sqrt(variance))
        result = analysis.analyse(field, ids, law, limits, cdf, record["held"][j])
        for key, rows in result.items():
            tables[key].extend(rows)
    require(base == set(arrays), "Unexpected posterior array")
    tables.update(locations=sites, forecasts=forecasts)
    expected = dict(locations=33, forecasts=55, checks=2, cuts=408, intervals=204, quantiles=204)
    require({k: len(v) for k, v in tables.items()} == expected, "Incomplete comparison")
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def report(output, *, production=None, reference=None):
    inputs = (archive.METADATA, archive.MARGINALS, SECOND)
    require((production is None) == (reference is None), "Both source fits required")
    if production is not None:
        first, _ = read(production, source.PRODUCTION)
        second, _ = read(reference, source.REFERENCE)
        engines(first, second)
        output.mkdir(exist_ok=True, parents=True)
        for name in (archive.METADATA, archive.MARGINALS):
            copyfile(production/name, output/name)
        copyfile(reference/archive.METADATA, output/SECOND)
    record, arrays = read(output, source.PRODUCTION)
    comparison = metadata(output/SECOND, source.REFERENCE)
    paired = engines(record, comparison)
    tables = reconstruct(record, arrays)
    tables["between_engines"] = paired
    hashes = {name: digest(output/name) for name in inputs}
    for key, frame in tables.items():
        path = output/(key+".csv")
        body = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
        if production is not None:
            path.write_bytes(body)
        require(path.read_bytes() == body, f"Changed comparison in {key}")
        hashes[path.name] = digest(path)
    names = (Path(__file__), Path(analysis.__file__))
    signature = dict(hashes=hashes, scripts={p.name: digest(p) for p in names},
                     status=record["status"], warnings={r["commit"]: r["warnings"] for r in (record, comparison)},
                     protocol=archive.protocol())
    receipt = output/"receipt.json"
    if production is not None:
        write_json(receipt, signature)
    require(json.loads(receipt.read_text()) == signature, "Changed Borshchevo record")
    return tables


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--bundle", type=Path, nargs=2, metavar=("PRODUCTION", "ARCHIVE"))
    args = parser.parse_args()
    try:
        first, second = args.bundle or (None, None)
        result = report(args.output, production=first, reference=second)
    except Exception as exc:
        if args.bundle:
            write_json(args.bundle[0]/"comparison-failure.json", {"failure": f"{type(exc).__name__}: {exc}"})
        raise
    print("Checked 55 forecasts, 408 CDF comparisons and 204 quantile ranges")
    print(result["checks"].to_string(index=False))
