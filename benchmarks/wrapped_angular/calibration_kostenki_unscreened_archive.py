"""Single fixed unscreened comparison on the historical geographic training fold."""

from argparse import ArgumentParser
from itertools import product
import json
import os
from pathlib import Path
from time import process_time
import warnings

import numpy as np

from . import calibration_kostenki_archive as nominal
from . import calibration_kostenki_report as original
from . import calibration_kostenki_unscreened_gaussian as gaussian
from . import calibration_kostenki_unscreened_precision as method
from . import calibration_kostenki_unscreened_report as report
from . import calibration_kostenki_unscreened_sampling as sampling
from . import calibration_marginal_gaussian, calibration_marginal_ratio, calibration_tilt
from .calibration_receipts import require
from .calibration_runs import digest, version_record, write_json

PLAN = "1601230f62ab921c7fd9def6cb868b48b6e62f3c519742040d355cd71b943020"
RECEIPT = "f3fe7eec512e5ccbd9015fc2ab019800d833ec1adff355b587522af0f02ad95b"
DESTINATION = nominal.DESTINATION/"unscreened"
COUNTS = dict(training=130, test=55, excluded=35, points=118, minima=31, intervals=6, upper=6)


def protocol():
    receipt = nominal.DESTINATION/"receipt.json"
    require(digest(DESTINATION/"PLAN.md") == PLAN and digest(receipt) == RECEIPT,
            "Changed K14 comparison")
    previous = json.loads(receipt.read_text())
    require(previous["plan"] == nominal.protocol() and previous["implementation"] == digest(Path(original.__file__)),
            "Changed co-located protocol or analysis")
    require(all(digest(nominal.DESTINATION/k) == v for k, v in previous["files"].items()),
            "Changed nominal data or comparisons")
    helpers = (gaussian, method, report, sampling, calibration_marginal_gaussian,
               calibration_marginal_ratio, calibration_tilt)
    files = [Path(__file__), *(Path(module.__file__) for module in helpers)]
    return dict(plan=PLAN, nominal=RECEIPT, history=previous["plan"],
                implementation={f.name: digest(f) for f in files})


def prepare(root, preflight):
    original.load(nominal.DESTINATION)
    train, test, record = nominal.fold.reconstruct(root)
    nominal.b5.verified(preflight, dict(record, protocol=nominal.b5.protocol()))
    j = nominal.locate(root, test, record)
    n = dict(training=len(train.xy), test=len(test.xy), excluded=len(record["excluded"]),
             points=int((~train.censored).sum()), minima=int(train.reported_minimum.sum()),
             intervals=int(train.interval.sum()), upper=int((train.censored & ~train.interval).sum()))
    expected = json.loads((nominal.DESTINATION/nominal.FIT).read_text())
    require(record["commit"] == nominal.source.PRODUCTION and record["matches_report"] and n == COUNTS
            and j == expected["section_index"] and not (train.reported_minimum & train.censored).any(),
            "Different training or target population")
    require(all(record[k] == expected[k] for k in record), "Changed underlying historical fold")
    return train, test.xy[j], dict(fold=record, counts=n, section_index=j, engine=version_record(record["default"]))


def check_record(record):
    nominal.source.verify_identity(record["fold"])
    historical = json.loads((nominal.DESTINATION/nominal.FIT).read_text())
    require(record["counts"] == COUNTS and record["section_index"] == historical["section_index"]
            and record["fold"]["commit"] == nominal.source.PRODUCTION
            and record["engine"]["model_sha256"] == historical["engine"]["model_sha256"]
            and all(historical[k] == v for k, v in record["fold"].items()), "Changed historical survey")
    info = record["simulation"]
    require(info["pairs"] == method.PAIRS and info["block"] == method.BLOCK and info["cells"] == method.CELLS
            and info["labels"] == gaussian.SHAPES*gaussian.GROUPS
            and 0. < info["mean_ratio"] <= 1. and 0. <= info["cumulative_error"] < 1.e-9
            and info["event_error"] <= 1.e-8 and info["max_log_ratio"] <= 0.
            and max(info["ratio_error"], info["tail_mean_error"]) <= 1.e-9,
            "Invalid sampling diagnostics")
    for k, v in info.items():
        if k.endswith("_sha256"):
            require(isinstance(v, str) and len(v) == 64 and len(bytes.fromhex(v)) == 32, "Missing digest")


def check_groups(rows, info):
    groups = list(product(gaussian.geo.SCALES, gaussian.GEOMETRIES, gaussian.geo.NOISES, gaussian.ARCHIVES))
    require(len(rows) == len(groups) == gaussian.GROUPS, "Missing covariance group")
    event = tuple(sorted(map(int, rows[0]["order"].split())))
    require(len(event) == len(set(event)) == 12, "Bounded rows changed")
    for i, (row, (s, (a, p), sigma, (f, length, prior))) in enumerate(zip(rows, groups, strict=True)):
        observed = tuple(float(row[k]) for k in ("scale", "amplitude", "power", "noise", "fraction", "length", "prior"))
        require(int(row["index"]) == i and observed == (s, a, p, sigma, f, length, prior)
                and sum(int(row[key]) for key in gaussian.ANCHORS) == gaussian.SHAPES
                and tuple(sorted(map(int, row["order"].split()))) == event, "Changed group or label order")
        for key in ("event_mean_error", "event_covariance_error", "response_error", "variance_error", "mean_error"):
            require(0. <= float(row[key]) <= 1.e-8, "Invalid conditional diagnostic")
        require(float(row["variance"]) > 0. and float(row["floor_slack"]) >= -1.e-10,
                "Invalid conditional common variance")
    require(sum(int(r["sampled"]) for r in rows) == info["sampled_labels"]
            and sum(int(r["draws"]) for r in rows) == 2*method.PAIRS
            and sum(int(r["sampled"]) > 0 for r in rows) == info["sampled_groups"], "Lost proposal draws")


def check_parts(parts, info):
    require(set(parts) == {"denominator", "numerator", "constant", "cross", "square", "counts"},
            "Changed moment tables")
    blocks = method.PAIRS//method.BLOCK
    counts = parts["counts"]
    require(counts.shape == (gaussian.GROUPS, gaussian.SHAPES) and counts.dtype == np.dtype("<i4")
            and np.all(counts >= 0) and counts.sum() == 2*method.PAIRS
            and np.count_nonzero(counts) == info["sampled_labels"]
            and np.count_nonzero(counts.sum(axis=1)) == info["sampled_groups"], "Incomplete label counts")
    for key, value in parts.items():
        if key == "counts":
            continue
        shape = (blocks,) if key in {"denominator", "square"} else (blocks, len(method.CASES))
        require(value.shape == shape and np.isfinite(value).all(), "Incomplete paired blocks")
    den = parts["denominator"]
    require(np.all((0. <= den) & (den <= 2*method.BLOCK))
            and abs(den.sum()/(2*method.PAIRS)-info["mean_ratio"]) <= 1.e-12, "Changed proposal totals")


def run(root, out, preflight):
    out.mkdir(parents=True, exist_ok=False)
    started = process_time()
    path, table, packet = (out/name for name in report.INPUTS)
    record = dict(status="started")
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        try:
            require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "MKL_NUM_THREADS")), "Use one BLAS thread")
            record["study"] = protocol()
            training, target, ready = prepare(root, preflight)
            record.update(ready, status="historical-verified")
            write_json(path, record)
            groups = list(gaussian.catalogue(training, target, ready["fold"]["train_geometry"]))
            require(len(groups) == gaussian.GROUPS and all(len(k.law.point) == gaussian.SHAPES for k in groups),
                    "Missing components")
            record.update(status="gaussian-verified", gaussian_cpu_s=process_time()-started)
            write_json(path, record)
            parts, details, counts = sampling.sample(groups)
            record.update(simulation=details, status="simulated")
            rows = [dict(index=i, **g.checks, draws=int(n.sum()), sampled=int(np.count_nonzero(n)))
                    for i, (g, n) in enumerate(zip(groups, counts, strict=True))]
            table.write_bytes(original.encode(rows))
            parts["counts"] = counts.astype("<i4")
            np.savez_compressed(packet, **parts)
            record["files"] = {p.name: digest(p) for p in (table, packet)}
            check_record(record)
            check_groups(rows, details)
            check_parts(parts, details)
            report.compare(parts, report.reference())
            record.update(status="complete")
        except Exception as exc:
            record.update(status="unresolved", failure=f"{type(exc).__name__}: {exc}",
                          comparisons=[[0., 1.]]*4)
            raise
        finally:
            record["warnings"] = [dict(category=w.category.__name__, message=str(w.message)) for w in alerts]
            record["total_cpu_s"] = process_time()-started
            write_json(path, record)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output, args.preflight)
