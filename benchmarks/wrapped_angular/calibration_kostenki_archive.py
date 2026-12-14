"""One historical production fit, with a second calculation of the shared-field law."""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import warnings

import numpy as np
from src.empirical_isopach.models.wrapped_angular import geometry

from . import calibration_borshchevo_archive as b5
from . import calibration_borshchevo_fold as fold
from . import calibration_borshchevo_source as source
from . import calibration_kostenki_bounds as bounds
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, version_record, write_json

DESTINATION = STUDY/"kostenki"
FIT = "fit.json"
ARRAYS = "sections.npz"
KEY = "P06-K14"
ROW = 121
POINT = (39.0358, 51.3953)
REPORTED = 1.4
REVIEW = "data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv"
REVIEW_SHA = "3f4035bf7831c6e085b1acc249f56989a46d8cfcacab9eebc0870ed674cd32c7"
IDENTITIES = {
    "kostenki/PLAN.md": "649fa37b910a7b3e17dbd843556251bb6b1b51672830cdb98a76eb0a34c5f7e2",
    "kostenki/AVERAGES.md": "ef73df7b2a97bd16d5afa1b485fce9dc99d6c67ecc391354d7cc55ffdf7f0a4c",
    "borshchevo/fit.json": "bbb404bfa55b443011e702611a4c936c99d8f42bbe1f0dd19819ab8fc1e8351a",
    "borshchevo/forecasts.csv": "20303a14a29359aab34dc0ff453de3614a746c40925869cb0dd1ad432f9b87bc",
}


def protocol():
    inputs = {k: digest(STUDY/k) for k in IDENTITIES}
    require(inputs == IDENTITIES, "Changed K14 design or fold reference")
    paths = [Path(p) for p in (__file__, bounds.__file__)]
    return dict(fold=b5.protocol(), reference=inputs, review=REVIEW_SHA,
                scripts={p.name: digest(p) for p in paths})


def previous():
    result = json.loads((b5.DESTINATION/b5.METADATA).read_text())
    require(result["commit"] == source.PRODUCTION and result["matches_report"]
            and result["protocol"] == b5.protocol() and result["status"] == "complete",
            "Wrong original production replay")
    fold.validate(result)
    return result


def target(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = [(i, r) for i, r in enumerate(csv.DictReader(stream), 2) if r[key] == KEY]
    require(len(records) == 1, "Missing or ambiguous K14 entry")
    return records[0]


def locate(root, test, original):
    require(digest(root/REVIEW) == REVIEW_SHA, "Changed locality ledger")
    _, row = target(root/REVIEW, "id")
    require(row["source_class"] == "excavation mean" and row["review_group"] == "inherited"
            and float(row["value_cm"]) == REPORTED and row["accepted_id"] == KEY,
            "Changed support for section mean")
    line, row = target(root/fold.INPUT, "EvidenceID")
    require(line == ROW and (float(row["Lon"]), float(row["Lat"])) == POINT
            and float(row["Thickness"]) == REPORTED and row["Kind"] == "measurement"
            and not row["Reported_lower_limit_cm"], "Wrong section mean or coordinate")
    _, cross = target(STUDY/fold.CROSSWALK, "evidence_id")
    require(cross["quantity"] == "section-mean" and cross["site_bed"] == "0"
            and cross["fold"] == "3" and cross["row_id"] == str(ROW), "Changed report class")
    ids = test.row_ids.tolist()
    require(ids.count(ROW) == 1 and ROW not in original["historical"]["train"]
            and ROW not in original["excluded"], "K14 leaked into training or buffer")
    j = ids.index(ROW)
    held = original["held"][j]
    require(held["row_id"] == ROW and held["kind"] == "point"
            and test.log_value[j] == np.log(REPORTED) and not test.censored[j]
            and not test.reported_minimum[j] and test.log_sd[j] == 0.,
            "Wrong K14 ordering, qualifier or noise")
    return j


def direct(posterior, where):
    """Rebuild a joint matrix, then solve K lambda = h once per occupied group."""
    rows = np.asarray([p[:2] for p in posterior.parts], dtype=np.int64)
    data = posterior.data
    xy = np.vstack([data.xy, where])
    axis = posterior.axis
    physical = xy * [1./axis, axis]
    out = dict(group=rows[:, 0], shape=rows[:, 1])
    for k in ("noise", "fraction", "independent", "direct_mean", "direct_common"):
        out[k] = np.empty(len(rows))
    for gid in np.unique(rows[:, 0]):
        group = posterior.groups[gid]
        ix = np.flatnonzero(rows[:, 0] == gid)
        x = geometry.basis(xy, axis, group.scale, group.amplitude, group.power,
                           posterior.covariance, posterior.continuation)
        means = geometry.transported_mean(xy, axis, group.scale, posterior.continuation)[rows[ix, 1]]
        y = np.array([posterior.parts[i][2] for i in ix])
        gram = x @ x.T
        out["noise"][ix] = group.noise
        out["fraction"][ix] = group.fraction
        independent = group.independent**2
        out["independent"][ix] = independent
        if group.fraction:
            corr = geometry.local_kernel(physical, physical, group.length)
            gram += group.fraction*group.noise**2*corr
        K = gram[:-1, :-1] + np.diag((1.-group.fraction)*group.noise**2+data.log_sd**2+1.e-9)
        h = gram[:-1, -1]
        multiplier = np.linalg.solve(K, h)
        out["direct_mean"][ix] = means[:, -1] + (y-means[:, :-1]) @ multiplier
        out["direct_common"][ix] = gram[-1, -1]-h @ multiplier
    return out


def extract(posterior, xy):
    require(np.asarray(xy).shape == (2,), "Expected one mapped location")
    where = np.asarray(xy).reshape(1, 2)
    bed = posterior.distribution(where, True, 0.)
    np.testing.assert_array_equal(posterior.weights, bed.weights)
    arrays = direct(posterior, where)
    arrays.update(weights=bed.weights, mean=bed.means[:, 0], bed_variance=bed.variances[:, 0])
    return arrays, float(bed.cdf(np.log(REPORTED))[0])


def law_and_checks(arrays, n, probability, reference):
    expected = {"group", "shape", "noise", "fraction", "independent", "direct_mean", "direct_common",
                "weights", "mean", "bed_variance"}
    require(set(arrays) == expected and all(a.shape == arrays["weights"].shape and np.isfinite(a).all()
                                           for a in arrays.values()), "Nonfinite or incomplete components")
    nu2 = arrays["independent"]
    calculated = (1.-arrays["fraction"])*arrays["noise"]**2
    error = np.max(np.abs(nu2-calculated))
    require(error <= 1.e-14 and np.all(arrays["noise"] > 0.)
            and np.all(np.isin(arrays["fraction"], [0., .5])), "Inconsistent variance decomposition")
    common = arrays["bed_variance"]-nu2
    law = bounds.Law(arrays["weights"], arrays["mean"], common, nu2)
    dm = np.max(np.abs(law.mean-arrays["direct_mean"]))
    dv = np.max(np.abs(common-arrays["direct_common"]))
    require(max(dm, dv) <= 1.e-8 and (arrays["direct_common"] > 0.).all(), "Covariance solve disagrees")
    slack = np.minimum(arrays["direct_common"], common)-1./(1./16.+n/nu2)
    require(slack.min() >= -1.e-10, "Insufficient common variance for intercept")
    cdf = 1.-law.benchmarks(REPORTED)["single"]
    discrepancy = max(abs(cdf-reference), abs(cdf-probability), abs(probability-reference))
    require(np.isfinite([probability, reference]).all() and discrepancy <= bounds.TOL,
            "Wrong one-bed forecast")
    return law, dict(weight_total=law.weight_sum, count=len(law.weight),
                     maximum_independent_error=float(error), maximum_mean_error=float(dm),
                     maximum_common_error=float(dv), minimum_common_variance=float(common.min()),
                     minimum_floor_slack=float(slack.min()), cdf=float(cdf), cdf_error=float(discrepancy))


def check_fit(record, expected):
    require(record["commit"] == source.PRODUCTION and record["matches_report"],
            "Expected the source of the production report")
    for name in ("posterior", "train_sha256", "test_sha256", "train_geometry", "full_geometry",
                 "historical", "effective_support", "excluded", "held", "minimum", "vent"):
        require(record[name] == expected[name], f"Different replay at {name}")
    forecasts = fold.validate(record)
    fold.compare(record["predictions"], expected["predictions"])
    rows = [i for i, r in enumerate(forecasts) if r["row_id"] == ROW]
    require(rows == [record["section_index"]] and forecasts[rows[0]]["kind"] == "point"
            and not forecasts[rows[0]]["reported_minimum"], "Wrong target in K14 replay")
    return forecasts[rows[0]]["original_cdf"]


def replay(record, arrays):
    expected = previous()
    reference = check_fit(record, expected)
    require(record["study"] == protocol() and record["input_sha256"] == fold.IDENTITY
            and record["array_identity"] == source.array_digest(sorted(arrays.items())),
            "Changed source, plan or component arrays")
    n = len(record["historical"]["train"])
    require(n == 130 and arrays["weights"].shape == (8192,), "Changed design size")
    law, checks = law_and_checks(arrays, n, record["model_cdf"], reference)
    return law, checks


def run(root, out, preflight):
    out.mkdir(parents=True, exist_ok=False)
    record = {"status": "started"}
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        try:
            require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "MKL_NUM_THREADS")), "Use one BLAS thread")
            study = protocol()
            expected = previous()
            train, test, original = fold.reconstruct(root)
            b5.verified(preflight, dict(original, protocol=study["fold"]))
            require(original["commit"] == source.PRODUCTION and original["matches_report"],
                    "Run only in the production snapshot")
            j = locate(root, test, original)
            record.update(original, study=study, section_index=j, engine=version_record(original["default"]),
                          status="fold-verified")
            write_json(out/FIT, record)
            _, posterior = fold.fit(train, test, record)
            check_fit(record, expected)
            record["status"] = "fit-verified"
            write_json(out/FIT, record)
            arrays, probability = extract(posterior, test.xy[j])
            record.update(model_cdf=probability, array_identity=source.array_digest(sorted(arrays.items())))
            _, checks = replay(record, arrays)
            np.savez_compressed(out/ARRAYS, **arrays)
            record.update(checks=checks, array_sha256=digest(out/ARRAYS), status="complete")
        except Exception as exc:
            record.update(failure=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["warnings"] = [dict(category=w.category.__name__, message=str(w.message)) for w in alerts]
            write_json(out/FIT, record)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    run(opts.root, opts.output, opts.preflight)
