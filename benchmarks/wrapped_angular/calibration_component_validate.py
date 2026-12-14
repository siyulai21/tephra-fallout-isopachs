"""Independent historical identities and replay checks for the common-shift comparison."""

from itertools import product
import json
from math import exp, log

import numpy as np

from . import calibration_component_inputs as inputs
from . import calibration_component_models as models
from . import calibration_component_precision as precision
from .calibration_component_interpolation import CURVATURE, DIRECT, NODES, TOL, node
from .calibration_receipts import require

LABELS = models.ensemble.GROUPS*models.ensemble.SHAPES
ROUTES = [(0, i) for i in range(NODES)]+[(1, i) for i in DIRECT]
TYPES = ("main", "direct-0", "direct-32", "direct-64")
PROPOSALS = dict(zip(TYPES, (None, *DIRECT), strict=True))


def history(record):
    """Recover log thresholds using the older bed medians and signed error table."""
    nominal = inputs.nominal
    nominal.source.verify_identity(record["fold"])
    archived = json.loads((nominal.DESTINATION/nominal.FIT).read_text())
    require(record["counts"] == inputs.previous.COUNTS and record["section_index"] == archived["section_index"]
            and record["fold"]["commit"] == nominal.source.PRODUCTION
            and record["engine"]["model_sha256"] == archived["engine"]["model_sha256"]
            and all(archived[k] == v for k, v in record["fold"].items()), "Changed historical fold")
    roster = inputs.rows(inputs.HERE/"roster.csv")
    selected = [int(a["row_id"]) for a in roster if a["role"] == "shift"]
    test = [int(a["row_id"]) for a in roster if a["role"] == "test_measurement"]
    held = {a["row_id"]: a for a in record["fold"]["held"]}
    crosswalk = {int(a["row_id"]): a for a in inputs.rows(inputs.STUDY/nominal.fold.CROSSWALK)
                 if a["distal"] == "1"}
    require(len(selected) == 25 and selected == record["shifted"]
            and set(selected) <= set(record["fold"]["historical"]["train"])
            and not set(selected).intersection(held) and sorted(crosswalk) == test
            and set(test) <= set(held) and len(test) == precision.PROBES, "Changed training assignments")
    for row, k in zip(record["targets"], test, strict=True):
        a, b = crosswalk[k], held[k]
        require(row["row_id"] == k and a["fold"] == "3" and b["kind"] == "point"
                and all(row[f] == a[f] for f in ("evidence_id", "trace", "setting", "quantity", "doi_cluster"))
                and row["archived_survival"] == 1.-b["cdf"] == 1.-float(a["cdf"])
                and abs(log(b["bed_median_cm"])-float(a["log_ratio"])-row["log_threshold"]) <= 1.e-12,
                "Changed held-out comparison")


def group_checks(name, rows):
    index = PROPOSALS[name]
    labels = list(product(models.geo.SCALES, models.ensemble.GEOMETRIES, models.geo.NOISES,
                          models.ensemble.ARCHIVES))
    require(len(rows) == len(labels) == 256, "Incomplete group roster")
    ordered = tuple(sorted(map(int, rows[0]["order"].split())))
    require(len(set(ordered)) == len(ordered) == 12, "Incomplete bounded observations")
    for j, (row, (s, (a, p), sigma, (fraction, length, mass))) in enumerate(zip(rows, labels, strict=True)):
        params = tuple(float(row[k]) for k in ("scale", "amplitude", "power", "noise", "fraction",
                                               "length", "group_prior"))
        require(row["family"] == name and int(row["group"]) == j
                and params == (s, a, p, sigma, fraction, length, mass/64)
                and sum(int(row[k]) for k in models.ANCHORS) == 882
                and tuple(sorted(map(int, row["order"].split()))) == ordered, "Changed group or event order")
        for key in ("event_mean", "direction", "covariance", "mean", "shift", "cross",
                    "variance", "full_shift", "full_mean", "full_covariance"):
            require(0. <= float(row[key]) <= TOL, "Changed conditional law")
        require(float(row["floor_slack"]) >= -TOL
                and 0. < float(row["training_curvature"]) <= CURVATURE+TOL
                and 0. < float(row["largest_curvature"]) <= CURVATURE+TOL
                and 0. <= float(row["curvature_slack"]) <= TOL
                and 0. <= float(row["norm"]) and 0. <= float(row["inflation"])
                and (index is None or float(row["inflation"]) == 0.), "Changed variance or shift bound")
    return ordered


def packet(route, i, info, moments, counts):
    pairs, block = precision.PAIRS[route], precision.BLOCK
    require((route, i) in ROUTES and info["route"] == route and info["node"] == i and info["shift"] == node(i)
            and info["pairs"] == pairs and info["block"] == block and info["labels"] == LABELS
            and 0. <= info["mean_ratio"] <= 1. and 0. <= info["cumulative_error"] < 1.e-9
            and 0. <= info["event_error"] <= TOL and 0. <= info["ratio_error"] <= 1.e-9
            and info["max_log_ratio"] <= 0. and np.isfinite(info["log_normalizer"])
            and info["density_error"] >= 0., "Invalid simulation diagnostics")
    check = info["normalizer_error"]
    require((check is None and i not in DIRECT) or (i in DIRECT and check is not None
            and 0. <= check <= TOL+1.01e-10*abs(info["log_normalizer"])), "Lost normalizer check")
    names = ("cdf", "log_mass", "sampled_labels", "sampled_log_ratios", "sampled_values")
    for key in names:
        h = info[key+"_sha256"]
        require(isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32, "Missing sample digest")
    require(counts.shape == (LABELS,) and counts.dtype == np.dtype("<i4")
            and np.all(counts >= 0) and counts.sum() == 2*pairs
            and np.count_nonzero(counts) == info["sampled_labels"]
            and np.count_nonzero(counts.reshape(-1, 882).sum(axis=1)) == info["sampled_groups"],
            "Incomplete label counts")
    require(moments.shape == (5, pairs//block, 22) and moments.dtype == np.dtype("<f8")
            and np.all(moments[0, :, 0] == 2.*block), "Invalid moment table")
    den, num, *_ = precision.checked(moments)
    require(abs(num[0]/den[0]-info["mean_ratio"]) <= 1.e-12 and
            0. <= exp(info["max_log_ratio"]) <= 1., "Invalid mean weight")
    return precision.adjusted(moments, info["log_normalizer"])
