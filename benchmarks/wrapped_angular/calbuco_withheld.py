"""Retrospective Calbuco predictions. Contains data supplied by UKRI.

See comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/withheld.
All calculations use the historical signed experiment, outside the catalogue.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.likelihood import normal_log_event
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import batched, geometry, regional, report
from . import calbuco_qualifiers as design
from .calibration_runs import version_record
from .calbuco_qualifiers import require

FOLDER = design.STUDY / "withheld"
SEEDS = (176989, 817849, 221063, 318797, 414889, 519217, 610543, 717259)
# S3 row, ID, month-day and signed boundary in cm (positive for lower).
TARGETS = (
    (11, "V-Cz.9", "04-28", 3.0),
    (21, "V-Cz.19", "04-30", -0.01),
    (22, "V-Cz.n.a.1", "04-30", -0.01),
    (23, "V-Cz.n.a.2", "04-30", 1.0),
    (32, "V-CAL022", "07-02", -0.05),
    (48, "V-CAL039", "07-04", 1.5),
    (53, "V-CAL044", "07-04", 1.0),
)


def check_dates(rows):
    """Verify exact dates and signs, including the sole retained inequality."""
    source = {int(row["row"]): row for row in rows}
    for number, site, date, limit in (*TARGETS, (19, "V-Cz.17", "04-29", -1.0)):
        row = source[number]
        month, day = date.split("-")
        label = {"04": "Apr", "07": "Jul"}[month]
        require(f"S3 station at {number}", "V-" + row["A"].strip() == site)
        require(f"S3 date at {site}", row["E"] == f"{int(day)} {label} 2015")
        require(f"S3 report at {site}", row["D"] == (">" if limit > 0 else "<") + f"{abs(limit):g}")


def split():
    blob, data = design.scenarios()[0]["signed"]
    digest = sha256(blob).hexdigest()
    require("Design edition", sha256((FOLDER / "PLAN.md").read_bytes()).hexdigest() ==
            "f334de4100987ac46b8411d18ad893a907f6c756ab5bda396c13ee994562d288")
    require("Signed edition", digest == "d62d6434c41facf2df95471e4b28db2fd58c1006f5feafb1fe428107bc78dd7d")
    require("Engine edition", report.engine_sha256() == design.ENGINE)
    rows = {row["EvidenceID"]: n for n, row in enumerate(csv.DictReader(StringIO(blob.decode())), 2)}
    index = {row: i for i, row in enumerate(data.row_ids)}
    take = np.array([index[rows[name]] for _, name, _, _ in TARGETS])
    keep = np.ones(len(data.xy), dtype=bool)
    keep[take] = False
    train, target = data.subset(keep), data.subset(take)
    levels = np.array([x[3] for x in TARGETS])
    require("Changed threshold", np.allclose(target.log_value, np.log(abs(levels)), rtol=0, atol=1e-14))
    require("Event direction", target.censored.all() and np.array_equal(target.lower_censored, levels > 0))
    require("Distinct targets", len(np.unique(take)) == 7)
    require("Held-out events", design.counts(target) == (0, 3, 4, 0))
    require("Training events", design.counts(train) == (137, 1, 0, 60))
    require("Measurement noise", not data.log_sd.any())
    require("Disjoint sites", not set(map(tuple, train.xy)).intersection(map(tuple, target.xy)))
    return data, np.flatnonzero(keep), take


def blind(train, target):
    """Maximize the same mixed density / event likelihood, ignoring positions."""
    def loss(par):
        mu, log_sd = par
        return -normal_log_event(train.log_value, mu, np.exp(log_sd), train.censored,
                                 train.lower_censored, train.interval_log_upper).sum()

    fit = minimize(loss, (0.0, 0.0), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10})
    require("Independent normal fit", fit.success and np.isfinite(fit.fun))
    mu, sd = fit.x[0], np.exp(fit.x[1])
    score = normal_log_event(target.log_value, mu, sd, target.censored, target.lower_censored)
    return dict(mean_log_cm=mu, sd_log_cm=sd, log_joint=score.sum(), probabilities=np.exp(score).tolist())


def expand(train, data, keep, prior):
    """Reconstruct only the training-selected groups at all 205 coordinates."""
    physical = data.xy * [1 / train.axis, train.axis]
    groups = {}
    for gid, g in train.groups.items():
        mean = geometry.transported_mean(data.xy, train.axis, g.scale, prior)
        b = geometry.basis(data.xy, train.axis, g.scale, g.amplitude, g.power, "wrapped", prior)
        gram = b @ b.T
        if g.fraction:
            gram += g.fraction * g.noise**2 * geometry.local_kernel(physical, physical, g.length)
        np.testing.assert_allclose(mean[:, keep], g.mean, atol=1e-11, rtol=1e-12)
        np.testing.assert_allclose(gram[np.ix_(keep, keep)], g.gram, atol=1e-11, rtol=1e-12)
        groups[gid] = g._replace(mean=mean, basis=b, gram=gram)
    shape = (max(groups) + 1, len(prior.log_shape_prior))
    ids = np.array([(g, j) for g, j, _ in train.parts])
    order = np.ravel_multi_index(ids.T, shape)
    parts = batched.evaluate_selected(data, groups, order, shape)
    require("Component alignment", [(g, j) for g, j, _ in parts] == list(map(tuple, ids)))
    # The training screen defines the support. Do not trim the numerator again.
    return SimpleNamespace(data=data, groups=groups, parts=parts)


def evidence(model, prior):
    """Log integral on retained components before importance correction.

    The common prior over scale, amplitude, power and noise cancels in ratios.
    """
    shapes = prior.log_shape_prior
    scores = np.array([st["logz"] + np.log(model.groups[g].prior) + shapes[j]
                       for g, j, st in model.parts])
    z = logsumexp(scores)
    model.weights = np.exp(scores - z)
    return z


def conditional(group, data, keep, take):
    """Linear mean updates and variances for smooth, local and observed log depth."""
    b, gram = group.basis, group.gram
    noise = group.independent**2 + data.log_sd**2
    chol = np.linalg.cholesky(gram[np.ix_(keep, keep)] + np.diag(noise[keep] + 1e-9))
    smooth = b[take] @ b[keep].T
    cross = np.stack((smooth, gram[np.ix_(take, keep)]))
    gain = cho_solve((chol, True), cross.reshape(-1, len(keep)).T).T.reshape(cross.shape)
    marginal = np.stack(((b[take]**2).sum(axis=1), gram.diagonal()[take]))
    var = marginal - (cross * gain).sum(axis=2)
    require("Positive predictive variance", (var > 0).all())
    return gain, np.sqrt(np.stack((var[0], var[1], var[1] + noise[take])))


def predict(groups, updates, keep, take, target, parts, weights):
    """Integrate one-sided probabilities over completed training records."""
    values = np.zeros((3, len(take)))
    direction = np.where(target.lower_censored, 1, -1)
    ids = np.array([g for g, _, _ in parts])
    for g in np.unique(ids):
        ix = np.flatnonzero(ids == g)
        means = groups[g].mean[[parts[k][1] for k in ix]]
        residual = np.stack([parts[k][2] for k in ix]) - means[:, keep]
        gain, sd = updates[g]
        mu = means[:, take] + residual @ gain.transpose(0, 2, 1)
        z = direction * (mu[[0, 1, 1]] - target.log_value) / sd[:, None, :]
        values += weights[ix] @ np.exp(log_ndtr(z))
    return values


def prepare(data, keep, take):
    lat = design.VENT[1]
    prior = geometry.Continuation.from_training(design.MODE, data.xy, EarthDomain.wgs84(lat).axis_scale)
    train = regional.SourceField(data.subset(keep), lat, "wrapped", prior)
    matched = expand(train, data, keep, prior)
    rescreen = regional.SourceField(data, lat, "wrapped", prior)
    models = dict(train=train, matched=matched, rescreen=rescreen)
    z = {key: evidence(m, prior) for key, m in models.items()}
    updates = {gid: conditional(g, data, keep, take) for gid, g in matched.groups.items()}
    return models, z, updates, prior


def log_average(logs):
    return logsumexp(logs) - np.log(len(logs))


def resolution(models, z, updates, keep, take, power):
    data = models["matched"].data
    target = data.subset(take)
    receipts = {key: [] for key in models}
    predictions = []
    for seed in SEEDS:
        for key, model in models.items():
            parts, weights, receipt = regional.correction(model, power, seed + (key != "train") * 1000000)
            receipts[key].append(receipt)
            if key == "train":
                predictions.append(predict(models["matched"].groups, updates, keep, take, target, parts, weights))
    logs = {k: z[k] + np.array([r["log_evidence_correction"] for r in records])
            for k, records in receipts.items()}
    checks = {}
    for key, model in models.items():
        # For the matched numerator the support is the training screen by construction.
        screen = models["train" if key == "matched" else key].detail["screen_mass_retained"]
        checks[key] = report.numerical_checks(dict(
            corrections=receipts[key], screen_mass_retained=screen,
            max_ep_residual=max(st["ep_residual"] for _, _, st in model.parts),
        ))
    ratios = {k: log_average(v) - log_average(logs["train"]) for k, v in logs.items() if k != "train"}
    individual = logs["matched"] - logs["train"]
    probs = np.average(predictions, axis=0, weights=np.exp(logs["train"] - max(logs["train"])))
    require("Invalid probabilities", np.isfinite(probs).all() and (probs > 0).all() and (probs <= 1).all())
    require("Invalid joint probability", max(ratios.values()) <= 0 and np.isfinite(individual).all())
    return dict(power=power, checks=checks, log_joint=ratios, log_joint_by_seed=individual.tolist(),
                log_average_evidence={k: log_average(v) for k, v in logs.items()},
                marginal_log_product=np.log(probs[2]).sum(), smooth=probs[0].tolist(), local=probs[1].tolist(),
                observed=probs[2].tolist(), observed_by_seed=np.array(predictions)[:, 2].tolist())


def flags(coarse, fine):
    """Keep failed checks visible. Independent integration is checked separately."""
    issues = []
    for run in (coarse, fine):
        for name, check in run["checks"].items():
            if not check["passed"]:
                issues.append(f"{name} numerical check at power {run['power']}")
        if abs(run["log_joint"]["matched"] - run["log_joint"]["rescreen"]) > 0.1:
            issues.append(f"screen at power {run['power']}")
    if np.ptp(fine["log_joint_by_seed"]) > 0.1:
        issues.append("joint scramble range")
    if abs(fine["log_joint"]["matched"] - coarse["log_joint"]["matched"]) > 0.1:
        issues.append("joint resolution")
    for target, a, b in zip(TARGETS, coarse["observed"], fine["observed"], strict=True):
        if abs(np.log(a / b)) > 0.1:
            issues.append(target[1] + " resolution")
    return issues


def run():
    data, keep, take = split()
    models, z, updates, prior = prepare(data, keep, take)
    train, target = data.subset(keep), data.subset(take)
    control = blind(train, target)
    coarse, fine = [resolution(models, z, updates, keep, take, p) for p in (12, 14)]
    meta = {}
    for key, model in models.items():
        ids = np.array([(g, j) for g, j, _ in model.parts], dtype="<i8")
        meta[key] = dict(components=len(ids), ordered_ids_sha256=sha256(ids.tobytes()).hexdigest(),
                         log_normalizer_before_correction=z[key])
    a = {(g, j) for g, j, _ in models["train"].parts}
    b = {(g, j) for g, j, _ in models["rescreen"].parts}
    version = version_record(design.MODE)
    return dict(
        engine_sha256=design.ENGINE, training_sha256=design.evidence_fingerprint(train),
        held_sha256=design.evidence_fingerprint(target),
        shape_sha256=sha256(prior.log_shape_prior.astype("<f8").tobytes()).hexdigest(),
        continuation=vars(prior), python=version["python"], packages=version["packages"],
        sites=[entry[1] for entry in TARGETS], input_rows=target.row_ids.tolist(), seeds=SEEDS,
        events=[dict(s3_row=row, site=site, date="2015-" + date,
                     limit_cm=abs(x), direction=">" if x > 0 else "<")
                for row, site, date, x in TARGETS],
        models=meta, common_components=len(a & b), location_blind=control,
        coarse=coarse, fine=fine, internal_flags=flags(coarse, fine),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Write a new JSON file instead of printing.")
    mode.add_argument("--check-dates", type=Path, help="Verify the eight original reports in an external workbook directory and exit.")
    args = parser.parse_args()
    if args.check_dates:
        from .calibration_calbuco_sources import workbooks
        check_dates(workbooks(args.check_dates)[0])
        print("Verified all eight S3 IDs, signs, limits and dates.")
        raise SystemExit(0)
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        require(f"Set {var}=1", os.environ.get(var) == "1")
    with using_numerics("accelerated"):
        result = run()
    output = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as dest:
            dest.write(output)
    else:
        print(output, end="")
