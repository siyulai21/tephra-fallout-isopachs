"""Conditional upper limit for an additive perturbation at the 30 April targets.

Contains data supplied by UKRI. See calbuco-2015/timing/ADDITION.md.
"""
from hashlib import sha256
import json
import os

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import geometry, regional, report
from . import calbuco_screen as screen
from . import calbuco_withheld as study
from .calbuco_qualifiers import MODE, VENT, counts, evidence_fingerprint, require

FOLDER = study.FOLDER.parent.parent / "timing"
PLAN = "3006ea04a63d627c05719a700a093ccea73a5ef7596f1e0fb93c33494aaf519c"


def edition():
    require("Changed design", sha256((FOLDER / "ADDITION.md").read_bytes()).hexdigest() == PLAN)
    records = []
    for file, digest in [
        ("ratio.json", "e00af53e2e6a6f713a0f73cac13f40be112bc5473cf65ff071208c92d270505a"),
        ("conditional.json", "99a73d9a200c4e3bc1fcf0ead93c64d96976ccf905e955b2b0a313bd0eb6863a"),
    ]:
        contents = (study.FOLDER / file).read_bytes()
        require(file, sha256(contents).hexdigest() == digest)
        records.append(json.loads(contents))
    return records


def membership():
    """Reconstruct the signed roster before checking platform-specific projected bytes."""
    data, keep, held = study.split()
    pair = held[[1, 2]]
    ix = np.sort(np.concatenate((keep, pair)))
    joint = data.subset(ix)
    require("Changed sites", data.row_ids[pair].tolist() == [18, 19])
    require("Changed events", counts(joint) == (137, 3, 0, 60))
    require("Other held sites entered", not set(held[[0, 3, 4, 5, 6]]) & set(ix))
    return data, keep, joint, np.flatnonzero(np.isin(ix, keep))


def prepare():
    ref, _ = edition()
    data, keep, joint, positions = membership()
    require("Training fingerprint changed. Check the input and PROJ version against the reference environment.",
            evidence_fingerprint(data.subset(keep)) == ref["training_sha256"])
    return data, keep, joint, positions


def integrate(model, z, screen_mass, power, offset):
    receipts = [regional.correction(model, power, s + offset)[2] for s in study.SEEDS]
    checks = report.numerical_checks(dict(
        corrections=receipts, screen_mass_retained=screen_mass,
        max_ep_residual=max(state["ep_residual"] for _, _, state in model.parts),
    ))
    logs = z + np.array([r["log_evidence_correction"] for r in receipts])
    return checks, logs


def omitted(joint, prior, axis, ids):
    # Both numerator and denominator share the same exact and interval box.
    # Only the numerator also requires the two held upper limits.
    upper = np.flatnonzero(joint.censored & ~joint.interval)
    fixed = np.flatnonzero(joint.row_ids == 17)
    require("Training limit", set(fixed) < set(upper) and len(fixed) == 1)
    sums = {"train": -np.inf, "pair": -np.inf}
    n = 0
    for gid, group in enumerate(screen.grid(joint, axis, prior)):
        omit = np.ones(len(prior.log_shape_prior), dtype=bool)
        omit[ids[ids[:, 0] == gid, 1]] = False
        n += int(omit.sum())
        bounds = screen.bounds(joint, group, prior.log_shape_prior, {"train": fixed, "pair": upper})
        for k in sums:
            sums[k] = np.logaddexp(sums[k], logsumexp(bounds[k][omit]))
    require("Complete grid", n + len(ids) == 225792)
    return n, sums


def run():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        require(key + " must be 1", os.environ.get(key) == "1")
    ref, original = edition()
    data, keep, joint, positions = prepare()
    axis = EarthDomain.wgs84(VENT[1]).axis_scale
    prior = geometry.Continuation.from_training(MODE, data.xy, axis)
    train = regional.SourceField(data.subset(keep), VENT[1], "wrapped", prior)
    pair = study.expand(train, joint, positions, prior)
    ids = np.array([(g, j) for g, j, _ in train.parts], dtype="<i8")
    digest = sha256(ids.tobytes()).hexdigest()
    require("Component identity", digest == ref["models"]["train"]["ordered_ids_sha256"])
    require("Continuation", sha256(prior.log_shape_prior.astype("<f8").tobytes()).hexdigest()
            == ref["shape_sha256"])
    size, bounds = omitted(joint, prior, axis, ids)
    z = [study.evidence(m, prior) for m in (train, pair)]
    mass = train.detail["screen_mass_retained"]
    result = {}
    for level in ("coarse", "fine"):
        p = ref[level]["power"]
        cd, den = integrate(train, z[0], mass, p, 0)
        cn, num = integrate(pair, z[1], mass, p, 1000000)
        d, n = map(study.log_average, (den, num))
        require("Training integral changed", abs(d - ref[level]["log_average_evidence"]["train"]) < 1e-7)
        result[level] = dict(
            power=p, training=cd, numerator=cn, log_averages=[d, n], log_probability=n - d,
            log_by_seed=(num - den).tolist(), log_range=np.ptp(num - den),
            screening_log_shift=[-np.logaddexp(0., bounds["train"] - d),
                                 np.logaddexp(0., bounds["pair"] - n)],
        )
    control = ref["location_blind"]["probabilities"]
    triple = original["14"]["subsets"]["april30"]
    require("Three April sites", triple["ids"] == ref["sites"][1:4])
    return dict(
        design_sha256=PLAN, engine_sha256=ref["engine_sha256"], training_sha256=ref["training_sha256"],
        numerator_sha256=evidence_fingerprint(joint), sites=ref["sites"][1:3],
        components_sha256=digest, retained=len(ids), omitted=size, log_upper_mass=bounds,
        training_seeds=study.SEEDS, numerator_offset=1000000,
        unmodified_triple=np.exp(triple["log_joint"][0]), control_triple=np.prod(control[1:4]),
        control_pair=np.prod(control[1:3]), **result,
    )


if __name__ == "__main__":
    with using_numerics("accelerated"):
        print(json.dumps(run(), indent=2, allow_nan=False))
