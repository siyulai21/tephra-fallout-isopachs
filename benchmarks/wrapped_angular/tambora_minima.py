"""Could knowing only an exceedance explain a point-fit vent median? See trenches/MINIMA.md."""

import argparse
import math
from pathlib import Path

import numpy as np

from benchmarks.tambora_archive import digest, encode
from benchmarks.tambora_trenches import change, check_inputs, records
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, DEFAULT_CONTINUATION
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from .tambora_joint import condition, cross_covariance
from .tambora_trenches import AUDIT, BACKGROUNDS, inputs, legacy

PLAN = "a77d08e99c61e6d95b06a4ddd8097978be9a7ba5bec76978ecb5737fb8976325"
JOINT = "d04cfe920838698d7f4bb21b9dc0d214c837eb4efe159369dfd40665a5b56199"


def bounds(vent, bed, limit, median):
    """Any conditional median must leave at least p/2 marginal mass on either side."""
    log_limit = math.log(limit)
    p = math.exp(bed.log_score(log_limit, censored=True, lower_censored=True)[0])
    if not 0 < p <= 1 or abs(1 - bed.cdf(log_limit)[0] - p) > 1e-8:
        raise ValueError("Check predictive survival probability")
    low, high = p / 2, 1 - p / 2
    endpoints = []
    for level in (low, high):
        q = vent.quantile(level)[0]
        if abs(vent.cdf(q)[0] - level) > 1e-7:
            raise ValueError("Check marginal vent quantile")
        endpoints.append(math.exp(q))
    rank = vent.cdf(math.log(median))[0]
    gap = max(low - rank, rank - high)
    return dict(exceedance=p, lower_cm=endpoints[0], upper_cm=endpoints[1], rank=rank,
                outside_by=gap, excluded=bool(gap > 1e-4))


def geometry(data, row):
    axis = legacy.EarthDomain.wgs84(legacy.audit.VENT[1]).axis_scale
    model = Continuation.from_training(DEFAULT_CONTINUATION, data.xy, axis, data.xy)
    if (model.mode != legacy.CROSSWIND_POLAR
            or abs(model.inner_radius_km - float(row["first_km"])) > 1e-6):
        raise ValueError("Geometry mismatch")
    return model


def posterior(control, model):
    p = Posterior.fit(control, legacy.audit.VENT[1], continuation=model)
    if not legacy.numerical_checks(p.detail)["passed"]:
        raise ValueError("Failed posterior diagnostics")
    return p


def calculate(joint=False):
    if digest(AUDIT / "MINIMA.md") != PLAN or digest(AUDIT / "JOINT.md") != JOINT:
        raise ValueError("Check the follow-up design")
    fits = records(AUDIT / "fits.csv")
    check_inputs(fits)
    pairs = []
    for row, (key, data) in zip(fits, inputs(), strict=True):
        if key["position"] not in ("", "centre"):
            continue
        if any(row[k] != key[k] for k in ("background", "scope", "position", "evidence")):
            raise ValueError("Current central evidence differs. Check the pinned numerical environment.")
        pairs.append((row, data))
    origin = np.zeros((1, 2))
    for name in BACKGROUNDS:
        (baseline, control), *rest = [(r, data) for r, data in pairs if r["background"] == name]
        before = posterior(control, geometry(control, baseline)).distribution(origin)
        original = math.exp(before.quantile(.5)[0])
        if abs(original - float(baseline["vent_cm"])) > .001:
            raise ValueError("Control differs from earlier fit")
        model = geometry(rest[0][1], rest[0][0])
        # Fix the survey geometry including the proxy, while fitting only the original beds.
        p = posterior(control, model)
        vent = p.distribution(origin)
        local = math.exp(vent.quantile(.5)[0])
        for row, augmented in rest:
            if model != geometry(augmented, row):
                raise ValueError("Different geometry across thresholds")
            site = augmented.xy[augmented.reported_minimum]
            bed = p.distribution(site, noise=True)
            median, limit = float(row["vent_cm"]), int(row["minimum_cm"])
            check = bounds(vent, bed, limit, median)
            if joint:
                pair = condition(vent, bed, cross_covariance(p, site), limit, check, median)
                yield dict(background=name, scope=row["scope"], minimum_cm=limit,
                           event_pct=change(pair["event_vent_cm"], local), **pair)
                continue
            yield dict(background=name, scope=row["scope"], minimum_cm=limit,
                       omit_vent_cm=original, location_vent_cm=local, point_vent_cm=median,
                       location_pct=change(local, original), point_pct=change(median, local),
                       predicted_bed_cm=math.exp(bed.quantile(.5)[0]),
                       **check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write into a new file instead of comparing.")
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    output = args.output
    with legacy.using_numerics("accelerated"):
        rows = list(calculate(args.joint))
    if output:
        with output.open("xb") as stream:
            stream.write(encode(rows))
        return
    saved = records(AUDIT / ("joint.csv" if args.joint else "minima.csv"))
    for actual, expected in zip(rows, saved, strict=True):
        for k, v in actual.items():
            if isinstance(v, (str, bool)):
                if str(v) != expected[k]:
                    raise ValueError(f"Changed comparison at {k}")
            elif not math.isclose(v, float(expected[k]), rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError(f"Changed result at {k}")
    label = "joint medians" if args.joint else "marginal bounds"
    print(f"Checked {len(rows)} {label} across both location-only mixtures.")


if __name__ == "__main__":
    main()
