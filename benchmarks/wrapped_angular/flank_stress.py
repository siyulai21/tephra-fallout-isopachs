"""Refit targeted alternatives to the wrapped prior in isolation from production fits."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.wrapped_angular import geometry
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from .flank import CASE, HERE, LANDMARKS, RELEASED

NATIVE_HEAT = geometry.heat_weights
NATIVE_MEAN = geometry.transported_mean


def shorter_heat(power):
    amps = NATIVE_HEAT(power)
    length2 = -2 * np.log(amps[1] ** 2 / (2 * amps[0] ** 2))
    weights = np.exp(-0.5 * length2 * (np.arange(len(amps)) / 2) ** 2)
    weights[1:] *= 2
    return np.sqrt(np.dot(amps, amps) * weights / weights.sum())


def compact_transport(xy, axis, scale, continuation, rule):
    parent = geometry.Continuation(RELEASED, continuation.inner_radius_km, continuation.upwind_variance)
    advected = NATIVE_MEAN(xy, axis, scale, parent)
    p = xy * [1 / axis, axis]
    radius = np.linalg.norm(p, axis=1)
    q = np.hypot(radius, scale)
    reach, e, bearing = np.asarray(geometry.SHAPES).T[:, :, None]
    short = np.minimum(reach, np.sqrt(reach * scale))
    drift = e / (reach * (1 - e)) if rule == "shared-drift" else np.zeros_like(e)
    alpha = drift + 1 / short
    along = (np.sin(bearing) * p[:, 0] + np.cos(bearing) * p[:, 1]) * np.sqrt(
        np.maximum(0.0, 1 - (radius / (2 * 6371.007180918)) ** 2)
    )
    compact = (
        np.log(100.0)
        + np.log1p(alpha * q)
        - np.log1p(alpha * scale)
        - 3 * np.log(q / scale)
        - alpha * (q - scale)
        + drift * along
    )
    compact = np.tile(compact, (3, 1))
    if rule == "shared-dilution":
        compact += advected - np.tile(NATIVE_MEAN(xy, axis, scale), (3, 1))
    return np.concatenate(
        [np.logaddexp(advected + np.log1p(-f), compact + np.log(f)) for f in geometry.SOURCE_FRACTIONS]
    )


@contextmanager
def specification(rule):
    with ExitStack() as stack:
        if rule == "shorter-correlation":
            stack.enter_context(patch.object(geometry, "heat_weights", shorter_heat))
            yield RELEASED
        else:
            if rule == "five-fractions":
                nodes, weights = np.polynomial.legendre.leggauss(5)
                stack.enter_context(patch.object(geometry, "SOURCE_FRACTIONS", (1 + nodes) / 2))
                stack.enter_context(patch.object(geometry, "FRACTION_WEIGHTS", weights / 2))
            else:
                stack.enter_context(
                    patch.object(
                        geometry,
                        "two_reach_mean",
                        lambda xy, axis, s, c: compact_transport(xy, axis, s, c, rule),
                    )
                )
            yield "two-reach"


def compare(rule):
    path = resolve_dataset(CASE)
    data, meta = audited_data(path)
    lat = meta["vent_lonlat"][1]
    source = source_for(meta, data)
    forward = make_laea_transform(*meta["vent_lonlat"])[0]
    xy = np.array([forward.transform(*t) for t in LANDMARKS.values()])
    rows = []
    with specification(rule) as mode:
        dep, _, _, _ = fit(data, lat, source, continuation=mode)
        values = dict(zip(LANDMARKS, np.exp(dep.quantiles(xy, (0.5,))[0]), strict=True))
        for k, train, test in partitions(data, meta, path):
            _, _, ev, _ = fit(train, lat, source, target=test, continuation=mode)
            rows.append(
                dict(
                    specification=rule,
                    input_sha256=meta["input_sha256"],
                    fold=k,
                    **values,
                    nll=-np.mean(ev["log_score"]),
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "specification-checks.csv")
    args = parser.parse_args()
    rows = []
    for rule in ("shorter-correlation", "five-fractions", "shared-drift", "shared-dilution"):
        rows.extend(compare(rule))
        print(rule, flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
