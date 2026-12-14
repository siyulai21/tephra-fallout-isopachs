"""Analytic, Bessel and direct full-basis checks of the independent-volume quadrature."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import i0e

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation,
    LOCAL_DIRECTION,
    NORMALIZED_TRANSPORT,
    TAPERED_ADVECTION,
    SCALES,
    SHAPES,
    basis,
    transported_mean,
    log_planar_amplification,
)
from .volume_disk import Disk, KERNEL_D, LEVELS, coefficients, harmonics, integrate, radial_terms, shape_mean
from .volume_proposal import D, reference_centres


def bessel(scale, reach, e):
    """Independent radial integration. Ordinary label, zero opposing-ray penalty.

    Integrate the angular exponential analytically. Scale out the largest
    possible advective term on a tangent plane before using adaptive quadrature.
    """
    alpha = 1 / (reach * (1 - e))
    bound = alpha * scale * (1 - np.sqrt(1.0 - e**2))

    def ring(r):
        q = np.hypot(r, scale)
        drift = alpha * e * r * np.sqrt(max(0.0, 1.0 - (r / KERNEL_D) ** 2))
        factor = (1.0 + alpha * q) / (1.0 + alpha * scale) * (scale / q) ** 3
        return 2 * np.pi * 1e-3 * r * factor * i0e(drift) * np.exp(drift - alpha * (q - scale) - bound)

    value, error = quad(ring, 0.0, D, epsabs=0.0, epsrel=1.0e-11, limit=500, points=2.0 ** np.arange(14))
    if error > value * 1.0e-10:
        raise ArithmeticError("Independent integral failed")
    return np.log(value) + bound


def check_disk():
    geometry = Continuation(LOCAL_DIRECTION, 19.6, (0.0,) * 16, 0.6)
    grid = [Disk(geometry, lev) for lev in LEVELS]
    names = ("coarse", "fine", "check")
    rows = []

    def record(label, target, values):
        rows.append(
            dict(
                test=label,
                target=float(target),
                **{name: float(v - target) for name, v in zip(names, values, strict=True)},
            )
        )

    def field(g, s, j):
        return integrate(shape_mean(g.r, g.theta, s, j, g.continuation), g.log_area)

    ids = [i for i, (reach, e, _) in enumerate(SHAPES) if e == 0.0]
    labels = [(s, j) for s in SCALES for j in ids]
    controls = []
    for (s, j), analytic in zip(labels, reference_centres(), strict=True):
        reach = SHAPES[j][0]
        independent = bessel(s, reach, 0.0)
        controls.append(abs(analytic - independent))
        record(f"isotropic-{s:g}-{reach:g}", independent, [field(g, s, j) for g in grid])
    record(
        "area",
        np.log(np.pi * D**2 * 1.0e-5),
        [integrate(np.zeros((len(g.r), len(g.theta))), g.log_area) for g in grid],
    )
    tilt = 3.5

    def normalized(g):
        law = np.log(tilt / (-np.expm1(-tilt) * np.pi * D**2 * 1.0e-5)) - tilt * (g.r / D) ** 2
        return integrate(np.broadcast_to(law[:, None], (len(law), len(g.theta))), g.log_area)

    record("tilt", 0.0, [normalized(g) for g in grid])
    extreme = SHAPES.index((30.0, 0.98, 0.0))
    record("drift", bessel(192.0, 30.0, 0.98), [field(g, 192.0, extreme) for g in grid])
    z = np.random.default_rng(10).standard_normal((1, 125))

    def shifted(g, delta):
        u = (coefficients(g.radial(48.0, 2.0, 1.0), z) @ g.angular)[0] + g.trend(
            48.0, 2 * len(SHAPES) + extreme
        )
        return integrate(u + delta, g.log_area) - integrate(u, g.log_area)

    for delta in (-250.0, 250.0):
        record(f"shift-{delta:+g}", delta, [shifted(g, delta) for g in grid])
    return rows, max(controls)


def check_api():
    rng = np.random.default_rng(20261214)
    r = np.r_[0.0, 0.101, 2.0, 3.0, 10.0, 13.997, 14.0, 14.005, 105.0, 350.0, 2500.0, 8131.0, 0.97 * D]
    theta = np.r_[0.0, rng.uniform(-np.pi, np.pi, 4)]
    axis = EarthDomain.wgs84(-37.0).axis_scale
    xy = (
        r[:, None, None] * np.column_stack((np.sin(theta) * axis, np.cos(theta) / axis))[None, :, :]
    ).reshape(-1, 2)
    errors = {"trend": 0.0, "basis": 0.0, "planar": 0.0}
    for scale in SCALES:
        for mode in (LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION, "crosswind-polar"):
            geo = Continuation(mode, 14.0, tuple(rng.random(16)), 0.77 if mode != "crosswind-polar" else 0.0)
            target = transported_mean(xy, axis, scale, geo)
            got = np.array([shape_mean(r, theta, scale, i, geo).ravel() for i in range(len(target))])
            errors["trend"] = max(errors["trend"], float(np.max(np.abs(got - target))))
            if mode == LOCAL_DIRECTION:
                shift = log_planar_amplification(scale, *np.tile(np.array(SHAPES).T[:2], 3))
                translated = Continuation(NORMALIZED_TRANSPORT, 14.0, geo.upwind_variance, geo.support)
                diff = target - shift[:, None] - transported_mean(xy, axis, scale, translated)
                errors["planar"] = max(errors["planar"], float(np.max(np.abs(diff))))
            for amplitude in (1.0, 2.0):
                for power in (1.0, 2.0):
                    b = basis(xy, axis, scale, amplitude, power, "wrapped", geo)[:, 1:]
                    terms = radial_terms(r, scale, amplitude, power, geo)
                    got = coefficients(terms, np.eye(b.shape[1])) @ harmonics(theta)
                    errors["basis"] = max(
                        errors["basis"], float(np.abs(got.reshape(b.shape[1], -1) - b.T).max())
                    )
    return errors


def controls():
    rows, difference = check_disk()
    return {"max_isotropic_log_error": float(difference), "max_api_errors": check_api(), "disk": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete control record here")
    args = parser.parse_args()
    result = json.dumps(controls(), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
