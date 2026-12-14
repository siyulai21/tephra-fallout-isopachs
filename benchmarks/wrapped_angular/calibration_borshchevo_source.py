"""Separate report-production and archive editions, including quantile and posterior identities."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry, fitting, report

from .calibration_receipts import require
from .calibration_snapshots import BASE, EXPECTED, check_loaded, signature

PRODUCTION = "4fcad0315a1d591d52abdaba7d6ad77aa357c3fe"
REFERENCE = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
SOURCES = {
    PRODUCTION: (50, "83abb07608136a47e94b52c34355a7c978450e6f75e73e00a3a67c9afbd8518a",
                 "71397d82c99ed0e6de4766097745cf63617071fd3bca8d798c04aa1f9db056d2", "crosswind-polar"),
    REFERENCE: (51, "4683f2a99362b723cbcc997cfdc0d10aa930123c4ebf77a6bdd54a7994768b08",
                "d0786b9a3db1e05aacc71acbae2ac8b2e91d72b1030e5a57eebfbc6fb902846c", "local-direction"),
}


def identity():
    require(REFERENCE == BASE and EXPECTED[BASE] == SOURCES[REFERENCE][1], "Changed archive reference")
    root = Path(fitting.__file__).resolve().parents[4]
    for name, module in tuple(sys.modules.items()):
        if name.startswith("src.") and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            require(path.is_relative_to(root/"src"), "Mixed historical source trees")
    count, digest = signature(root)
    matches = [commit for commit, pair in SOURCES.items() if pair[:2] == (count, digest)]
    require(len(matches) == 1, "Unknown source snapshot")
    commit = matches[0]
    if commit == BASE:
        check_loaded(BASE)
    engine = report.engine_sha256()
    default = fitting.DEFAULT_CONTINUATION
    require(SOURCES[commit][2:] == (engine, default), "Engine or default mismatch")
    return dict(commit=commit, source_files=count, source_sha256=digest, engine_sha256=engine,
                default=default, matches_report=engine == SOURCES[PRODUCTION][2])


def verify_identity(record):
    commit = record["commit"]
    require(commit in SOURCES and SOURCES[commit] == (
        record["source_files"], record["source_sha256"], record["engine_sha256"], record["default"]
    ), "Different historical model")
    require(record["report_engine"] == SOURCES[PRODUCTION][2]
            and record["matches_report"] == (commit == PRODUCTION)
            and record["matches_report"] == (record["report_engine"] == record["engine_sha256"]),
            "Report identity failed to distinguish archive and production")


def support(cont):
    """The production polar model had no optional directional columns."""
    return float(getattr(cont, "support", 0.))


def checked_geometry(data, latitude):
    axis = EarthDomain.wgs84(latitude).axis_scale
    mode = fitting.DEFAULT_CONTINUATION
    c = geometry.Continuation.from_training(mode, data.xy, axis, data.xy)
    require(c.mode == "crosswind-polar" and support(c) == 0., "Unexpected effective continuation")
    require(mode == "crosswind-polar" or hasattr(c, "support"), "Missing support after local request")
    widths = {geometry.basis(data.xy, axis, s, 2., p, "wrapped", c).shape[1]
              for s in geometry.SCALES for p in (1., 2.)}
    require(widths == {120}, "Unexpected basis dimension")
    return dict(mode=c.mode, support=support(c), axis=float(axis), inner_radius_km=float(c.inner_radius_km),
                upwind_variance=list(c.upwind_variance), columns=120)


def array_digest(pairs):
    """Unambiguous names, little-endian dtype, dimensions and numbers in fixed order."""
    obj = sha256()
    seen = set()
    for name, data in pairs:
        values = np.asarray(data)
        require(name not in seen and values.dtype.kind in "fiu" and np.isfinite(values).all(),
                "Repeated array identity or unsupported component")
        seen.add(name)
        x = np.ascontiguousarray(values, dtype="<f8" if values.dtype.kind == "f" else "<i8")
        obj.update(json.dumps([name, x.dtype.str, x.shape], separators=(",", ":")).encode()+b"\n")
        obj.update(x.tobytes())
    require(seen, "No numerical components")
    return obj.hexdigest()


def posterior_digests(posterior):
    components = np.array([row[:2] for row in posterior.parts], dtype=np.int64)
    completed = np.stack([row[2] for row in posterior.parts])
    coefficients, covariance = [], []
    for gid in sorted(posterior.geometry):
        ix, j, _, _, beta, cov = posterior.geometry[gid]
        np.testing.assert_array_equal(np.flatnonzero(components[:, 0] == gid), ix)
        np.testing.assert_array_equal(components[ix, 1], j)
        coefficients.extend([(f"{gid}-index", ix), (f"{gid}-beta", beta)])
        covariance.append((f"{gid}-covariance", cov))
    return dict(ordered_labels=array_digest([("labels", components)]),
                weights=array_digest([("weights", posterior.weights)]),
                coefficient_means=array_digest(coefficients),
                conditional_covariance=array_digest(covariance),
                completed_reports=array_digest([("log_cm", completed)]))


def median_diagnostic(law, forecast):
    """Trace the common 48-step rule. Compare with the actual engine's returned log median."""
    sd = np.sqrt(np.maximum(law.variances, 1.e-16))
    lo, hi = law.means.min(axis=0), law.means.max(axis=0)
    x = np.clip(law.weights @ law.means, lo, hi)
    stopped = False
    for step in range(48):
        u = (x-law.means)/sd
        residual = law.weights @ ndtr(u)-.5
        if np.max(np.abs(residual)) < 2.e-12:
            stopped = True
            break
        lo = np.where(residual < 0., x, lo)
        hi = np.where(residual > 0., x, hi)
        pdf = law.weights @ (np.exp(-.5*u*u)/sd)/np.sqrt(2.*np.pi)
        jump = x-residual/np.maximum(pdf, 1.e-14)
        x = np.where((jump >= lo) & (jump <= hi), jump, (lo+hi)/2.)
    end = np.abs(law.cdf(x)-.5)
    candidates = np.flatnonzero(end >= 2.e-12)
    returned = law.quantile(.5)
    residual = np.abs(law.cdf(returned)-.5)
    require(np.all(np.abs(np.log(forecast)-returned) <= 1.e-8), "Repeated median changed")
    return dict(evaluations=step+1, stopped=stopped, pre_fallback_max=float(end.max()),
                fallback_candidates=candidates.tolist(), final_residual=residual.tolist(),
                final_max=float(residual.max()), max_log_shift=float(np.max(np.abs(x-returned))))


def check_medians(record):
    for law in ("bed", "regional"):
        data = record["medians"][law]
        require(data["final_max"] == max(data["final_residual"]) < 1.e-9
                and len(data["final_residual"]) == 55, "Excess test median residual")
        require(not data["stopped"] or not data["fallback_candidates"], "Unexpected early Newton exit")
        if record["commit"] == PRODUCTION or not data["fallback_candidates"]:
            require(data["max_log_shift"] <= 1.e-8, "Unexpected fallback in the marginal comparison")
