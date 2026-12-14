"""Known-total completion forecasts for the 37 paired Pollena sections.

The fitting total at the target site is absent from both factors of the
training likelihood. Its one revealed component enters only after the
unrestricted predictive Gaussian mixture has been constructed.
"""

from csv import DictReader
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr, logsumexp

from benchmarks.mediterranean_airfall import PROJECT, STEM, centimetres
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from . import partial_exposure
from .enco_censored import CANDIDATES, CROSSWIND_POLAR
from .enco_pollena import CASE, INPUT
from .enco_tail import cases


REPORTED = "0ac8319c9adb39379ac6d9669fc2912f81f50b666bb0a6dc8283a67c0ce93234"
LEDGER = "a7d394b82ff301501e431b150ae7cb1d32eb2901d5351c95dddeb523d98ec7dc"
WORKBOOK = "b3ac3172aada2019d3871263da854a04691fef018781afaf87778d5361f1d4be"
MODES = (CROSSWIND_POLAR, *CANDIDATES)
PANELS = ("complete", "with_minima")
CHECKS = (0, 18, 36)
LOG_2PI = np.log(2.*np.pi)


def read_table(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected survey revision at {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def source_table(root):
    """Trace each of the 123 accepted pairs of cells to the reported and fitting rows."""
    record = cases(root)[CASE]
    directory = root / "data/audits" / CASE
    cells = read_table(directory / "workbook-rows.csv", WORKBOOK)
    ledger = read_table(directory / "localities.csv", LEDGER)
    source = read_table(root / "data/inputs" / (STEM+"-reported.csv"), REPORTED)
    fitted = read_table(record["path"], INPUT)
    by_site = {r["id"]: r for r in ledger}
    by_row = {r["workbook_row"]: r for r in cells}
    if len(by_site) != len(ledger) or len(by_row) != len(cells) or len(fitted) != 123:
        raise ValueError("Duplicate locality or changed workbook")
    records = []
    for number, (fit, original) in enumerate(zip(fitted, source, strict=True), 2):
        label = fit["EvidenceID"]
        place = by_site[label]
        sheet = by_row[place["workbook_row"]]
        source_id = int(sheet["ID"])
        main = centimetres(sheet["472_PRIM"] or None)
        ash = centimetres(sheet["472_ASH"] or None)
        total = (main or 0)+(ash or 0)
        flag = sheet["EROSION_472"]
        if (place["accepted_id"] != label or label != f"DV472-{source_id:03d}" or total <= 0
                or place["main_m"] != sheet["472_PRIM"] or place["ash_m"] != sheet["472_ASH"]
                or place["erosion_472"] != flag or place["site"] != fit["Site"]
                or place["source_id"] != sheet["ID"] or place["value_cm"] != str(total)
                or any(fit[k] != original[k] for k in ("EvidenceID", "Site", "Lon", "Lat", "Reference"))):
            raise ValueError(f"Unmatched component identity at {label}")
        lon, lat = PROJECT.transform(float(sheet["X"]), float(sheet["Y"]))
        if (f"{lon:.9f}" != fit["Lon"] or f"{lat:.9f}" != fit["Lat"]
                or place["longitude"] != fit["Lon"] or place["latitude"] != fit["Lat"]):
            raise ValueError(f"Changed position at {label}")
        group = ("main-only" if not ash else "ash-only" if not main else
                 "erosion" if flag == "Y" else "complete")
        partial = group != "complete"
        kind = "lower_limit" if partial else "measurement"
        if (original["Kind"] != kind or place["kind"] != kind or fit["Kind"] != "measurement"
                or fit["Thickness"] != str(total) or fit["Reported_lower_limit_cm"] != (str(total) if partial else "")
                or original["Limit_cm" if partial else "Thickness"] != str(total)):
            raise ValueError(f"Different measurement policy at {label}")
        records.append(dict(evidence_id=label, source_id=source_id, workbook_row=int(sheet["workbook_row"]),
                            fitting_row=number, site=fit["Site"], longitude=lon, latitude=lat,
                            utm33n_e_m=sheet["X"], utm33n_n_m=sheet["Y"], erosion_flag=flag,
                            main_cm=main, ash_cm=ash, total_cm=total, reported_kind=kind, group=group))
    table = pd.DataFrame(records).sort_values("source_id").reset_index(drop=True)
    for col in ("main_cm", "ash_cm"):
        table[col] = table[col].astype("Int64")
    if (not table.evidence_id.is_unique or table.duplicated(["utm33n_e_m", "utm33n_n_m"]).any()
            or table.duplicated(["longitude", "latitude"]).any()
            or table.group.value_counts().to_dict() != {"complete": 37, "erosion": 17, "main-only": 51, "ash-only": 18}):
        raise ValueError("Repeated site or changed evidence counts. Review the holdout design.")
    indexed = table.set_index("source_id")
    if (indexed.loc[36, "ash_cm"] != 0 or indexed.loc[36, "group"] != "main-only"
            or indexed.loc[101, "erosion_flag"] != "N/A" or indexed.loc[101, "group"] != "complete"):
        raise ValueError("Changed explicit zero or unknown erosion case")
    data, meta = audited_data(record["path"])
    report = json.loads((record["folder"] / "report.json").read_text())
    if (meta["input_sha256"] != INPUT or report["input_sha256"] != INPUT
            or meta["vent_lonlat"] != report["vent_lonlat"] or data.censored.any()
            or len(np.unique(data.xy, axis=0)) != len(table)):
        raise ValueError("Changed original Pollena evidence")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    ordered = table.set_index("fitting_row").loc[data.row_ids]
    np.testing.assert_array_equal(ordered.group != "complete", data.reported_minimum)
    np.testing.assert_allclose(data.log_value, np.log(ordered.total_cm), atol=1.e-14, rtol=0.)
    # Canonical sorting of these distinct sites depends only on coordinates.
    np.testing.assert_array_equal(np.lexsort((data.xy[:, 1], data.xy[:, 0])), np.arange(len(table)))
    return table, data, meta["vent_lonlat"][1]


def gaussian_block(target, known, readings, means, covariance):
    """Condition only on readings at known positions, with all log-density constants."""
    if len(known) == 0:
        return np.zeros(len(means)), means[:, target], covariance[np.ix_(target, target)]
    if np.intersect1d(known, target).size:
        raise ValueError("The forecast target must be absent from the training likelihood")
    chol = np.linalg.cholesky(covariance[np.ix_(known, known)])
    residual = readings[known]-means[:, known]
    white = solve_triangular(chol, residual.T, lower=True)
    proj = solve_triangular(chol, covariance[np.ix_(known, target)], lower=True)
    score = -.5*(white*white).sum(axis=0)-np.log(chol.diagonal()).sum()-.5*len(known)*LOG_2PI
    post = means[:, target]+white.T @ proj
    cov = covariance[np.ix_(target, target)]-proj.T @ proj
    return score, post, .5*(cov+cov.T)


def one_step(i, readings, means, covariance):
    """Independent check by the inverse and log determinant of the full training block."""
    keep = np.arange(len(readings)) != i
    cov = covariance[np.ix_(keep, keep)]
    sign, logdet = np.linalg.slogdet(cov)
    if sign != 1.:
        raise ArithmeticError("Nonpositive covariance determinant")
    precision = np.linalg.inv(cov)
    residual = readings[keep]-means[:, keep]
    alpha = residual @ precision
    cross = covariance[keep, i]
    score = -.5*(np.sum(alpha*residual, axis=1)+logdet+keep.sum()*LOG_2PI)
    mu = means[:, i]+alpha @ cross
    var = covariance[i, i]-cross @ precision @ cross
    return score, mu, var


@dataclass
class Forecast:
    logw: np.ndarray
    mu: np.ndarray
    var: np.ndarray

    def row(self, index):
        """Expand group variances in the same group-major order as means and priors."""
        return Forecast(self.logw[index], self.mu[index],
                        np.repeat(self.var[index], self.mu.shape[1]//self.var.shape[1]))

    def normalize(self):
        if (not np.isfinite(self.logw).all() or not np.isfinite(self.mu).all()
                or not np.isfinite(self.var).all() or not (self.var > 0.).all()):
            raise ArithmeticError("Invalid predictive Gaussian")
        self.logw -= logsumexp(self.logw, axis=1, keepdims=True)


def empty(n, groups=256, shapes=882):
    return Forecast(np.empty((n, groups*shapes)), np.empty((n, groups*shapes)), np.empty((n, groups)))


def forecast(data, latitude, positions, mode):
    """All 37 leave-one-out mixtures plus one-step and target perturbation controls."""
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(mode, data.xy, axis, data.xy)
    if geometry.mode != mode or data.censored.any() or len(positions) != 37:
        raise ValueError("Require the fixed point survey and exact known locations")
    fixed = np.flatnonzero(data.reported_minimum)
    np.testing.assert_array_equal(np.sort(positions), np.flatnonzero(~data.reported_minimum))
    primary, direct = empty(len(positions)), empty(len(CHECKS))
    totals = data.log_value[positions]
    left = [np.delete(np.arange(len(positions)), k) for k in range(len(positions))]
    n = 0
    for gid, group in enumerate(partial_exposure.groups_for(data, axis, geometry)):
        sl = slice(gid*882, (gid+1)*882)
        n += len(group.mean)
        covariance = group.gram+np.diag(group.independent**2+data.log_sd**2+1.e-9)
        prior = np.log(group.prior)+geometry.log_shape_prior
        first, mu, var = gaussian_block(positions, fixed, data.log_value, group.mean, covariance)
        for k, other in enumerate(left):
            next_score, m, v = gaussian_block([k], other, totals, mu, var)
            primary.logw[k, sl] = first+next_score+prior
            primary.mu[k, sl] = m[:, 0]
            primary.var[k, gid] = v.item()
            if k in CHECKS:
                changed = totals.copy()
                changed[k] += np.log(11.)
                altered = gaussian_block([k], other, changed, mu, var)
                for orig, test in zip((next_score, m, v), altered, strict=True):
                    if not np.array_equal(orig, test):
                        raise ArithmeticError("A held total leaked into its own forecast")
                score, mean, variance = one_step(positions[k], data.log_value, group.mean, covariance)
                idx = CHECKS.index(k)
                direct.logw[idx, sl] = score+prior
                direct.mu[idx, sl] = mean
                direct.var[idx, gid] = variance
    if n != 225792 or gid != 255:
        raise ArithmeticError("Incomplete prior")
    primary.normalize()
    direct.normalize()
    return primary, direct, geometry


def tail(forecast, log_part, x, rate):
    """Log survival after observing one component. The common density constant cancels."""
    x = np.asarray(x, dtype=float)
    if (not 0. <= rate < np.inf or not np.isfinite(log_part) or x.ndim != 1
            or not np.isfinite(x).all() or (x < log_part).any()):
        raise ValueError("Expected finite thresholds at or above the observed part")
    shift = -rate*forecast.var
    shifted = forecast.mu+shift
    base = forecast.logw+rate*(log_part-forecast.mu-.5*shift)
    sd = np.sqrt(forecast.var)

    def evidence(level):
        return logsumexp(base + log_ndtr((shifted-level)/sd))

    denom = evidence(log_part)
    result = np.array([evidence(level)-denom for level in x])
    if not np.isfinite(result).all() or (result > 1.e-9).any():
        raise ArithmeticError("Invalid predictive log probability")
    return np.minimum(0., result)


def check_tilt(forecast, event, rate):
    """Compare the vectorized scalar tilt with the shared partial-exposure implementation."""
    n = len(forecast.mu)//256
    if len(event.xy) != 1:
        raise ValueError("One masked report required")
    for sl in (slice(0, n), slice(127*n, 128*n), slice(-n, None)):
        m, v = forecast.mu[sl], forecast.var[sl]
        np.testing.assert_array_equal(v, v[0])
        shift, factor = partial_exposure.tilt(m[:, None], v[:1], event, rate)
        np.testing.assert_allclose(shift, -rate*v[0], atol=1.e-12)
        correction = np.log(rate) if rate else 0.
        expected = rate*(event.log_value[0]-m+.5*rate*v)+correction
        np.testing.assert_allclose(factor, expected, rtol=1.e-12, atol=1.e-12)
