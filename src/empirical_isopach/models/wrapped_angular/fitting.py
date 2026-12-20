"""Fit the shared wrapped field and replay historical source-area experiments."""

import json
from hashlib import sha256
from importlib.resources import files
import numpy as np
from scipy.special import logsumexp, stdtr
from ... import __name__ as PACKAGE
from ...core.earth import EarthDomain
from .geometry import DEFAULT_CONTINUATION, LOCAL_MODES, Continuation
from .field import RegionalField, Deposit
from .regional import Posterior
from .source import coordinates, proposals, log_shape, amplitude_proposal, conditional_weights, predictive


def evidence_fingerprint(data):
    """Identity of the numeric likelihood and coordinates, independent of reported-minimum provenance."""
    data = data.canonical()
    h = sha256()
    for values in (
        data.xy,
        data.log_value,
        data.log_sd,
        data.censored,
        data.lower_censored,
        data.interval_log_upper,
    ):
        h.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return h.hexdigest()


def source_for(meta, data=None):
    """Use independently mapped moments only when the fitting edition and registered vent match."""
    ledger = files(PACKAGE).joinpath("assets/wrapped-source-areas.json")
    candidates = [r for r in json.loads(ledger.read_text()) if np.array_equal(r["vent_lonlat"], meta["vent_lonlat"])]
    def geometry(row):
        return {key: value for key, value in row.items() if key not in {"numeric_evidence_sha256", "source_role"}}
    for row in candidates:
        if row["input_sha256"] == meta["input_sha256"]:
            return geometry(row)
    if data is None or not candidates:
        return None
    target = evidence_fingerprint(data)
    for row in candidates:
        if row["numeric_evidence_sha256"] == target:
            return geometry(row)
    # PROJ and NumPy releases can round projected coordinates and logarithms differently.
    # Re-read the signed CSV in this runtime so qualifier-only equivalence is exact.
    from ...core.catalog import data_directory, datasets
    from ...core.observations import read_observations
    catalog = {record["slug"]: record for record in datasets()}
    for row in candidates:
        record = catalog.get(row["slug"])
        if record is None:
            continue
        for edition in (record, *record.get("previous_inputs", [])):
            path = data_directory() / edition["file"]
            if sha256(path.read_bytes()).hexdigest() == row["input_sha256"]:
                reference, _ = read_observations(path)
                if evidence_fingerprint(reference) == target:
                    return geometry(row)
                break
    return None


def regional_source(source, continuation):
    """A convex hull of possible outlets locates emissions without defining a deposit footprint."""
    if not source or continuation == "original" or source.get("area_km2") is None:
        return source
    role = source.get("source_role")
    if role is None and source.get("basis") == "event-envelope" and source.get("source_sha256"):
        ledger = files(PACKAGE).joinpath("assets/wrapped-source-areas.json")
        role = next((r.get("source_role") for r in json.loads(ledger.read_text())
                     if r.get("source_sha256") == source["source_sha256"]), None)
    if role == "outlet-locations":
        return {**source, "source_role": role, "mapped_area_km2": source["area_km2"], "area_km2": None}
    return source


def source_mask(xy, source):
    if source is None or source["area_km2"] is None:
        return np.zeros(len(xy), bool)
    return np.linalg.norm(coordinates(xy, source), axis=1) < 2.0


def condition(data, latitude, *, covariance="wrapped", bound_power=12, continuation=DEFAULT_CONTINUATION,
              survey_xy=None):
    """Fit the regional predictor from training data alone, without a target or map draws."""
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Lower-only records must first use the public reported-minimum fitting policy")
    if survey_xy is None:
        survey_xy = data.xy
    geometry = Continuation.from_training(continuation, survey_xy, EarthDomain.wgs84(latitude).axis_scale, data.xy)
    return Posterior.fit(data, latitude, power=bound_power, covariance=covariance, continuation=geometry)


def _fit_regional(data, latitude, target, survey_xy, covariance, bound_power, continuation):
    posterior = condition(data, latitude, covariance=covariance, bound_power=bound_power,
                          continuation=continuation, survey_xy=survey_xy)
    geometry = posterior.continuation
    regional = RegionalField.from_fit(posterior)
    bed = posterior.distribution(target.xy, True, target.log_sd)
    scores = dict(
        row_id=target.row_ids,
        kind=np.where(target.interval, "interval", np.where(target.censored, "upper", "point")),
        log_score=bed.score(target),
        cdf=bed.cdf(target.log_value),
        primary_median_cm=np.exp(regional.distribution(target.xy).quantile(0.5)),
        bed_median_cm=np.exp(bed.quantile(0.5)),
    )
    diagnostics = dict(**posterior.detail, covariance=covariance)
    if geometry.mode != "original":
        diagnostics.update(continuation=geometry.mode, inner_radius_km=geometry.inner_radius_km)
        if geometry.upwind_variance:
            diagnostics["upwind_variance_by_22_5_deg"] = list(geometry.upwind_variance)
        if geometry.mode in LOCAL_MODES:
            diagnostics["directional_support"] = geometry.support
    return Deposit(regional, None, regional.coherent()), posterior, scores, diagnostics


def fit(
    data, latitude, *, target=None, covariance="wrapped", bound_power=12, continuation=DEFAULT_CONTINUATION,
):
    """Condition the same wrapped likelihood and thickness field on every accepted row."""
    target = data if target is None else target
    deposit, posterior, scores, diagnostics = _fit_regional(
        data, latitude, target, data.xy, covariance, bound_power, continuation,
    )
    diagnostics["training_rows"] = data.row_ids.tolist()
    return deposit, posterior, scores, diagnostics


def fit_historical(
    data, latitude, source=None, target=None, *, covariance="wrapped", bound_power=12, refined_source=True,
    continuation=DEFAULT_CONTINUATION,
):
    """Replay the archived fit with its separate, conditionally paired source excess."""
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Lower-only records must first use the public reported-minimum fitting policy")
    target = data if target is None else target
    source = regional_source(source, continuation)
    inner = source_mask(data.xy, source)
    if inner.all():
        raise ValueError("The source partition leaves no exterior stations to identify the regional field")
    # With no local thickness the amplitude of a spatially coherent excess is
    # unidentified. The reference surface is conditional on regional fallout.
    if continuation != "original" and not inner.any() and source and source.get("area_km2") is not None:
        source = {**source, "mapped_area_km2": source["area_km2"], "area_km2": None,
                  "local_status": "no training section in the source neighborhood"}
    outer = data.subset(~inner)
    shared, posterior, scores, diagnostics = _fit_regional(
        outer, latitude, target, data.xy, covariance, bound_power, continuation,
    )
    regional, bank = shared.regional, shared.bank
    local = source_mask(target.xy, source)
    scores["source_neighborhood"] = local
    diagnostics.update(source_rows=data.row_ids[inner].tolist(), exterior_rows=outer.row_ids.tolist())
    if continuation != "original":
        diagnostics["local_status"] = (source or {}).get("local_status")
    deposit = Deposit(regional, source, bank)
    if source is None or source["area_km2"] is None:
        return deposit, posterior, scores, diagnostics
    local_data, held = data.subset(inner), target.subset(local)
    locations, held_locations = coordinates(local_data.xy, source), coordinates(held.xy, source)
    n_local = len(local_data.xy)
    values = bank(np.vstack([source["centroid_km"], local_data.xy, held.xy]))
    centres = values[:, :, 0]
    n = values.shape[1]
    power, count = (14, 25) if refined_source else (11, 12)
    chosen = np.empty((2, n, count, 5))
    log_score = np.empty((2, n, len(held.xy)))
    log_cdf = np.empty_like(log_score)
    ess = np.empty((2, n))
    for k in range(2):
        prior, branch = proposals(power, 31657 + 7919 * (k + 1), with_branch=True)
        unit = prior.copy()
        unit[:, 0] = 0.0
        shape = log_shape(unit, locations, 2.0)
        test_shape = log_shape(unit, held_locations, 2.0)
        rng = np.random.default_rng(np.random.SeedSequence([31657, k, 149]))
        for j, row in enumerate(values[k]):
            z = row[1 : n_local + 1]
            params, ratio = (
                amplitude_proposal(prior, branch, z, row[0], shape, local_data)
                if refined_source
                else (prior, 0.0)
            )
            weights = conditional_weights(z, row[0], shape + params[:, None, 0], params, local_data, ratio)
            ess[k, j] = np.exp(-logsumexp(2 * weights))
            idx = np.searchsorted(np.exp(weights).cumsum(), (np.arange(count) + rng.random(count)) / count)
            chosen[k, j] = params[idx.clip(max=len(params) - 1)]
            if local.any():
                log_score[k, j], log_cdf[k, j] = predictive(
                    weights, row[1 + n_local :], row[0], test_shape + params[:, None, 0], params, held
                )
    deposit = Deposit(regional, source, bank, chosen, centres, prior_only=not n_local)
    if local.any():
        scores["log_score"][local] = logsumexp(log_score, axis=(0, 1)) - np.log(2 * n)
        scores["cdf"][local] = np.exp(logsumexp(log_cdf, axis=(0, 1)) - np.log(2 * n))
        scores["primary_median_cm"][local] = np.exp(deposit.quantiles(held.xy, (0.5,))[0])
        law = SourceBeds(deposit, held.xy, held.log_sd)
        scores["bed_median_cm"][local] = np.exp(law.quantile(0.5))
    diagnostics.update(
        source_proposals_per_region=2**power,
        conditional_source_draws=count,
        minimum_source_ess=float(ess.min()),
        median_source_ess=float(np.median(ess)),
    )
    return deposit, posterior, scores, diagnostics


class SourceBeds:
    """Predict preserved source-section thickness with its own Student-t scatter."""

    def __init__(self, deposit, xy, log_sd=0.0):
        params = deposit.params.reshape(-1, 5)
        count = deposit.params.shape[2]
        shape = log_shape(params, coordinates(xy, deposit.source), 2.0)
        peak = np.repeat(deposit.centres.ravel(), count)[:, None] + shape
        region = np.repeat(deposit.bank(xy).reshape(-1, len(xy)), count, axis=0)
        self.location = np.logaddexp(region, peak)
        self.scale = np.hypot(params[:, 4, None], log_sd)

    def cdf(self, y):
        return stdtr(4, (y - self.location) / self.scale).mean(axis=0)

    def quantile(self, p):
        from scipy.special import stdtrit

        ends = self.location + self.scale * stdtrit(4, p)
        lo, hi = ends.min(axis=0), ends.max(axis=0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            low = self.cdf(mid) < p
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        return 0.5 * (lo + hi)
