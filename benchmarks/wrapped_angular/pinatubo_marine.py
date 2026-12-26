"""Repeat the Layer C sensitivity study from released inputs. No new observations.

Run from a complete checkout. See data/audits/Pinatubo-1991/reaudit/README.md
for the comparisons, evidence qualifications, resource costs and commands.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pyproj
import scipy
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import REFERENCE, current_backend
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular import field, geometry, integrate, regional, report

from .bed_update import condition_on_bed
from .calibration_ranks import quantile_ranks
from .calibration_runs import survey_hash
from .enco_draws import empty_fields, quadrature
from .mixture_tails import log_tails


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_FILE = ROOT / "data/audits/Pinatubo-1991/reaudit/marine-sensitivity.json"
SLUG = "pinatubo-1991-layer-c"
ENGINE = "b8386d0b16fff5a6691693b8c6bed21c1d54f09f32267de7d75e75a8035dc722"
INPUTS = {
    "file": "f2726bad82f67bfc76cb74c83e6fa2499b36d9a25cfcc04e7cb9626a1d292aed",
    "reported_file": "2f895e0a143a0097a651cd25458059eff7c1b4e939ac70193b2b64a53ef4e8e8",
}
CAPS = {"SO95-17949": (27, 45), "SO95-17951": (43, 47), "SO95-17952": (38, 49), "SO95-17962": (20, 47)}
POINTS = ("WW-SCS-C", "W09-33", "W09-47", "W08-404")
CORES = ("WW-17923-1", "WW-17953-2", "WW-17953-3")
AIRFIELDS = ("AIR-RPLL", "AIR-RPLS")
MEASURE = "W09-47"
# Subset suffix is a bit mask in POINTS order. 0 and 15 are D and F.
SETS = ("D", *(f"s{k:02d}" for k in range(1, 15)), "F")
RESPONSE = ("F", "J", "U", "T", "V", "W")
CASES = (*SETS, *RESPONSE[1:], "L", "N", "P", "Z", "B", "A", "R", "K")
SEED = 967837
# One fixed look, 29 refits on two installations and three probabilities.
TARGETS = 2 * len(CASES) * 3
LEVELS = (0.025, 0.5, 0.975)
TRIALS = ((184237, 904271), (173493, 794127), (704892, 662375))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encoded(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


@dataclass
class Survey:
    data: object
    identifiers: dict
    latitude: float
    planet: EarthDomain
    edges: np.ndarray

    def mask(self, ids):
        require(set(ids) <= self.identifiers.keys(), "Unknown station")
        return np.isin(self.data.row_ids, [self.identifiers[i] for i in ids])


def survey():
    registry = json.loads((ROOT / "data/datasets.json").read_bytes())
    from benchmarks.wrapped_angular import wrapped_records
    item, = wrapped_records([q for q in registry["datasets"] if q["slug"] == SLUG])
    paths = {key: ROOT / "data" / item[key] for key in INPUTS}
    for key, path in paths.items():
        require(report.digest(path) == INPUTS[key], "Changed Pinatubo inputs")
    data, meta = read_observations(paths["file"])

    def ids(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return {row["EvidenceID"]: n for n, row in enumerate(csv.DictReader(f), 2)}

    rows = ids(paths["reported_file"])
    require(rows == ids(paths["file"]) and len(rows) == len(data.xy) == 235, "Station correspondence")
    require(set(data.row_ids) == set(rows.values()), "Station row ids")
    lat = meta["vent_lonlat"][1]
    planet = EarthDomain.wgs84(lat)
    edges = np.array([0.0, 3.0, 30.0, 300.0, max(planet.rho(data.xy)), planet.rho_max])
    site = Survey(data, rows, lat, planet, edges)
    for name, (v, _) in CAPS.items():
        q = data.subset(site.mask([name]))
        require(
            q.censored.item()
            and not q.lower_censored.item()
            and math.isclose(math.exp(q.log_value.item()), v),
            "Capacity definition",
        )
    require(
        not data.censored[site.mask(POINTS)].any() and not data.reported_minimum[site.mask(POINTS)].any(),
        "Indirect points",
    )
    return site


def training(site, name):
    require(name in CASES, "Unknown comparison")
    if name in SETS:
        bitmask = SETS.index(name)
        omit = [key for i, key in enumerate(POINTS) if not bitmask & (1 << i)]
    elif name == "L":
        omit = [
            key
            for key in site.identifiers
            if key.partition("-")[0] in {"WW", "W04", "W08", "W09", "S99", "SO95", "H01"}
        ]
        require(len(omit) == 43, "Offshore roster")
    else:
        omit = {"N": CAPS, "P": CAPS, "A": CORES[:1], "R": (*CORES, POINTS[0]), "K": AIRFIELDS}.get(name, ())
    q = site.data.subset(~site.mask(omit))
    if name in {"Z", "B"}:
        y = q.log_value.copy()
        for key, (_, length) in CAPS.items():
            y[site.mask([key])] = 80.0 if name == "Z" else math.log(length)
        q = replace(q, log_value=y)
    if name in RESPONSE:
        hit = site.mask([MEASURE])
        require(
            abs(q.log_value[hit].item() - math.log(1.5)) < 1e-14 and q.log_sd[hit].item() == 0,
            "Report baseline",
        )
        value = 2.0 if name in {"J", "T"} else 1.5
        extra = {"V": math.log(1.5), "W": math.log(2.0)}.get(name, 0.0)
        q = replace(
            q,
            log_value=np.where(hit, math.log(value), q.log_value),
            censored=q.censored | (hit if name in {"J", "U"} else False),
            log_sd=np.where(hit, extra, q.log_sd),
        )
    require(len(site.data.xy) - len(q.xy) == len(omit), "Wrong omissions")
    return q


def continuation(site, q):
    return geometry.Continuation.from_training(
        geometry.DEFAULT_CONTINUATION, q.xy, site.planet.axis_scale, q.xy
    )


def fit(site, name):
    q = training(site, name)
    c = continuation(site, site.data if name == "P" else q)
    post = regional.Posterior.fit(q, site.latitude, power=12, covariance="wrapped", continuation=c)
    require(report.numerical_checks(post.detail)["passed"], "Failed fit diagnostics")
    require(survey_hash(post.data) == survey_hash(q), "Training mismatch")
    return post


def batches(site, rule, size=96):
    order, bearings, phase = rule
    for i, (xy, w) in enumerate(earth_cells(site.planet, site.edges, order, bearings, 8.0, phase)):
        for j in range(0, len(w), size):
            yield i, xy[j : j + size], w[j : j + size] * 1e-5


def maps(site, law, rule):
    """Cell contributions to the integrals of the three pointwise quartile maps."""
    cells = []
    mean = np.zeros(5)
    for band, xy, area in batches(site, rule):
        d = law.distribution(xy)
        cuts = d.quantiles(integrate.PROBABILITIES)
        require(np.isfinite(cuts).all() and (np.diff(cuts, axis=0) >= 0).all(), "Quartile order")
        cells.append(np.exp(cuts) * area)
        mean[band] += math.exp(logsumexp(np.log(area) + d.log_expected_thickness()))
    masses = np.concatenate(cells, axis=1).reshape(3, 5, -1)
    require(np.isfinite(masses).all() and (masses.sum((1, 2)) > 0).all(), "Map mass")
    return masses, mean


def sample(law, n, seed):
    """Use the symmetric root and independent Gaussian rows indexed by stratum."""
    require(abs(math.fsum(law.weights) - 1) < 1e-12 and min(law.weights) > 0, "Component weights")
    d = law.groups[0].beta.shape[1]
    out = empty_fields(2 * n, d)
    cdf = law.weights.cumsum()
    cdf /= cdf[-1]
    keys = []
    for b in (0, 1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, b]))
        u = (np.arange(n) + rng.random(n)) / n
        keys.extend(np.searchsorted(cdf, np.minimum(u, np.nextafter(1.0, 0.0)), side="right"))
        rng.standard_normal(out=out.beta[n * b : n * (b + 1)])
    keys = np.asarray(keys)
    assigned = np.zeros(2 * n, int)
    for g in law.groups:
        rows = np.flatnonzero(np.isin(keys, g.index))
        if not len(rows):
            continue
        j = np.searchsorted(g.index, keys[rows])
        require(np.array_equal(g.index[j], keys[rows]), "Component order")
        eigen, v = np.linalg.eigh(g.covariance)
        require(eigen.min() > -1.0e-10, "Indefinite covariance")
        root = (v * np.sqrt(np.maximum(0.0, eigen))) @ v.T
        require(np.max(abs(root @ root.T - g.covariance)) < 1e-10, "Root precision")
        out.design[rows] = g.design
        out.shape[rows] = g.shape[j]
        out.beta[rows] = g.beta[j] + out.beta[rows] @ root.T
        assigned[rows] += 1
    require(np.all(assigned == 1) and np.isfinite(out.beta).all(), "Draw coverage")
    out.weights[:] = 0.5 / n
    return out


def budget(name):
    return 65536 if name in {"F", "J"} else 16384


def ranks(n):
    return [quantile_ranks(2 * n, Fraction(i, 40), targets=TARGETS, budgets=1) for i in (1, 20, 39)]


def simulate(site, name, law):
    n = budget(name)
    draws = sample(law, n, SEED)
    totals = [
        quadrature(law, draws, site.planet, site.edges, r).sum(1).reshape(2, n) for r in integrate.RULES
    ]
    coarse, fine = totals
    joint = np.quantile(fine, LEVELS)
    split = np.quantile(fine, LEVELS, axis=1).T
    bins = np.array(ranks(n))
    return dict(
        draws_per_population=n,
        quantiles_km3=joint.tolist(),
        means_km3=fine.mean(1).tolist(),
        by_population_km3=split.tolist(),
        rank_bounds_km3=np.sort(fine.ravel())[bins - 1].tolist(),
        max_draw_grid_relative=float(np.max(abs(coarse / fine - 1))),
    )


def predict(site, post, law):
    result = {}
    present = set(post.data.row_ids)
    for key in (*POINTS, *CAPS):
        if site.identifiers[key] in present:
            continue
        held = site.data.subset(site.mask([key]))
        y = held.log_value
        d = post.distribution(held.xy, noise=True, log_sd=held.log_sd)
        if key in CAPS:
            p = law.distribution(held.xy)

            def exceed(mix):
                z = (y - mix.means) / np.sqrt(mix.variances)
                return np.exp(log_tails(mix.weights, z)[1]).item()

            result[key] = dict(primary_exceed=exceed(p), bed_exceed=exceed(d))
        else:
            result[key] = dict(
                bed_cm=[np.exp(d.quantile(q)).item() for q in LEVELS],
                cdf=d.cdf(y).item(),
                log_density=d.score(held).item(),
            )
    return result


def refit(site, name):
    post = fit(site, name)
    law = field.RegionalField.from_fit(post)
    data = dict(
        rows=len(post.data.xy),
        checks=report.numerical_checks(post.detail),
        predictions=predict(site, post, law),
        joint=simulate(site, name, law),
    )
    cells = {}
    for j, r in enumerate(integrate.RULES):
        cells["q" + str(j)], cells["e" + str(j)] = maps(site, law, r)
    return data, cells


def software():
    return dict(
        engine=report.engine_sha256(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pyproj=pyproj.__version__,
        proj=pyproj.proj_version_str,
        backend=current_backend().name,
    )


def checkpoint(folder, site, name):
    """Write each finished fit once so an interrupted run is recoverable."""
    version = software()
    require(
        version["engine"] == ENGINE and version["backend"] == REFERENCE, "Use the recorded reference engine"
    )
    dest = folder / (name + ".npz")
    require(not dest.exists(), "Already exists: " + str(dest))
    values, arrays = refit(site, name)
    q = training(site, name)
    row = dict(name=name, software=version, training=survey_hash(q), seed=SEED, values=values)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / dest.name
        np.savez_compressed(path, receipt=np.frombuffer(encoded(row), dtype="u1"), **arrays)
        os.link(path, dest)


def load(folder, site, name):
    f = folder / (name + ".npz")
    with np.load(f, allow_pickle=False) as z:
        r = json.loads(z["receipt"].tobytes())
        q = training(site, name)
        require(r["name"] == name and r["training"] == survey_hash(q) and r["seed"] == SEED, "Wrong fit")
        require(r["software"] == software() and r["values"]["rows"] == len(q.xy), "Fit context changed")
        cells = []
        for j, (order, angles, _) in enumerate(integrate.RULES):
            mass, mean = z["q" + str(j)], z["e" + str(j)]
            require(mass.shape == (3, 5, order * angles) and mean.shape == (5,), "Quadrature size")
            require(
                np.all(mass >= 0) and np.isfinite(mass).all() and np.all(np.diff(mass, axis=0) >= 0),
                "Map order",
            )
            require(np.isfinite(mean).all() and mean.min() >= 0, "First moment")
            cells.append((mass, mean))
        return r["values"], cells


def positive_vector(x, size):
    v = np.asarray(x, float)
    require(v.shape == (size,) and (v > 0).all() and np.isfinite(v).all(), "Expected positive totals")
    return v


def contrast(a, b):
    """Changes, a minus b, from cell integrals of pointwise quantiles."""
    require(a.shape == b.shape and a.ndim == 3 and a.shape[:2] == (3, 5), "Expected both grids to match")
    require((a >= 0).all() and (b >= 0).all(), "Negative cell mass")
    x, y = (positive_vector(c.sum(axis=(1, 2)), 3) for c in (a, b))
    tv = 0.5 * np.abs(a / x[:, None, None] - b / y[:, None, None]).sum(axis=(1, 2))
    common = np.minimum(a, b).sum(axis=(1, 2)) / np.maximum(a, b).sum(axis=(1, 2))
    return dict(
        ratio=(x / y).tolist(),
        tv=tv.tolist(),
        overlap=common.tolist(),
        median_change_km3=(a[1] - b[1]).sum(axis=1).tolist(),
        median_absolute_km3=float(np.abs(a[1] - b[1]).sum()),
    )


def allocation(volumes):
    """Marginal contributions averaged over all 24 orders of the four reports."""
    v = positive_vector([volumes[k] for k in SETS], 16)
    result = {}
    for i, key in enumerate(POINTS):
        bit = 1 << i
        start = np.array([mask for mask in range(16) if not mask & bit])
        weight = [1 / (4 * math.comb(3, int(mask).bit_count())) for mask in start]
        low, high = v[start], v[start | bit]
        result[key] = dict(
            mean_km3=float(np.dot(weight, high - low)),
            mean_log_ratio=float(np.dot(weight, np.log(high / low))),
            positive=int((high > low).sum()),
        )
    require(
        math.isclose(sum(z["mean_km3"] for z in result.values()), v[-1] - v[0], abs_tol=1e-12), "Additivity"
    )
    return result


def comparison(row, baseline):
    """Conservative componentwise bounds for positive ratios of volume quantiles."""
    a, b = (np.asarray(r["joint"]["rank_bounds_km3"]) for r in (row, baseline))
    require(a.shape == b.shape == (3, 2) and (a > 0).all() and (b > 0).all(), "Expected bounded ranks")
    require((a[:, 0] <= a[:, 1]).all() and (b[:, 0] <= b[:, 1]).all(), "Reversed ranks")
    return (a / b[:, ::-1]).tolist()


def mask_digest(q):
    """Match masks across PROJ versions. Source CSV bytes and local fit receipts remain exact."""
    return survey_hash(
        replace(
            q,
            xy=q.xy.round(6),
            log_value=q.log_value.round(11),
            log_sd=q.log_sd.round(11),
            interval_log_upper=q.interval_log_upper.round(11),
        )
    )


def rank_table():
    return {str(n): ranks(n) for n in sorted({budget(k) for k in CASES})}


def summarize(folder, site):
    packets = {k: load(folder, site, k) for k in CASES}
    rows = {}
    for k, (values, cells) in packets.items():
        require(values["checks"]["passed"], "Failed refit")
        fine = cells[1]
        totals = [np.r_[q.sum(axis=(1, 2)), e.sum()] for q, e in cells]
        delta = np.max(np.abs(totals[0] / totals[1] - 1))
        rows[k] = dict(
            **values,
            mask_digest=mask_digest(training(site, k)),
            quartile_maps_km3=totals[1][:3].tolist(),
            median_bands_km3=fine[0][1].sum(axis=1).tolist(),
            mean_bands_km3=fine[1].tolist(),
            max_total_grid_relative=float(delta),
        )

    def pair(a, b):
        old, new = [contrast(x[0], y[0]) for x, y in zip(packets[a][1], packets[b][1], strict=True)]
        change = max(np.max(np.abs(np.subtract(old[k], new[k]))) for k in ("tv", "overlap"))
        return dict(**new, max_shape_grid_change=float(change))

    pairs = {k + "/F": pair(k, "F") for k in CASES if k != "F"}
    for k in ("P/N", "Z/P", "F/Z", "F/B"):
        pairs[k] = pair(*k.split("/"))
    return dict(
        software=software(),
        inputs=INPUTS,
        seed=SEED,
        targets=TARGETS,
        edges_km=site.edges.tolist(),
        rules=integrate.RULES,
        levels=LEVELS,
        ranks_by_population_size=rank_table(),
        cases=rows,
        comparisons=pairs,
    )


def union_bound(row, target):
    """Boole's inequality at the four withheld core sites under one fixed law."""
    require(target in ("bed", "primary"), "Unknown predictive target")
    tails = [row["predictions"][name][target + "_exceed"] for name in CAPS]
    require(all(0 <= t <= 1 for t in tails), "Not probabilities")
    return min(1.0, math.fsum(tails))


def evidence(summary):
    rows = summary["cases"]
    data = {k: rows[k]["quartile_maps_km3"][1] for k in CASES}
    return dict(
        increments=allocation(data),
        upper_bounds={k: {t: union_bound(rows[k], t) for t in ("bed", "primary")} for k in ("N", "P")},
        joint_ratio_to_F={k: comparison(rows[k], rows["F"]) for k in CASES if k != "F"},
    )


def validate(summary, site):
    """Cheap consistency checks. Recomputing predictions needs the refits."""
    rows = summary["cases"]
    require(set(rows) == set(CASES) and summary["targets"] == TARGETS, "Incomplete case list")
    require(summary["software"]["engine"] == ENGINE, "Engine changed")
    require(summary["software"]["backend"] == REFERENCE and summary["inputs"] == INPUTS, "Source changed")
    require(summary["seed"] == SEED and encoded(summary["rules"]) == encoded(integrate.RULES), "Protocol")
    require(
        tuple(summary["levels"]) == LEVELS
        and encoded(summary["ranks_by_population_size"]) == encoded(rank_table()),
        "Rank specification",
    )
    np.testing.assert_allclose(summary["edges_km"], site.edges, rtol=1e-10)
    for k in CASES:
        q, r = training(site, k), rows[k]
        require(r["rows"] == len(q.xy) and r["mask_digest"] == mask_digest(q), "Observation mask: " + k)
        held = {n for n in (*POINTS, *CAPS) if site.identifiers[n] not in q.row_ids}
        require(set(r["predictions"]) == held, "Target roster: " + k)
        require(r["checks"]["passed"] is True, "Fit: " + k)
        h = positive_vector(r["quartile_maps_km3"], 3)
        require((np.diff(h) > 0).all(), "Map order: " + k)
        bands = positive_vector(r["median_bands_km3"], 5)
        require(math.isclose(bands.sum(), h[1], rel_tol=1e-10), "Band mass: " + k)
        positive_vector(r["mean_bands_km3"], 5)
        j = r["joint"]
        require(j["draws_per_population"] == budget(k), "Draw budget: " + k)
        require(
            all(0 <= x < 0.01 for x in (j["max_draw_grid_relative"], r["max_total_grid_relative"])),
            "Grid: " + k,
        )
        quantiles = positive_vector(j["quantiles_km3"], 3)
        require((np.diff(quantiles) > 0).all(), "Quantile order")
        bounds = np.asarray(j["rank_bounds_km3"])
        require(
            bounds.shape == (3, 2)
            and (bounds[:, 0] <= quantiles).all()
            and (quantiles <= bounds[:, 1]).all(),
            "Rank envelope: " + k,
        )
    pairs = summary["comparisons"]
    require(
        set(pairs) == {k + "/F" for k in CASES if k != "F"} | {"P/N", "Z/P", "F/Z", "F/B"},
        "Missing comparisons",
    )
    for key, out in pairs.items():
        x, y = [rows[k] for k in key.split("/")]
        np.testing.assert_allclose(
            out["ratio"], np.divide(x["quartile_maps_km3"], y["quartile_maps_km3"]), rtol=1e-9
        )
        shifts = np.subtract(x["median_bands_km3"], y["median_bands_km3"])
        np.testing.assert_allclose(shifts, out["median_change_km3"], atol=1e-10)
        d = out["median_absolute_km3"]
        require(abs(shifts).sum() <= d + 1e-10, "Absolute mass: " + key)
        total = x["quartile_maps_km3"][1] + y["quartile_maps_km3"][1]
        require(math.isclose((total - d) / (total + d), out["overlap"][1], abs_tol=1e-10), "Overlap: " + key)
        require(all(0 <= v <= 1 for k in ("tv", "overlap") for v in out[k]), "Shape: " + key)
        require(0 <= out["max_shape_grid_change"] <= 0.01, "Shape resolution: " + key)
    encoded(summary)
    return evidence(summary)


def scramble(site, name, power, seeds):
    """Repeat regional.Posterior.fit with a specified pair of completion scrambles."""
    c = continuation(site, site.data)
    source = regional.SourceField(training(site, name), site.latitude, "wrapped", c)
    pops = [regional.correction(source, power, seed) for seed in seeds]
    receipts = [detail for _, _, detail in pops]
    scores = np.array([r["log_evidence_correction"] for r in receipts])
    pool = np.exp(scores - logsumexp(scores))
    post = regional.Posterior(
        source.axis,
        source.data,
        source.groups,
        [p for parts, _, _ in pops for p in parts],
        np.concatenate([mass * w for mass, (_, w, _) in zip(pool, pops, strict=True)]),
        dict(**source.detail, corrections=receipts),
        "wrapped",
        c,
    )
    post._prepare()
    require(report.numerical_checks(post.detail)["passed"], "Scramble diagnostics")
    law = field.RegionalField.from_fit(post)
    ids = np.asarray([item[:2] for item in post.parts])
    return maps(site, law, integrate.RULES[-1])[0], ids


TRIAL_PLAN = (((176989, 817849), 12), *((pair, 12) for pair in TRIALS), *((pair, 14) for pair in TRIALS[:2]))


def control(site, trial):
    """Is a tiny deletion effect stable under different randomized integration rules?"""
    seeds, power = TRIAL_PLAN[trial]
    fits = {k: scramble(site, k, power, seeds) for k in "FZP"}
    out = dict(seeds=seeds, power=power)
    for name in ("F/Z", "Z/P"):
        (a, i), (b, j) = [fits[k] for k in name.split("/")]
        row = contrast(a, b)
        out[name] = dict(row, switches=int((i != j).any(axis=1).sum()))
    return out


def primary_expectation(site, log_mean):
    """Integrate the arithmetic mean, including the variance term for each component."""
    return math.fsum(
        math.exp(logsumexp(np.log(area) + log_mean(xy)))
        for _, xy, area in batches(site, integrate.RULES[-1], size=256)
    )


def response(site, name, summary):
    """One path from omission to the full refit. Hold the continuation fixed until the last step."""
    require(name in RESPONSE, "Unknown single-report study")
    old = fit(site, "s11")
    q = training(site, name)
    point = site.mask([MEASURE])
    require(survey_hash(q.subset(~point)) == survey_hash(old.data), "Conditioning split")
    update = condition_on_bed(old, q.subset(point))
    weighted = field.RegionalField.from_fit(old)
    weighted.weights = update.weights
    match = regional.Posterior.fit(
        q, site.latitude, power=12, covariance="wrapped", continuation=old.continuation
    )
    require(
        report.numerical_checks(match.detail)["passed"] and survey_hash(match.data) == survey_hash(q),
        "Matched fit",
    )
    refit = field.RegionalField.from_fit(match)
    return dict(
        before_km3=math.fsum(summary["cases"]["s11"]["mean_bands_km3"]),
        reweighted_km3=primary_expectation(
            site, lambda xy: weighted.distribution(xy).log_expected_thickness()
        ),
        fixed_km3=primary_expectation(site, update.log_expected_cm),
        refit_with_old_continuation_km3=primary_expectation(
            site, lambda xy: refit.distribution(xy).log_expected_thickness()
        ),
        full_refit_km3=math.fsum(summary["cases"][name]["mean_bands_km3"]),
        log_score=update.log_score,
        weight_tv=float(0.5 * np.abs(old.weights - update.weights).sum()),
    )


def compare(summary, reference):
    """Compare independently generated summaries on two matched installations."""
    for k in CASES:
        a, b = [s["cases"][k] for s in (summary, reference)]
        for key in ("quartile_maps_km3", "median_bands_km3", "mean_bands_km3"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-6, atol=1e-10, err_msg=k + " " + key)
        for target in b["predictions"]:
            for key, expected in b["predictions"][target].items():
                np.testing.assert_allclose(
                    a["predictions"][target][key], expected, rtol=1e-6, atol=0, err_msg=k + " " + target
                )
        for key in ("quantiles_km3", "rank_bounds_km3", "means_km3", "by_population_km3"):
            np.testing.assert_allclose(a["joint"][key], b["joint"][key], rtol=1e-3, err_msg=k + " " + key)
    for tag, row in reference["comparisons"].items():
        for key in ("tv", "overlap", "median_change_km3", "median_absolute_km3"):
            np.testing.assert_allclose(
                summary["comparisons"][tag][key], row[key], atol=1e-6, rtol=0, err_msg=tag + " " + key
            )


def display(summary):
    print("case rows   integral of median    mean    joint volume percentiles (2.5, 50, 97.5) in km3")
    for k in CASES:
        row = summary["cases"][k]
        print(
            f"{k:>4} {row['rows']:>4} {row['quartile_maps_km3'][1]:20.6f} {sum(row['mean_bands_km3']):9.6f}",
            *(f"{x:10.6f}" for x in row["joint"]["quantiles_km3"]),
        )
    diagnostics = evidence(summary)
    print("\nMean change of the integrated median over 24 orders, km3")
    for key, row in diagnostics["increments"].items():
        print(f"{key:>10} {row['mean_km3']:+.6f}  increased in {row['positive']}/8 contexts")
    for key, row in diagnostics["upper_bounds"].items():
        print(
            f"{key} any capacity exceeded, union bounds: bed {row['bed']:.4g}, primary {row['primary']:.4g}"
        )
    print("\nSimultaneous rank bounds for ratios to F, by whole-volume percentile (2.5, 50, 97.5)")
    for key, bounds in diagnostics["joint_ratio_to_F"].items():
        print(f"{key:>4}", *(f"[{a:.6f}, {b:.6f}]" for a, b in bounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--fit", type=Path, help="Write missing fits into a local directory, verifying existing ones"
    )
    group.add_argument("--check", type=Path, help="Compare 29 completed fits against the published reference")
    group.add_argument(
        "--control", type=int, choices=range(len(TRIAL_PLAN)), help="Recompute one seed control"
    )
    group.add_argument("--response", choices=RESPONSE, help="Separate updating from refitting for one report")
    parser.add_argument("--cases", nargs="+", choices=CASES, help="Subset for --fit, one worker per case")
    args = parser.parse_args()
    if args.cases and not args.fit:
        parser.error("--cases requires --fit")
    site = survey()
    if args.fit:
        for k in args.cases or CASES:
            if not (args.fit / (k + ".npz")).exists():
                checkpoint(args.fit, site, k)
            record, _ = load(args.fit, site, k)
            print(k, record["joint"]["quantiles_km3"], flush=True)
        return

    reference = json.loads(REFERENCE_FILE.read_bytes())
    validate(reference, site)
    if args.control is not None or args.response:
        require(
            current_backend().name == REFERENCE and report.engine_sha256() == ENGINE,
            "Use the reference engine and numerical backend",
        )
        result = (
            control(site, args.control)
            if args.control is not None
            else response(site, args.response, reference)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.check:
        summary = summarize(args.check, site)
        validate(summary, site)
        compare(summary, reference)
        print("Matched all cases", software())
        display(summary)
    else:
        print("Checking archived summaries only", reference["software"])
        display(reference)


if __name__ == "__main__":
    main()
