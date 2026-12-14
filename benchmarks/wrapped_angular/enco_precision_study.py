"""Model-imposed limits on reported precision across 29 historical survey layouts."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
import pyproj
import scipy

from src.empirical_isopach.core import audit, distributions, earth, mixture_quantiles, observations
from src.empirical_isopach.models.wrapped_angular import geometry as geo, packet, regional
from . import enco_precision, enco_tail, enco_vent_study
from .enco_filters import STUDIES
from .enco_precision import NORMAL_WIDTH, TOL, Noise, central, condition, direct, floor, stored, validate
from .enco_tail import archived, cases
from .enco_vent_study import check_archive


PREVIOUS = STUDIES/"enco-vent"/"context.csv"
RADII = np.array([.1, 1., 3., 10., 30., 100., 300., 1000.])
BEARINGS = 22.5*np.arange(16)
RATIOS = (*zip(np.r_[0., RADII[:-1]], RADII, strict=True), (0., 1.))
DESIGNS = [(s, a, p) for s in geo.SCALES for a, p in regional.GEOMETRIES]
NOISES = [(n, f, length) for n in geo.NOISES for f, length, _ in regional.ARCHIVES]
LABELS = [(*design, *noise) for design, noise in product(DESIGNS, NOISES)]
FIELDS = ("scale_km", "amplitude", "power", "bed_sd", "fraction", "length_km")
PROBES = ("vent", "nearest", "lower-median", "farthest", "north-100", "north-1000",
          "north-1-3", "north-100-300")


@dataclass
class Layout:
    xy: np.ndarray
    rows: list
    inner: np.ndarray
    outer: np.ndarray
    probes: np.ndarray

    def values(self, features):
        """Log levels and same-bearing differences at the registered distances."""
        if features.ndim != 2 or len(features) != len(self.xy):
            raise ValueError("Missing site or ring features")
        result = features[self.outer]
        use = self.inner >= 0
        result[use] -= features[self.inner[use]]
        return result


def layout(data, domain):
    """Use only the recorded locations and their fitting row identities."""
    n = len(data.xy)
    axis = domain.axis_scale
    points = data.xy*np.array([1./axis, axis])
    arcs = domain.arc_km(np.linalg.norm(points, axis=1))
    if not n or not np.isfinite(arcs).all() or len(np.unique(data.row_ids)) != n:
        raise ValueError("Need a finite design with unique fitting rows")
    order = np.lexsort((data.row_ids, arcs))
    angle = np.radians(BEARINGS)
    rays = np.column_stack((axis*np.sin(angle), np.cos(angle)/axis))
    radii = domain.rho_max*np.sin(RADII/domain.rho_max)
    circles = (radii[:, None, None]*rays[None, :, :]).reshape(-1, 2)
    xy = np.vstack((data.xy, [0., 0.], circles))
    validate(domain.arc_km(domain.rho(circles)), np.repeat(RADII, len(BEARINGS)))
    rows, start, end = [], [], []
    indices = {0.: np.full(len(BEARINGS), n, dtype=int)}
    ratios = {}

    def append(kind, i, level, bearing, *, j=-1, inner=None, row=None):
        span = "inside" if arcs.min() <= level <= arcs.max() else "nearer" if level < arcs.min() else "farther"
        rows.append(dict(kind=kind, fitting_row=row, inner_km=inner, outer_km=level,
                         bearing_deg=bearing, outer_span=span))
        start.append(j)
        end.append(i)

    for k, (arc, point) in enumerate(zip(arcs, points, strict=True)):
        degrees = np.degrees(np.arctan2(*point)) % 360. if arc else None
        append("site", k, arc, degrees, row=int(data.row_ids[k]))
    append("vent", n, 0., None)
    for j, level in enumerate(RADII):
        indices[level] = n+1+j*len(BEARINGS)+np.arange(len(BEARINGS))
        for i, bearing in enumerate(BEARINGS):
            append("ring", indices[level][i], level, bearing)
    for a, b in RATIOS:
        ratios[a, b] = len(rows)
        for i, bearing in enumerate(BEARINGS):
            append("ratio", indices[b][i], b, bearing, j=indices[a][i], inner=a)
    probes = np.array([n, order[0], order[(n-1)//2], order[-1], indices[100.][0],
                       indices[1000.][0], ratios[1., 3.], ratios[100., 300.]])
    return Layout(xy, rows, np.asarray(start), np.asarray(end), probes)


def observation_noise(data, axis):
    coords = data.xy*np.array([1./axis, axis])
    kernels = {length: geo.local_kernel(coords, coords, length)
               for f, length, _ in regional.ARCHIVES if f}
    blocks = []
    for sd, fraction, length in NOISES:
        matrix = np.diag(data.log_sd**2+sd**2*(1.-fraction)+1.e-9)
        if fraction:
            matrix += sd**2*fraction*kernels[length]
        blocks.append(Noise.from_covariance(matrix))
    return blocks


def check_order(all_variances):
    """Checks use the complete setting table, including the two amplitudes."""
    if (len(all_variances) != 256 or not np.isfinite(all_variances).all()
            or np.any(all_variances < 0.) or len(LABELS) != 256):
        raise ValueError("Require all 256 covariance settings")
    if (tuple(regional.GEOMETRIES) != ((1., 1.), (1., 2.), (2., 1.), (2., 2.))
            or tuple(geo.NOISES) != (.3, .55, .9, 1.4)):
        raise ValueError("Changed amplitude, noise or power grid")
    table = all_variances.reshape(4, 2, 2, 4, 4, -1)
    error_amplitude = max(0., -np.diff(table, axis=1).min())
    error_noise = max(0., -np.diff(table, axis=3).min())
    if max(error_amplitude, error_noise) > TOL:
        raise ArithmeticError("Within-label variance monotonicity failed")
    minimum = all_variances.min(axis=0)
    gap = validate(table[:, 0, :, 0].min(axis=(0, 1, 2)), minimum)
    return dict(amplitude_error=error_amplitude, noise_error=error_noise, reduction_error=gap)


def all_labels(data, field, plan):
    """Survey geometry, known noise and stored covariances, with no reading values."""
    n = len(data.xy)
    noise = observation_noise(data, field.axis)
    covariance = np.empty((len(LABELS), len(plan.rows)+1))
    matches = [[] for _ in field.groups]
    features = {}
    direct_error, volume_error, intercept_error = 0., 0., 0.
    basic = 1./(1./16.+n/(.3**2/2.))
    locations = plan.inner < 0
    for k, design in enumerate(DESIGNS):
        matrix = geo.basis(plan.xy, field.axis, *design, "wrapped", field.continuation)
        for mode in (geo.NORMALIZED_TRANSPORT, geo.TAPERED_ADVECTION):
            alternate = replace(field.continuation, mode=mode)
            moved = geo.basis(plan.xy, field.axis, *design, "wrapped", alternate)
            np.testing.assert_array_equal(matrix, moved)
        features[design] = v = plan.values(matrix)
        B = matrix[:n]
        groups = [i for i, g in enumerate(field.groups) if g.design == design]
        for j, noise_model in enumerate(noise):
            gid = len(noise)*k+j
            result = condition(B, noise_model, v)
            covariance[gid] = np.r_[result.variance, result.volume_variance]
            independent = direct(B, noise_model, v[plan.probes])
            direct_error = max(direct_error, validate(result.variance[plan.probes], independent))
            conditional = stored(result.covariance, v[:1])
            volume_error = max(volume_error, validate(conditional.volume_variance, result.volume_variance))
            intercept_error = max(intercept_error, result.volume_variance-result.variance[locations].min(),
                                  basic-result.volume_variance)
            for index in groups:
                difference = np.max(np.abs(field.groups[index].covariance-result.covariance))
                matches[index].append((difference, gid))
    if intercept_error > TOL:
        raise ArithmeticError("Unexpectedly small intercept or location variance")
    best = np.array([min(entries)[0] for entries in matches])
    ties = np.array([sum(e <= TOL for e, _ in entries) for entries in matches])
    if np.any(ties == 0) or best.max() > TOL or not np.isfinite(best).all():
        raise ArithmeticError("Stored coefficient covariance failed to match")
    checks = dict(direct_error=direct_error, volume_error=volume_error, intercept_error=intercept_error,
                  covariance_error=best.max(), ambiguous_groups=np.sum(ties > 1),
                  basic_volume_sd=np.sqrt(basic), **check_order(covariance))
    return covariance, features, checks


def archived_intervals(field, plan, features):
    """Bound the stored mixture separately and directly evaluate eight probes."""
    n = len(field.groups)
    deviations = np.empty((n, len(plan.rows)+1))
    weight = np.empty(n)
    means = np.full((len(field.weights), len(plan.probes)), np.nan)
    variance = np.full_like(means, np.nan)
    trend = {}
    for i, g in enumerate(field.groups):
        rows = features[g.design]
        result = stored(g.covariance, rows)
        deviations[i] = np.sqrt(np.r_[result.variance, result.volume_variance])
        weight[i] = field.weights[g.index].sum()
        scale = g.design[0]
        if scale not in trend:
            column = geo.transported_mean(plan.xy, field.axis, scale, field.continuation)
            trend[scale] = plan.values(column.T)[plan.probes].T
        means[g.index] = trend[scale][g.shape]+g.beta@rows[plan.probes].T
        variance[g.index] = result.variance[plan.probes]
    actual = central(field.weights, means, variance)
    limits = floor(weight, deviations)
    if np.any(actual.high-actual.low+TOL < limits.lower[plan.probes]):
        raise ArithmeticError("Stored central interval is narrower than its own concentration floor")
    return limits, actual


def prepare(slug, record, expected):
    """Verify the complete archived regional field and the geometry-only inputs."""
    data, metadata = audit.audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    if (expected.input_sha256 != metadata["input_sha256"] or expected.input_sha256 != report["input_sha256"]
            or expected.posterior_sha256 != report["artifacts_sha256"]["posterior.npz"]
            or metadata["vent_lonlat"] != report["vent_lonlat"] or report["observation_model"] != "all-site"
            or expected.rows != len(data.xy) or slug != record["slug"]):
        raise ValueError("Historical observations or posterior do not match")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    original = geo.Continuation.from_training(geo.LOCAL_DIRECTION, data.xy, domain.axis_scale)
    details = check_archive(field, original, domain, expected.components)
    if details["groups"] != expected.groups or details["zero_weight_components"] != expected.zero_weight_components:
        raise ValueError("Historical covariance groups or positive support changed")
    validate([field.continuation.inner_radius_km, field.continuation.support],
             [expected.inner_disk_km, expected.support], tol=1.e-10)
    return data, field, domain, report, details


def study(slug, record, expected):
    data, field, domain, report, details = prepare(slug, record, expected)
    plan = layout(data, domain)
    table, features, checks = all_labels(data, field, plan)
    limits, actual = archived_intervals(field, plan, features)
    key = dict(slug=slug, input_sha256=expected.input_sha256, posterior_sha256=expected.posterior_sha256)
    rows = []
    description = [*plan.rows, dict(kind="volume")]
    choices = np.argmin(table, axis=0)
    minima = table[choices, np.arange(len(choices))]
    ties = (table == minima).sum(axis=0)
    minimum = np.sqrt(minima)
    widths = NORMAL_WIDTH*minimum
    if np.any(widths > limits.lower+TOL):
        raise ArithmeticError("Stored conditional covariance appears too small")
    for j, (item, index) in enumerate(zip(description, choices, strict=True)):
        rows.append(dict(slug=slug, target=j, **item, group=index, min_ties=ties[j],
                         **dict(zip(FIELDS, LABELS[index], strict=True)),
                         min_sd=minimum[j], min_log_width=widths[j], min_factor=np.exp(widths[j]),
                         stored_log_width=limits.lower[j], stored_factor=np.exp(limits.lower[j]),
                         root_probability=limits.mass[j], root_gap=limits.upper[j]-limits.lower[j],
                         largest_stored_sd=limits.largest_sd[j], root_radius=limits.radius[j]))
    observations = []
    for j, (label, index) in enumerate(zip(PROBES, plan.probes, strict=True)):
        low, high = actual.low[j], actual.high[j]
        observations.append(dict(slug=slug, probe=label, target=index, min_log_width=widths[index],
                                 stored_log_width=limits.lower[index], low=low, high=high,
                                 actual_log_width=high-low,
                                 cdf_low=actual.cdf_low[j], cdf_high=actual.cdf_high[j],
                                 low_sign_clearance=actual.low_clearance[j],
                                 high_sign_clearance=actual.high_clearance[j],
                                 width_radius=actual.width_radius[j]))
    sampled = report["conditional_interval95_km3"]
    if not 0. < sampled[0] < sampled[1] or not np.isfinite(sampled).all():
        raise ValueError("Expected a finite central-draw summary")
    sampled_width = np.log(sampled[1])-np.log(sampled[0])
    check = dict(**key, rows=len(data.xy), distinct=len(np.unique(data.xy, axis=0)),
                 mode=field.continuation.mode, **details, **checks,
                 min_volume_log_width=widths[-1], stored_volume_log_width=limits.lower[-1],
                 sampled_volume_log_width=sampled_width, sample_crossing=max(0., limits.lower[-1]-sampled_width))
    return dict(checks=pd.DataFrame([check]), variables=pd.DataFrame(rows), intervals=pd.DataFrame(observations))


def summarize(rows):
    radial = rows[rows.kind.isin(["ring", "ratio"])].copy()
    radial["inner_km"] = radial.inner_km.fillna(0.)
    identity = ["kind", "inner_km", "outer_km"]
    columns = ["min_factor", "stored_factor", "min_log_width", "stored_log_width"]
    bearings, surveys = [], []
    for key, part in radial.groupby(identity):
        station = dict(zip(identity, key, strict=True))
        if part.slug.nunique() != 29 or not (part.groupby("slug").size() == len(BEARINGS)).all():
            raise ValueError("The angular summary needs 16 bearings in each of 29 surveys")
        for slug, group in part.groupby("slug"):
            if group.outer_span.nunique() != 1:
                raise ValueError("The radial span must be independent of bearing")
            np.testing.assert_array_equal(np.sort(group.bearing_deg), BEARINGS)
            line = dict(slug=slug, **station, outer_span=group.outer_span.iloc[0])
            for c in columns:
                line[c+"_min"] = group[c].min()
                line[c+"_median"] = group[c].median()
                line[c+"_max"] = group[c].max()
            bearings.append(line)
        mids = part.groupby("slug")[columns].median()
        count = part.loc[part.outer_span == "inside", "slug"].nunique()
        summary = dict(**station, within_span=count)
        for c in columns:
            values = mids[c]
            summary[c+"_min"] = values.min()
            summary[c+"_median"] = values.median()
            summary[c+"_max"] = values.max()
            for where, value in (("min", values.min()), ("max", values.max())):
                names = values.index[values == value].tolist()
                summary[c+"_"+where+"_surveys"] = " ".join(names)
        surveys.append(summary)
    if len(surveys) != len(RADII)+len(RATIOS):
        raise ValueError("Missing ring or contrast")
    return dict(bearings=pd.DataFrame(bearings), summary=pd.DataFrame(surveys))


def digest():
    sources = (geo, regional, packet, audit, distributions, earth, observations, mixture_quantiles,
               enco_precision, enco_tail, enco_vent_study)
    files = [PREVIOUS, STUDIES/"enco-precision/design.md", Path(__file__), *(Path(x.__file__) for x in sources)]
    versions = np.__version__, scipy.__version__, pd.__version__, pyproj.__version__, pyproj.proj_version_str
    return sha256(repr(versions).encode()+b"".join(sha256(x.read_bytes()).digest() for x in files)).hexdigest()


def fingerprint(code, record, paths):
    """Bind a local checkpoint to the original observations, packet and three survey tables."""
    inputs = [record["path"], *(record["folder"]/name
              for name in ("report.json", "posterior.npz", "earth-integrals.json"))]
    key = sha256(repr((code, record["slug"])).encode())
    for path in (*inputs, *(paths[k] for k in sorted(paths))):
        key.update(sha256(path.read_bytes()).digest())
    return key.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    code = digest()
    base = args.output/"parts"/code
    base.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(PREVIOUS).set_index("slug")
    records = cases(args.root)
    if set(records) != set(index.index) or len(index) != 29 or not index.index.is_unique:
        raise ValueError("Use the historical 29-case survey")
    pieces = {key: [] for key in ("checks", "variables", "intervals")}
    for slug, expected in index.iterrows():
        paths = {k: base/f"{slug}-{k}.csv" for k in pieces}
        receipt = base/f"{slug}.sha256"
        if args.resume and receipt.is_file() and all(x.is_file() for x in paths.values()):
            if fingerprint(code, records[slug], paths) != receipt.read_text(encoding="ascii").strip():
                raise ValueError(f"Altered survey input or precision tables for {slug}")
        else:
            start = process_time()
            before = fingerprint(code, records[slug], {})
            output = study(slug, records[slug], expected)
            if fingerprint(code, records[slug], {}) != before or digest() != code:
                raise ValueError(f"Numerical sources or survey inputs changed during {slug}")
            for key, frame in output.items():
                temporary = paths[key].with_suffix(".partial")
                frame.to_csv(temporary, index=False, float_format="%.16g")
                temporary.replace(paths[key])
            temporary = receipt.with_suffix(".partial")
            temporary.write_text(fingerprint(code, records[slug], paths)+"\n", encoding="ascii")
            temporary.replace(receipt)
            print(slug, "CPU s", process_time()-start, flush=True)
        frames = {k: pd.read_csv(x, dtype=str, keep_default_na=False) for k, x in paths.items()}
        item = frames["checks"]
        if (any(set(t.slug) != {slug} for t in frames.values()) or len(item) != 1
                or item.input_sha256.item() != expected.input_sha256
                or item.posterior_sha256.item() != expected.posterior_sha256
                or len(frames["variables"]) != expected.rows+2+len(BEARINGS)*(len(RADII)+len(RATIOS))
                or tuple(frames["intervals"].probe) != PROBES):
            raise ValueError("Corrupt precision checkpoint")
        for key, frame in frames.items():
            pieces[key].append(frame)
    if digest() != code:
        raise ValueError("Numerical sources changed during the survey study")
    for key, blocks in pieces.items():
        ext = ".csv.gz" if key == "variables" else ".csv"
        compression = {"method": "gzip", "mtime": 0} if key == "variables" else None
        pd.concat(blocks, ignore_index=True).to_csv(args.output/(key+ext), index=False, compression=compression)
    for key, result in summarize(pd.read_csv(args.output/"variables.csv.gz")).items():
        result.to_csv(args.output/(key+".csv"), index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
