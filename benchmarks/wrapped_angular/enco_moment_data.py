"""Verify the all-label moment, covariance and evidence inputs before transfer."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from . import enco_moment_transfer, enco_moment_checks, enco_residual_study as previous
from .enco_filters import STUDIES
from .enco_moment_transfer import tangency
from .enco_overlap import TOL, LOG_TOL
from .enco_overlap_data import (
    DISK, GROUPS, SHAPES, SLUG, POINT, discrepancy, geo, survey,
)
from .enco_overlap_study import LEVELS
from .enco_residual_study import digest, read_table
from .enco_tilt import grouped
from .partial_exposure import groups_for

DESIGN = "3ff6321016c9871f7e5106c422a2f0e03eb20d16095045b56242572448d59488"


def inventory(driver):
    """Require the immutable preceding worker, calendar-independent array receipts and inputs."""
    top = Path(__file__).resolve().parents[2]
    records, version, tables = previous.inventory()
    current = STUDIES/"enco-moment-transfer/design.md"
    if sha256(current.read_bytes()).hexdigest() != DESIGN:
        raise ValueError("Different moment transfer registration")
    folders = (STUDIES/"enco-overlap", STUDIES/"enco-residual")
    sources = folders[1]/"sources.csv"
    if records != read_table(sources).to_dict("records"):
        raise ValueError("Previous source inventory differs from the imported implementation")
    paths = [current, sources, *(Path(module.__file__) for module in
                               (enco_moment_transfer, enco_moment_checks)), Path(__file__), Path(driver)]
    for key, root, name in (("means", 0, "means"), ("residuals", 1, "surveys"), ("checks", 1, "groups")):
        path = folders[root]/(name+".csv")
        tables[key] = read_table(path)
        paths.append(path)
    for path in paths:
        records.append(dict(path=path.resolve().relative_to(top).as_posix(),
                            sha256=sha256(path.read_bytes()).hexdigest()))
    if len({row["path"] for row in records}) != len(records):
        raise ValueError("Repeated inventory item")
    return records, version, tables


def load(directory, record, version, tables):
    slug = record["slug"]
    groups = tables["groups"].set_index("group")
    saved = groups.loc[groups.slug == slug]
    header = tables["surveys"].set_index("slug").loc[slug]
    logs, shifts, audit = previous.read_block(directory, record, version, header, saved)
    receipt = tables["residuals"].set_index("slug").loc[slug]
    for key in ("checkpoint", "log_mass_sha256", "upper_shift_sha256"):
        if receipt[key] != audit[key]:
            raise ValueError("Different likelihood or displacement arrays")
    if slug not in DISK:
        raise ValueError("No verified disk numerator")
    file = directory/"blocks"/(slug+".npz")
    payload = file.read_bytes()
    if sha256(payload).hexdigest() != audit["block_sha256"]:
        raise ValueError("Previous block changed")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        top = archive["top"]
    if (top.shape != shifts.shape or not np.isfinite(top).all()
            or not np.isfinite(logs).all() or (slug == SLUG and not np.all(logs == logs[..., :1]))):
        raise ValueError("Inconsistent moment or likelihood arrays")
    error = discrepancy(logsumexp(top, axis=1), saved.q_log_mean_numerator_upper.to_numpy(), LOG_TOL)
    audit.update(log_moment_sha256=digest(top), group_moment_error=error,
                 same_block=bool(receipt.block_sha256 == audit["block_sha256"]))
    return logs, shifts, top, saved, audit


def intercept(coefficient, noise):
    """The log-volume variance after completing the reports and fixing nonintercepts."""
    c = np.asarray(coefficient, dtype=float)
    n = np.asarray(noise, dtype=float)
    for a in (c, n):
        if (a.ndim != 2 or not len(a) or len(a) != a.shape[1] or not np.isfinite(a).all()
                or not np.allclose(a, a.T, rtol=0., atol=1.e-12)):
            raise ValueError("Expected a symmetric covariance")
    # The (0,0) precision is ||L^-1 e_0||² for C = LLᵀ.
    unit = np.zeros(len(c))
    unit[0] = 1.
    v = np.linalg.solve(np.linalg.cholesky(c), unit)
    on_coef = 16./(v@v)
    # Solve using the full correlated noise in observation coordinates.
    np.linalg.cholesky(n)
    one = np.ones(len(n))
    on_error = 1./(1./16.+one@np.linalg.solve(n, one))
    error = discrepancy(on_coef, on_error)
    if (not 0. < min(on_coef, on_error) or max(on_coef, on_error) > 16.+TOL
            or on_coef > 16.*c[0, 0]+TOL):
        raise ArithmeticError("Invalid conditional amplitude variance")
    return dict(coefficient=on_coef, observation=on_error, variance_error=error,
                sigma=np.sqrt(min(on_coef, on_error)))


def scales(record, logs, shifts, saved, tables):
    """Visit the original label order under planar normalization."""
    slug = record["slug"]
    data, domain, _, normalized, head = survey(record)
    d = data.canonical()
    xy = d.xy*[1./domain.axis_scale, domain.axis_scale]
    groups = grouped(data, domain, normalized)
    other = groups_for(d, domain.axis_scale, normalized)
    checks = tables["checks"]
    old = checks.loc[checks.slug == slug]
    if old.group.tolist() != list(range(GROUPS)):
        raise ValueError("Missing previous covariance controls")
    reach, e, _ = np.asarray(geo.SHAPES).T
    factor = np.tile(e**2/((1.+np.sqrt(1.-e**2))*4.*reach*(1.-e)), 3)
    rows = []
    for j, (g, h, a, b) in enumerate(zip(groups, other, saved.itertuples(), old.itertuples(), strict=True)):
        if ((a.scale_km, a.amplitude, a.power, a.noise, a.fraction, a.length, a.prior)
                != (h.scale, h.amplitude, h.power, h.noise, h.fraction, h.length, h.prior)
                or g.design != (h.scale, h.amplitude, h.power) or not np.all(h.basis[:, 0] == 4.)
                or len(g.T) != d.censored.sum() or g.C.shape != (h.basis.shape[1],)*2):
            raise ValueError("Unexpected historical covariance")
        # Build the viewing noise without subtracting cancellation-prone
        # regional cross products. This order is independent of the factor
        # used above for point and event conditioning.
        errors = d.log_sd**2+(1.-h.fraction)*h.noise**2+1.e-9
        noise = np.diag(errors)+h.fraction*h.noise**2*geo.local_kernel(xy, xy, h.length)
        c = g.C-g.T.T@g.T
        verification = intercept(c, noise)
        lower = 1./(1./16.+np.sum(1./errors))
        if not lower-TOL <= verification["sigma"]**2 <= 16.*b.remaining+TOL:
            raise ArithmeticError("Variance outside its conditional envelope")
        rows.append(dict(slug=slug, group=j, labels=SHAPES, columns=len(c), **verification,
                         log_variance_lower=lower, log_variance_upper=16.*b.remaining,
                         remaining_error=discrepancy(c[0, 0], b.remaining),
                         point_error=discrepancy(g.loga, logs[1, j, :, POINT], LOG_TOL),
                         shift_error=discrepancy(shifts[j], h.scale*factor*np.sqrt(g.C[0, 0]))))
    sigmas = np.array([r["sigma"] for r in rows])[:, None]
    join = tangency(sigmas)
    if (len(rows) != GROUPS or not np.isfinite(join.left).all() or not np.isfinite(join.right).all()
            or not np.isfinite(join.log_slope_upper).all() or not np.isfinite(join.log_x_upper).all()):
        raise ArithmeticError("Expected all positive standard deviations and finite joins")
    for j, row in enumerate(rows):
        row.update(y_left=join.left[j, 0], y_right=join.right[j, 0],
                   log_slope_upper=join.log_slope_upper[j, 0], log_join_upper=join.log_x_upper[j, 0])
    head.update(groups=GROUPS, labels=shifts.size, sigma_sha256=digest(sigmas))
    return rows, sigmas, head


def original_levels(slug, step, tables):
    """Earlier numbers with P and Q consistently referring to the two transports."""
    table = tables["transfers"]
    events = table.loc[(table.slug == slug) & (table.subdivisions == step)]
    np.testing.assert_array_equal(events.threshold_km3, LEVELS)
    enco = slug == SLUG
    if {x for x in events.direction} != {"q_to_p" if enco else "p_to_q"}:
        raise ValueError("Unexpected direction of the earlier transfer")
    if enco:
        levels = read_table(STUDIES/"enco-interpolation/decisions.csv")
        sectors = read_table(STUDIES/"enco-sector-sums/probabilities.csv")
        use = geo.NORMALIZED_TRANSPORT
        levels = levels.loc[(levels.slug == slug) & (levels["mode"] == use)]
        sectors = sectors.loc[(sectors.slug == slug) & (sectors["mode"] == use)]
        np.testing.assert_array_equal(levels.threshold_km3, LEVELS)
        np.testing.assert_array_equal(sectors.threshold_km3, LEVELS[:2])
        discrepancy(levels.upper.to_numpy(), events.limit.to_numpy())
        q_floor = np.r_[sectors.updated, levels.lower.iloc[2:]]
    else:
        q_floor = events.old_target_lower.to_numpy()
    rows = []
    for event, low in zip(events.itertuples(), q_floor, strict=True):
        rows.append(dict(threshold_km3=event.threshold_km3,
                         p_floor=event.old_target_lower if enco else 0.,
                         q_floor=low,
                         p_previous=event.best if enco else event.limit,
                         q_previous=event.limit if enco else event.best))
    return rows
