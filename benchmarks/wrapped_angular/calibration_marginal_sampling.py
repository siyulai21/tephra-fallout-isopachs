"""Direct Gaussian sums, paired marginal samples and one-event quadrature controls."""

from hashlib import sha256

import numpy as np

from .calibration_marginal_gaussian import completion, groups, single_control
from .calibration_marginal_ratio import PAIRS, SEED, summarize
from .calibration_marginal_sites import SHAPE, probability
from .calibration_occupancy_match import GROUPS, SHAPE_COUNT
from .calibration_receipts import require
from .calibration_selection import posterior, rank
from .calibration_tilt import log_mass

SINGLES = ("askja-1875", "hudson-1991")


def point(data, latitude, field, xy, log_mass, cuts, header):
    """Complete mixture sum and a restriction retaining the original two strict point selections."""
    w, _ = posterior(log_mass)
    selected = rank(w)
    keep = selected & (w/w[selected].sum() > 1.e-8)
    require(selected.sum() == header["fit"]["refined"] and keep.sum() == header["fit"]["retained"],
            "Changed point support")
    weights = np.stack([w, keep*w/w[keep].sum()]).reshape(2, GROUPS, SHAPE_COUNT)
    cdf = np.zeros((2, *SHAPE))
    smallest = np.inf
    use = np.ones(GROUPS, dtype=bool)
    for i, law in groups(data, latitude, field, xy, use, log_mass.reshape(GROUPS, -1), None):
        values = probability(law.mean, law.variance, cuts)
        cdf += np.einsum("ki,iab->kab", weights[:, i], values)
        smallest = min(smallest, float(law.variance.min()))
    return (
        dict(point_cdf=cdf),
        dict(omitted=float(w[~keep].sum()), retained=int(keep.sum()), smallest_variance=smallest,
             weight_zeros=int((w == 0.).sum())),
    )


def components(log_mass, case):
    """Generate two independent component uniforms per equal-envelope bin."""
    w, _ = posterior(log_mass)
    cdf = np.cumsum(w)
    require(abs(cdf[-1]-1.) <= 1.e-10, "Unnormalized global proposal")
    cdf /= cdf[-1]
    generators, indices = [], []
    for replicate in range(2):
        stream = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, case, replicate])))
        u = (np.arange(PAIRS)+stream.random(PAIRS))/PAIRS
        require((u > 0.).all() and (u < 1.).all(), "Component uniform at an endpoint")
        selected = np.searchsorted(cdf, u)
        require((w[selected] > 0.).all(), "Sampled a zero weight")
        generators.append(stream)
        indices.append(selected)
    return generators, np.stack(indices)


def single_weights(log_mass, panels):
    """An absolute probability budget on components left out of deterministic quadrature."""
    evidence = np.concatenate([mass-p.log_upper+log_mass_one(p)
                               for mass, p in zip(log_mass.reshape(GROUPS, SHAPE_COUNT), panels, strict=True)])
    probability_mass, _ = posterior(evidence)
    order = np.argsort(-probability_mass, kind="stable")
    n = 1+np.searchsorted(probability_mass[order].cumsum(), 1.-5.e-11)
    omitted = float(probability_mass[order[n:]].sum())
    require(omitted <= 1.e-10, "One-event quadrature omission")
    probability_mass[order[n:]] = 0.
    return probability_mass.reshape(GROUPS, SHAPE_COUNT), omitted


def log_mass_one(p):
    require(len(p.r) == 1, "Unexpected single-event dimension")
    return log_mass(p.a[:, 0], p.b[:, 0])


def digest_array(data, dtype):
    return sha256(np.asarray(data, dtype=dtype).tobytes()).hexdigest()


def bounded(case, name, data, latitude, field, xy, log_mass, panels, cuts):
    streams, indices = components(log_mass, case)
    logs = np.full_like(indices, np.nan, dtype=float)
    values = np.full((*indices.shape, *SHAPE), np.nan)
    assigned, shape = divmod(indices, SHAPE_COUNT)
    use = np.bincount(assigned.ravel(), minlength=GROUPS) > 0
    event_count = int(data.censored.sum())
    single = event_count == 1
    require(single == (name in SINGLES), "Different set of one-event controls")
    additions, details, controls = {}, {}, []
    if single:
        weights, details["quadrature_omitted"] = single_weights(log_mass, panels)
        use |= np.any(weights > 0., axis=1)

    error = violation = 0.
    smallest = np.inf
    # The original joint proposals are ordered on canonical observations.
    iterator = groups(data.canonical(), latitude, field, xy, use, log_mass.reshape(GROUPS, -1), panels)
    for i, law in iterator:
        panel = panels[i]
        smallest = min(smallest, float(law.variance.min()))
        for k in range(2):
            bins = np.flatnonzero(assigned[k] == i)
            if not len(bins):
                continue
            rows = shape[k, bins]
            uniforms = streams[k].random((len(bins), event_count))
            mean, ratio, check, outside = completion(law, panel, rows, uniforms)
            error, violation = max(error, check), max(violation, outside)
            logs[k, bins] = ratio
            values[k, bins] = probability(mean, law.variance, cuts)
        if single:
            active = weights[i] > 0.
            if active.any():
                controls.append((weights[i, active], panel.a[active, 0], panel.b[active, 0],
                                 law.mean[active], law.innovation[0], law.variance))

    require(np.isfinite(logs).all() and np.isfinite(values).all(), "Unassigned paired sample")
    ratio = np.exp(logs)
    details.update(components_sha256=digest_array(indices, "<i4"), ratio_sha256=digest_array(logs, "<f8"),
                   conditional_sha256=digest_array(values, "<f8"), underflows=int((ratio == 0.).sum()),
                   max_log_ratio=float(logs.max()), ratio_error=error, event_error=violation,
                   sampled_components=int(np.unique(indices).size), groups=int(use.sum()),
                   smallest_variance=smallest)
    if single:
        q = [single_control(controls, cuts, n) for n in (24, 48)]
        if np.abs(q[-1]-q[-2]).max() > 1.e-7:
            q.extend(single_control(controls, cuts, n) for n in (96, 192))
        additions["quadrature"] = np.stack(q)
    return dict(**summarize(ratio, values), **additions), details
