"""All-label attainable probability bounds from completed normalization comparisons."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import enco_overlap_study as prior
from . import enco_residual, enco_residual_checks
from .enco_filters import STUDIES
from .enco_overlap import LOG_TOL, TOL, Weights
from .enco_overlap_data import (
    GROUPS, SHAPES, SLUG, SURVEYS, NAMES, POINT, LOW64, HIGH64, LOW256, HIGH256,
    discrepancy, geo, survey,
)
from .enco_tail import cases
from .enco_tilt import grouped
from .partial_exposure import groups_for


BASE = STUDIES/"enco-overlap"
DESIGN = "9b59d202d5125242ec42ae7a9dea8e0d916498f45113448dba80786845f43174"
TABLES = ("sources", "surveys", "groups", "variation", "transfers", "arithmetic")


def digest(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def read_table(path):
    """Recover the recorded binary64 values, including exact source budgets."""
    # Pandas 3.1 unified its float converters and deprecated the option.
    major, minor = map(int, pd.__version__.split(".")[:2])
    if (major, minor) >= (3, 1):
        return pd.read_csv(path)
    return pd.read_csv(path, float_precision="round_trip")


def inventory():
    """Check registered inputs and numerical sources, including the prior worker."""
    top = Path(__file__).resolve().parents[2]
    design = STUDIES/"enco-residual/design.md"
    if sha256(design.read_bytes()).hexdigest() != DESIGN:
        raise ValueError("Changed registration")
    original, version = prior.signature()
    tables = {name: read_table(BASE/(name+".csv")) for name in TABLES}
    if (original != tables["sources"].to_dict("records")
            or len(tables["surveys"]) != len(SURVEYS) or len(tables["groups"]) != GROUPS*len(SURVEYS)
            or len(tables["variation"]) != 5 or len(tables["transfers"]) != 20):
        raise ValueError("Unexpected source, survey or comparison table")
    sources = [*original]
    for path in [design, *[BASE/(name+".csv") for name in TABLES],
                 Path(enco_residual.__file__), Path(enco_residual_checks.__file__), Path(__file__)]:
        sources.append(dict(path=path.resolve().relative_to(top).as_posix(),
                            sha256=sha256(path.read_bytes()).hexdigest()))
    return sources, version, tables


def read_block(directory, record, version, head, saved):
    """Reopen an immutable survey block. Missing inputs never trigger a refit."""
    path = directory/"blocks"/(record["slug"]+".npz")
    payload = path.read_bytes()
    checksum = sha256(payload).hexdigest()
    if path.with_suffix(".sha256").read_text().strip() != checksum:
        raise ValueError("Invalid checkpoint digest")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        meta, rows = json.loads(data["info"].item())
        logs, shifts = data["logs"], data["shifts"]
    stamp = prior.fingerprint(record, version)
    if (meta["checkpoint"] != stamp or head["checkpoint"] != stamp
            or meta["slug"] != record["slug"] or meta["components"] != GROUPS*SHAPES
            or any(meta[key] != value for key, value in version.items())
            or logs.shape != (2, GROUPS, SHAPES, 6) or shifts.shape != (GROUPS, SHAPES)
            or not np.isfinite(logs).all() or not np.isfinite(shifts).all() or np.any(shifts < 0.)
            or [row["group"] for row in rows] != list(range(GROUPS))
            or saved.index.tolist() != list(range(GROUPS))):
        raise ValueError("Unexpected overlap arrays or input identity")
    group_error = 0.
    for key, value in zip(("p", "q"), logs, strict=True):
        expected = saved[[key+"_log_"+name for name in NAMES]].to_numpy()
        error = discrepancy(logsumexp(value, axis=1), expected, LOG_TOL)
        group_error = max(group_error, error)
    summary = dict(block_sha256=checksum, log_mass_sha256=digest(logs), upper_shift_sha256=digest(shifts),
                   checkpoint=stamp, group_log_error=group_error)
    return logs, shifts, summary


def innovation(group, other, d):
    """All-reading intercept variance by Schur complement and a separate full solve."""
    x = other.basis[:, 0]
    if (not np.all(x == 4.) or (other.scale, other.amplitude, other.power) != group.design
            or group.T.shape[0] != d.censored.sum()):
        raise ValueError("Unexpected basis, label ordering or reading dimension")
    prior_sd2 = group.C[0, 0]
    removed = group.T[:, 0]@group.T[:, 0]
    post_sd2 = prior_sd2-removed
    noise = d.log_sd**2+other.independent**2+1.e-9
    gram = other.gram+np.diag(noise)
    direct = 1.-x@np.linalg.solve(gram, x)
    minimum = 1./(1.+np.sum(x*x/noise))
    if not 0. < post_sd2 <= prior_sd2 <= 1.+TOL or post_sd2 < minimum-TOL or direct <= 0.:
        raise ArithmeticError("Invalid conditional intercept variance")
    return dict(point_variance=prior_sd2, remaining=post_sd2, removed=removed, direct=direct,
                lower_limit=minimum, direct_error=discrepancy(post_sd2, direct))


def residuals(record, saved, logs, upper):
    """Reconstruct all 256 covariance groups without screening or reading completions."""
    data, domain, field, _, audit = survey(record)
    slug = record["slug"]
    law = field.continuation
    d = data.canonical()
    reach, ecc, _ = np.asarray(geo.SHAPES).T
    # Rationalized form of 1 - sqrt(1-e^2).
    factor = np.tile(ecc**2/((1.+np.sqrt(1.-ecc**2))*4.*reach*(1.-ecc)), 3)
    rows, lower = [], np.full_like(upper, np.nan)
    groups = grouped(data, domain, law)
    direct = groups_for(d, domain.axis_scale, law)
    for j, (g, h, old) in enumerate(zip(groups, direct, saved.itertuples(), strict=True)):
        var = innovation(g, h, d)
        if (old.scale_km, old.amplitude, old.power, old.noise, old.fraction, old.length, old.prior) != (
                h.scale, h.amplitude, h.power, h.noise, h.fraction, h.length, h.prior):
            raise ValueError("Different historical label")
        u = factor*h.scale
        new = u*np.sqrt(var["remaining"])
        expected = u*np.sqrt(var["point_variance"])
        shift_error = discrepancy(expected, upper[j])
        # Use the identical stored upper multiplied by a factor in [0,1].
        # At Enco the ratio is exactly one.
        lower[j] = upper[j]*np.sqrt(var["remaining"]/var["point_variance"])
        shift_error = max(shift_error, discrepancy(lower[j], new))
        qa = g.loga-u*g.b[:, 0]-.5*u*u*(1.-var["point_variance"])
        ep = discrepancy(g.loga, logs[0, j, :, POINT], LOG_TOL)
        eq = discrepancy(qa, logs[1, j, :, POINT], LOG_TOL)
        rows.append(dict(slug=slug, group=j, labels=SHAPES, **var, point_error=ep,
                         shifted_point_error=eq, shift_error=shift_error,
                         equal=int((lower[j] == upper[j]).sum()), shift_min=lower[j].min(),
                         shift_max=lower[j].max(), max_loss=(upper[j]-lower[j]).max()))
    if (len(rows) != GROUPS or not np.isfinite(lower).all() or np.any(lower < 0.)
            or np.any(lower > upper) or (slug == SLUG and not np.array_equal(lower, upper))):
        raise ArithmeticError("Inconsistent shift controls")
    audit.update(groups=GROUPS, labels=lower.size, lower_shift_sha256=digest(lower))
    return lower.ravel(), rows, audit


def summarize(slug, logs, shifts, old_tv, previous):
    rows = dict(variation=[], decisions=[], sizes=[], prices=[])
    point = slug == SLUG
    settings = ((0, POINT, POINT),) if point else ((64, LOW64, HIGH64), (256, LOW256, HIGH256))
    ceiling, _ = prior.frozen(slug)
    for step, left, right in settings:
        tags = dict(slug=slug, subdivisions=step)
        saved = old_tv.loc[step]
        p, q = [Weights.from_logs(x[:, :, left].ravel(), x[:, :, right].ravel()) for x in logs]
        evidence = prior.ratios(logs, left, right)
        error = max(discrepancy(value, saved[key], LOG_TOL) for key, value in evidence.items())
        estimate = enco_residual.distance(p, q, shifts, saved, point=point)
        rows["variation"].append(dict(**tags, **estimate, **evidence, evidence_error=error))
        source, target, direction = (q, p, "q_to_p") if point else (p, q, "p_to_q")
        old = previous[previous.subdivisions == step].reset_index(drop=True)
        if (len(old) != 4 or not np.all(old.direction == direction)
                or not np.array_equal(old.threshold_km3, prior.LEVELS)
                or not np.array_equal(old.limit, ceiling)):
            raise ValueError("Different threshold, source or budget")
        for item in old.itertuples(index=False):
            key = dict(**tags, direction=direction, threshold_km3=item.threshold_km3)
            result, sizes, prices = enco_residual.compare(
                source, target, shifts, item.limit, saved.label_high, item.best, point=point)
            if item.old_target_lower > item.best+TOL:
                raise ArithmeticError("Previous upper contradicts a known volume event")
            rows["decisions"].append(dict(**key, **result, prior_volume_floor=item.old_target_lower))
            rows["sizes"].extend(dict(**key, **r) for r in sizes)
            rows["prices"].extend(dict(**key, **r) for r in prices)
    return rows


def run(root, previous):
    sources, version, tables = inventory()
    entries = cases(root)
    collection = dict(sources=sources, surveys=[], groups=[], **enco_residual_checks.controls())
    for slug in SURVEYS:
        start = process_time()
        record = entries[slug]
        groups = tables["groups"].set_index("group")
        saved = groups.loc[groups.slug == slug]
        head = tables["surveys"].set_index("slug").loc[slug]
        logs, upper, meta = read_block(previous, record, version, head, saved)
        lower, diagnostics, check = residuals(record, saved, logs, upper)
        tv, transfers = tables["variation"], tables["transfers"]
        rows = summarize(slug, logs, lower, tv[tv.slug == slug].set_index("subdivisions"),
                         transfers[transfers.slug == slug])
        collection["groups"].extend(diagnostics)
        for key, values in rows.items():
            collection.setdefault(key, []).extend(values)
        if prior.fingerprint(record, version) != meta["checkpoint"]:
            raise ValueError("Survey changed during evaluation")
        collection["surveys"].append(dict(**check, **meta))
        print(slug, "verified CPU s", process_time()-start, flush=True)
    if sources != inventory()[0]:
        raise ValueError("A source changed during evaluation")
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory")
    start = process_time()
    results = run(args.root, args.previous)
    for key, values in results.items():
        pd.DataFrame(values).to_csv(args.output/f"{key}.csv", index=False)
    print("CPU s", process_time()-start, flush=True)


if __name__ == "__main__":
    main()
