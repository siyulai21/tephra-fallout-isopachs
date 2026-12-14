"""Full-label convex volume tails for two historical surveys.

Requires the source-matched overlap blocks. Does not fit, screen or sample
any labels or fields. See enco-convex-volume/design.md.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import enco_moment_data as history
from . import enco_moment_study as prior
from . import enco_convex_volume as geometry
from . import enco_convex_volume_checks as checks
from . import enco_convex_volume_transfer as transfer
from .enco_filters import STUDIES
from .enco_overlap import TOL, LOG_TOL
from .enco_overlap_data import DISK, GROUPS, SHAPES, SLUG, POINT, LOW64, HIGH64, LOW256, HIGH256, discrepancy, geo
from .enco_overlap_study import fingerprint, LEVELS
from .enco_residual_study import digest, read_table
from .enco_tail import cases


DESIGN = "d7cb308d358a7cb4bf7b47a5700ddcec70b4e70c5e71ee86f2ce13aa74ffee9e"


def inventory():
    """Check previous receipts and hash every additional numerical source."""
    records, version, tables = history.inventory(prior.__file__)
    base = Path(__file__).resolve().parents[2]
    design = STUDIES/"enco-convex-volume/design.md"
    previous = STUDIES/"enco-moment-transfer"
    sources = previous/"sources.csv"
    if (sha256(design.read_bytes()).hexdigest() != DESIGN
            or records != read_table(sources).to_dict("records")):
        raise ValueError("Changed registration or earlier source")
    files = [sources, design, *[Path(m.__file__) for m in (geometry, checks, transfer)], Path(__file__)]
    for name, count in (("decisions", 24), ("surveys", 2), ("groups", 512), ("means", 6)):
        path = previous/(name+".csv")
        values = read_table(path)
        if len(values) != count:
            raise ValueError("Changed earlier study dimensions")
        tables["old_"+name] = values
        files.append(path)
    for path in files:
        records.append(dict(path=path.resolve().relative_to(base).as_posix(),
                            sha256=sha256(path.read_bytes()).hexdigest()))
    if len(records) != len({r["path"] for r in records}):
        raise ValueError("Repeated source or missing dependency")
    return records, version, tables


def previous_levels(slug, step, adverse, tables):
    """Read both decisions before computing new survival ceilings.

    Preserve earlier adverse limits. Also require at least a 1e-8
    enlargement of any earlier nominal ceiling used as an external bound.
    """
    prior_rows = tables["old_decisions"]
    saved = prior_rows[(prior_rows.slug == slug) & (prior_rows.subdivisions == step)]
    nominal = saved[~saved.adverse]
    current = saved[saved.adverse == adverse]
    np.testing.assert_array_equal(current.threshold_km3, LEVELS)
    np.testing.assert_array_equal(nominal.threshold_km3, LEVELS)
    eps = TOL if adverse else 0.
    rows = []
    for record, reference in zip(current.itertuples(), nominal.itertuples(), strict=True):
        old = dict(threshold_km3=record.threshold_km3, global_markov=record.global_markov)
        for model in ("p", "q"):
            floor, upper = model+"_floor", model+"_upper"
            earlier = model+"_previous"
            old[floor] = max(0., min(getattr(record, floor), getattr(reference, floor)-eps))
            old[earlier] = min(1., max(getattr(record, upper), getattr(reference, upper)+eps))
            if prior.cutoff(old[floor], old[earlier]) != getattr(record, model+"_975"):
                raise ArithmeticError("Inconsistent earlier probability classification")
        rows.append(old)
    return rows


def scales(record, logs, shifts, saved, tables, receipt):
    """Check the full and residual amplitude variances and shift projection."""
    slug = record["slug"]
    diagnostics, sigma, head = history.scales(record, logs, shifts, saved, tables)
    old = tables["old_surveys"].set_index("slug").loc[slug]
    current = dict(**head, **receipt)
    for key in ("input_sha256", "posterior_sha256", "earth_integrals_sha256",
                "log_mass_sha256", "upper_shift_sha256", "checkpoint",
                "log_moment_sha256", "sigma_sha256"):
        if current[key] != old[key]:
            raise ValueError("Different input or intermediate array "+key)
    groups = tables["old_groups"]
    earlier = groups[groups.slug == slug]
    if earlier.group.tolist() != list(range(GROUPS)):
        raise ValueError("Changed prior covariance order")
    reach, e, _ = np.asarray(geo.SHAPES).T
    factor = np.tile(e**2/((1.+np.sqrt(1.-e**2))*4.*reach*(1.-e)), 3)
    u = saved.scale_km.to_numpy()[:, None]*factor
    if u.shape != (GROUPS, SHAPES) or np.any(u < 0.):
        raise ValueError("Unexpected transport shape order")
    projection, remaining, error = transfer.displacement(u, sigma, shifts)
    current.update(projection_error=error, u_sha256=digest(u))
    for j, (r, v) in enumerate(zip(diagnostics, earlier.itertuples(), strict=True)):
        r.update(prior_sigma_error=discrepancy(r["sigma"], v.sigma),
                 prior_coefficient_error=discrepancy(r["coefficient"], v.coefficient),
                 prior_observation_error=discrepancy(r["observation"], v.observation),
                 largest_projection=projection[j].max(), largest_remaining=remaining[j].max(),
                 largest_displacement=shifts[j].max())
    return diagnostics, sigma, u, current


def calculate(slug, logs, top, sigma, shifts, u, tables):
    rows = dict(means=[], decisions=[], caps=[], prices=[])
    saved_means = tables["old_means"].set_index(["slug", "subdivisions", "adverse"])
    levels = ((0, POINT, POINT),) if slug == SLUG else ((64, LOW64, HIGH64), (256, LOW256, HIGH256))
    for step, left, right in levels:
        for adverse in (False, True):
            key = dict(slug=slug, subdivisions=step, adverse=adverse)
            earlier = previous_levels(slug, step, adverse, tables)
            saved = saved_means.loc[(slug, step, adverse)]
            uncertainty = LOG_TOL if adverse else 0.
            args = prior.parameters(logs, top, sigma, shifts, left, right, adverse)
            p, q, log_moment, join, arm, log_mean = args
            event = transfer.probabilities(logs, left, right, adverse)
            # Divide the numerator by the point weight only. The support
            # inequality already accounts for the bounded-reading event.
            point = top-logs[1, :, :, POINT]+2.*uncertainty
            # For this identity alone divide the lower joint weight
            # by the lower point weight, cancelling their equal changes.
            relative = logs[1, :, :, left]-logs[1, :, :, POINT]
            checksums = dict(
                log_numerator_error=discrepancy(logsumexp(top)+uncertainty, saved.log_numerator, LOG_TOL),
                log_denominator_error=discrepancy(q.log_evidence_low, saved.log_denominator, LOG_TOL),
                log_mean_error=discrepancy(log_mean, np.log(saved.upper_km3), LOG_TOL),
                factorization_error=discrepancy(log_moment+relative, point, LOG_TOL),
                sigma_error=discrepancy(np.array([join.sigma.min(), join.sigma.max()]),
                                        np.array([saved.min_sigma, saved.max_sigma])),
                shift_error=discrepancy(arm.max(), saved.max_shift))
            rows["means"].append(dict(**key, **checksums, upper_km3=np.exp(log_mean),
                                      min_log_point_moment=point.min(), max_log_point_moment=point.max(),
                                      min_log_source=event[0].min(), min_log_target_p=event[1].min(),
                                      min_log_target_q=event[2].min(),
                                      min_log_mass_p=p.high.min(), min_log_mass_q=q.high.min()))
            for old in earlier:
                result, caps, prices = transfer.threshold(old, args, point, event, u,
                                                          points=step == 0, adverse=adverse)
                stamp = dict(**key, threshold_km3=old["threshold_km3"])
                rows["decisions"].append(dict(**stamp, **result))
                rows["caps"].extend(dict(**stamp, **item) for item in caps)
                rows["prices"].extend(dict(**stamp, **item) for item in prices)
    return rows


def run(root, previous):
    sources, version, tables = inventory()
    collection = dict(sources=sources, surveys=[], groups=[], **checks.controls())
    records = cases(root)
    for slug in DISK:
        start = process_time()
        record = records[slug]
        logs, shifts, top, saved, receipt = history.load(previous, record, version, tables)
        diagnostics, sigma, u, meta = scales(record, logs, shifts, saved, tables, receipt)
        collection["surveys"].append(meta)
        collection["groups"].extend(diagnostics)
        results = calculate(slug, logs, top, sigma, shifts, u, tables)
        if fingerprint(record, version) != meta["checkpoint"]:
            raise ValueError("Survey changed during evaluation")
        for k, v in results.items():
            collection.setdefault(k, []).extend(v)
        print(slug, "verified CPU s", process_time()-start, flush=True)
    if sources != inventory()[0]:
        raise ValueError("Source changed during calculation")
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        raise ValueError("Use a fresh output folder")
    start = process_time()
    results = run(args.root, args.previous)
    for k, v in results.items():
        pd.DataFrame(v).to_csv(args.output/(k+".csv"), index=False)
    print("CPU s", process_time()-start, flush=True)


if __name__ == "__main__":
    main()
