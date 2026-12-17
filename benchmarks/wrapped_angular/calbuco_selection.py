"""Conditional Calbuco sign surveys. Contains data supplied by UKRI.

See calibration/calbuco-2015/qualifiers/selection for the design and limitations.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import ndtr, ndtri, softmax

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import geometry, regional, report
from . import calbuco_qualifiers as design, calbuco_screen as screen, calbuco_withheld as history
from .calbuco_qualifiers import require
from .calibration_runs import version_record

FOLDER = design.STUDY / "selection"
PLAN = "c217fb337c714c65b9d9831541a6ec1cf15a54527bb488568505eae4260a9292"
HASHES = {
    "signed": "d62d6434c41facf2df95471e4b28db2fd58c1006f5feafb1fe428107bc78dd7d",
    "extra": "d11b3b23f9370b8f3487ff73f484ffd0fb6042d75457111560383449c7bf07a4",
}
ROWS = (11, 19, 21, 22, 23, 32, 48, 53, 20, 27)
SITES = "V-Cz.9 V-Cz.17 V-Cz.19 V-Cz.n.a.1 V-Cz.n.a.2 V-CAL022 V-CAL039 V-CAL044 V-Cz.18 V-CAL002".split()
FIXED = [0, 2, 3, 4, 5, 6, 7]
OBSERVED = 209  # 1 + 16 + 64 + 128, above at S3 rows 11, 23, 48, 53


def signs(d):
    """Row index encodes the above-threshold sites, least significant bit first."""
    return (np.arange(1 << d)[:, None] & (1 << np.arange(d))) != 0


def split(case):
    require("Plan changed", sha256((FOLDER / "PLAN.md").read_bytes()).hexdigest() == PLAN)
    require("Engine changed", report.engine_sha256() == design.ENGINE)
    blob, data = design.scenarios()[0][case]
    require("Survey edition", sha256(blob).hexdigest() == HASHES[case])
    n = len(data.xy) - 197
    ledger = {r["evidence_id"]: r["s3_row"] for r in design.tab(design.STUDY.parent / "ledger/stations.csv")}
    require("S3 crosswalk", [int(ledger[s]) for s in SITES] == list(ROWS))
    rows = {r["EvidenceID"]: i for i, r in enumerate(csv.DictReader(StringIO(blob.decode())), 2)}
    index = {r: i for i, r in enumerate(data.row_ids)}
    take = np.array([index[rows[s]] for s in SITES[:n]])
    keep = np.delete(np.arange(len(data.xy)), take)
    target = data.subset(take)
    require("Background", design.counts(data.subset(keep)) == (137, 0, 0, 60))
    require("Roster", not data.log_sd.any() and (target.censored & ~target.interval).all())
    require("Sites overlap", not set(map(tuple, data.xy[keep])).intersection(map(tuple, target.xy)))
    require("Signs", np.array_equal(target.lower_censored, signs(n)[OBSERVED]))
    np.testing.assert_allclose(np.exp(target.log_value), [3, 1, .01, .01, 1, .05, 1.5, 1, 1, 1][:n])
    return data, keep, take


def condition(data, keep, take, group):
    """Given the completed background, regress smooth and measured logs jointly."""
    b = group.basis[take]
    smooth = b @ b.T
    # Same stabilizers as BedConditioner, including the second for every event.
    cov = group.gram + np.diag(group.independent**2 + data.log_sd**2 + 1e-9 + 1e-11 * data.censored)
    joint = np.block([[smooth, smooth], [smooth, cov[np.ix_(take, take)]]])
    cross = np.vstack([b @ group.basis[keep].T, cov[np.ix_(take, keep)]])
    chol = np.linalg.cholesky(cov[np.ix_(keep, keep)])
    gain = cho_solve((chol, True), cross.T)
    v = joint - cross @ gain
    return group.mean[:, take] - data.log_value[take], gain, (v + v.T) / 2


def prepare(case):
    data, keep, take = split(case)
    lat = design.VENT[1]
    prior = geometry.Continuation.from_training(design.MODE, data.xy, EarthDomain.wgs84(lat).axis_scale)
    train = regional.SourceField(data.subset(keep), lat, "wrapped", prior)
    np.testing.assert_array_equal(train.data.row_ids, data.row_ids[keep])
    z = history.evidence(train, prior)
    blocks = {}
    for gid, group in enumerate(screen.grid(data, train.axis, prior)):
        if gid in train.groups:
            old = train.groups[gid]
            np.testing.assert_allclose(group.gram[np.ix_(keep, keep)], old.gram, atol=1e-11)
            np.testing.assert_allclose(group.mean[:, keep], old.mean, atol=1e-11)
            blocks[gid] = condition(data, keep, take, group)
    return train, blocks, prior, z


def integrate(mu, cov, weights, uniforms):
    """Integrate every Y pattern and its joint mass with each S above threshold.

    Columns of mu and cov are smooth S then measured Y, centered at log thresholds.
    Rows share a covariance. Each draw branches at both signs using common random
    numbers. Given the innovations for Y, integrate the remaining S analytically.
    """
    n, d = uniforms.shape
    require("Uniforms in the open interval", ((uniforms > 0) & (uniforms < 1)).all())
    chol = np.linalg.cholesky(cov[d:, d:])
    loading = solve_triangular(chol, cov[d:, :d], lower=True).T
    sd = np.sqrt(cov.diagonal()[:d] - (loading**2).sum(axis=1))
    w = weights[:, None]
    z = np.zeros((n, 1, d))
    for i in range(d):
        a = (mu[:, None, d + i] + z[:, :, :i] @ chol[i, :i]) / chol[i, i]
        below, above = ndtr(-a), ndtr(a)
        u = uniforms[:, i, None]
        w = np.concatenate([w * below, w * above], axis=1)
        z = np.concatenate([z, z], axis=1)
        lo, hi = u * below, u * above
        require("Conditional tail underflow", (lo > 0).all() and (hi > 0).all())
        z[:, :, i] = np.concatenate([ndtri(lo), -ndtri(hi)], axis=1)
    smooth = ndtr((mu[:, None, :d] + z @ loading.T) / sd)
    return w.sum(axis=0), np.einsum("np,npd->pd", w, smooth)


def survey(train, blocks, power, seed, reverse):
    parts, weights, receipt = regional.correction(train, power, seed)
    receipt["visited"] = {(g, j) for g, j, _ in parts}
    d = next(iter(blocks.values()))[0].shape[1]
    order = np.arange(d)[::-1] if reverse else np.arange(d)
    columns = np.r_[order, d + order]
    cells = signs(d)[:, order] @ (1 << np.arange(d))
    uniforms = np.random.default_rng([seed, power, 39139]).random((len(parts), d))
    ids = np.array([g for g, _, _ in parts])
    q, joint, background = np.zeros(2**d), np.zeros((2**d, d)), np.zeros(d)
    for gid in np.unique(ids):
        ix = np.flatnonzero(ids == gid)
        offset, gain, cov = blocks[gid]
        shapes = [parts[k][1] for k in ix]
        residual = np.stack([parts[k][2] for k in ix]) - train.groups[gid].mean[shapes]
        mu = np.tile(offset[shapes], 2) + residual @ gain
        background += weights[ix] @ ndtr(mu[:, :d] / np.sqrt(cov.diagonal()[:d]))
        for start in range(0, len(ix), 128):
            batch = slice(start, start + 128)
            p, j = integrate(mu[batch][:, columns], cov[np.ix_(columns, columns)],
                             weights[ix[batch]], uniforms[ix[batch]])
            q += p[cells]
            joint += j[cells][:, np.argsort(order)]
    require("Positive pattern masses", (q > 0).all() and abs(q.sum() - 1) < 1e-10)
    require("Smooth joint masses", (joint >= 0).all() and (joint <= q[:, None] * (1 + 1e-12)).all())
    return q, joint, background, receipt


def score(q, joint, background):
    """Compute both tails on the same surveys. Return masks for sensitivity checks."""
    bits = signs(len(background))
    rows, masks = {}, {}
    for label, prob in (("refit", joint / q[:, None]), ("frozen", background)):
        wrong = np.where(bits, prob, 1 - prob) < .25
        masks[label] = wrong
        for scope, eligible in (("all", np.ones(len(q), bool)), ("four", bits.sum(axis=1) == 4)):
            denom = q[eligible].sum()
            named = q[eligible & wrong[:, FIXED].all(axis=1)].sum() / denom
            anywhere = q[eligible & (wrong.sum(axis=1) >= 7)].sum() / denom
            rows[label + "_" + scope] = [named, anywhere, anywhere / named]
    return rows, masks


def component_bounds(case, train, prior, z, unseen=None):
    """Bound omitted or undrawn likelihoods relative to uncorrected background evidence.

    Apply the background tangent to every pattern if that bound is tiny. Otherwise
    tilt each sign combination and use log(sinh(x)/x) <= x**2/6 over the box.
    """
    data, keep, take = split(case)
    d = len(take)
    directions = 2 * signs(d).astype(int) - 1
    ids = np.array([(i, j) for i, j, _ in train.parts if unseen is None or (i, j) in unseen])
    total = tiny = 0.
    upper = np.zeros(1 << d)
    count = refined = 0
    for gid, g in enumerate(screen.grid(data, train.axis, prior)):
        mask = np.zeros(len(prior.log_shape_prior), dtype=bool)
        if len(ids):
            mask[ids[ids[:, 0] == gid, 1]] = True
        if unseen is None:
            mask = ~mask
        if not mask.any():
            continue
        c, slope, width, mean, gain, cov = screen.box(data, g, prior.log_shape_prior, keep, take)
        count += int(mask.sum())
        a, b = slope * width / 2, gain * width / 2
        log_cap = c - z + screen.log_box_factor(abs(a)).sum(axis=1)
        total += np.exp(log_cap[mask]).sum()
        tiny += np.exp(log_cap[mask & (log_cap < -70)]).sum()
        idx = np.flatnonzero(mask & (log_cap >= -70))
        refined += len(idx)
        # Expand ||a + t B||² using d-dimensional sufficient products.
        base = c - z + (a**2).sum(axis=1) / 6
        linear, quad = a @ b.T / 3, b @ b.T / 6
        for start in range(0, len(idx), 8192 // len(directions)):
            k = idx[start:start + 8192 // len(directions)]
            m = np.repeat(k, len(directions))
            t, penalty = screen.tilt(mean[m], cov, np.tile(directions, (len(k), 1)))
            bound = base[m] + penalty + (t * (linear[m] + t @ quad)).sum(axis=1)
            upper += np.exp(np.minimum(log_cap[m], bound)).reshape(len(k), -1).sum(axis=0)
    expected = train.detail["proposed"] - len(ids) if unseen is None else len(unseen)
    require("Grid coverage", count == expected)
    return upper + tiny, dict(count=count, tilted=refined, background=total, untilted_mass=tiny)


def pooled(draws):
    corrections = [r["log_evidence_correction"] for _, _, _, r in draws]
    q, joint, bg = (np.average(a, axis=0, weights=softmax(corrections))
                    for a in list(zip(*draws))[:3])
    return q, joint, bg, history.log_average(corrections)


def summary(values):
    q, joint, bg, _ = values
    scores, masks = score(q, joint, bg)
    return dict(tails=scores, historical=q[OBSERVED],
                changed_reports=int((masks["refit"] != masks["frozen"]).sum()))


def resolution(train, blocks, power):
    draws = [survey(train, blocks, power, seed, i >= 4) for i, seed in enumerate(history.SEEDS)]
    results = pooled(draws)
    receipts = [r for _, _, _, r in draws]
    checks = report.numerical_checks(dict(**train.detail, corrections=receipts))
    halves = [summary(pooled(part))["tails"] for part in (draws[:4], draws[4:])]
    individual = [summary(d)["tails"] for d in draws]
    scores = summary(results)["tails"]
    diagnostics = {}
    for key in scores:
        diagnostics[key] = dict(
            order_log_difference=np.abs(np.diff(np.log([h[key] for h in halves]), axis=0))[0].tolist(),
            scramble_log_range=np.ptp(np.log([s[key] for s in individual]), axis=0).tolist(),
        )
    return results, draws, dict(power=power, **summary(results), checks=checks,
                                log_correction=results[-1], diagnostics=diagnostics)


def stability(samples, upper, omitted):
    """Worst classification and screening margins over all scrambles and pools."""
    _, reference = score(*samples[-1][:3])
    changed = 0
    shift = tail_log_change = 0.
    margin = 1.
    for q, joint, bg, correction in samples:
        _, masks = score(q, joint, bg)
        bits = signs(len(bg))
        for key, probs in (("refit", joint / q[:, None]), ("frozen", bg)):
            wrong = masks[key]
            changed = max(changed, int((wrong != reference[key]).sum()))
            margin = min(margin, np.abs(np.where(bits, probs, 1 - probs) - .25).min())
            for eligible in (np.ones(len(q), bool), bits.sum(axis=1) == 4):
                for subset in (eligible, eligible & wrong[:, FIXED].all(axis=1),
                               eligible & (wrong.sum(axis=1) >= 7)):
                    ratio = min(omitted, upper[subset].sum()) / q[subset].sum() * np.exp(-correction)
                    tail_log_change = max(tail_log_change, np.log1p(ratio))
        worst = max(omitted, (upper / q).max()) * np.exp(-correction)
        shift = max(shift, worst / (1 + worst))
    return dict(changed=changed, min_margin=margin, max_screen_shift=shift,
                max_tail_log_shift_if_stable=tail_log_change)


def run(case):
    train, blocks, prior, z = prepare(case)
    coarse, low, a = resolution(train, blocks, 12)
    fine, high, b = resolution(train, blocks, 14)
    q, joint, bg, correction = fine
    bits = signs(len(bg))
    issues = []
    for record in (a, b):
        if not record["checks"]["passed"]:
            issues.append(f"background power {record['power']}")
        for key, check in record["diagnostics"].items():
            if max(check["order_log_difference"]) > .1:
                issues.append(f"{key} order at power {record['power']}")
            if record is b and max(check["scramble_log_range"]) > .1:
                issues.append(key + " fine scramble range")
    for key, values in a["tails"].items():
        if abs(np.log(np.array(values) / b["tails"][key])).max() > .1:
            issues.append(key + " resolution")
    previous = {}
    if case == "signed":
        ref = json.loads((history.FOLDER / "ratio.json").read_text())["fine"]["log_joint"]["matched"]
        for name, (mass, _, _, _) in (("coarse", coarse), ("fine", fine)):
            p = mass[OBSERVED] / mass[~bits[:, 1]].sum()
            previous[name] = dict(conditional=p, log_difference=np.log(p) - ref)
            if abs(np.log(p) - ref) > .1:
                issues.append("previous joint " + name)
    upper, bounds = component_bounds(case, train, prior, z)
    samples = [(p, j, u, r["log_evidence_correction"]) for p, j, u, r in low + high]
    robust = stability(samples + [coarse, fine], upper, bounds["background"])
    if robust["changed"] or robust["max_screen_shift"] >= robust["min_margin"]:
        issues.append("classification stability")
    if robust["max_tail_log_shift_if_stable"] > .1:
        issues.append("omitted tail mass")
    _, masks = score(q, joint, bg)
    if np.flatnonzero(masks["refit"][OBSERVED]).tolist() != FIXED:
        issues.append("historical disagreement")
    # Exploratory check. Positive proposal weight need not give a realized draw.
    visited = set.union(*(r["visited"] for _, _, _, r in high))
    missing = [(g, j) not in visited for g, j, _ in train.parts]
    unseen = {(g, j) for g, j, _ in train.parts} - visited
    unvisited, audit = component_bounds(case, train, prior, z, unseen)
    audit["proposal_weight"] = train.weights[missing].sum()
    audit["pooled_sensitivity"] = stability([fine], unvisited, audit["background"])
    version = version_record(design.MODE)
    ids = np.array([(i, j) for i, j, _ in train.parts], dtype="<i8")
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["above_mask", "probability", "opposed_refit", "opposed_frozen",
                     "min_distance_to_cut", "omitted_upper_over_retained"])
    distance = abs(np.where(bits, joint / q[:, None], 1 - joint / q[:, None]) - .25).min(axis=1)
    encode = 1 << np.arange(len(bg))
    for i, (r, f) in enumerate(zip(masks["refit"] @ encode, masks["frozen"] @ encode, strict=True)):
        writer.writerow([i, f"{q[i]:.13g}", r, f, f"{distance[i]:.12g}", f"{upper[i] / q[i] * np.exp(-correction):.12g}"])
    text = table.getvalue()
    result = dict(case=case, input_sha256=HASHES[case], plan_sha256=PLAN, engine_sha256=design.ENGINE,
                  python=version["python"], packages=version["packages"], seeds=history.SEEDS,
                  background_sha256=design.evidence_fingerprint(train.data),
                  shape_sha256=sha256(prior.log_shape_prior.astype("<f8").tobytes()).hexdigest(),
                  ids_sha256=sha256(ids.tobytes()).hexdigest(), screen=train.detail, log_pre_correction=z,
                  s3_rows=ROWS[:len(bg)], sites=SITES[:len(bg)], named_s3=[ROWS[i] for i in FIXED],
                  table_sha256=sha256(text.encode()).hexdigest(), four_above=q[bits.sum(axis=1) == 4].sum(),
                  tail_columns=["named", "anywhere", "ratio"], coarse=a, fine=b,
                  previous=previous, screening=bounds, stability=robust, unvisited=audit, flags=issues)
    return text, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=HASHES)
    parser.add_argument("--output", required=True, type=Path, help="New directory for this roster")
    args = parser.parse_args()
    args.output.mkdir()
    with using_numerics("accelerated"):
        table, result = run(args.case)
    path = args.output / args.case
    path.with_suffix(".csv").write_text(table)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.case, result["fine"]["tails"], result["flags"])


if __name__ == "__main__":
    main()
