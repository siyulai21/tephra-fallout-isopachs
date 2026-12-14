"""Measure batched wrapped proposals against the scalar route and archived posteriors."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.field import RegionalField
from .enco_ep import group_states, plan, posterior, scalar_states
from .enco_tail import archived, cases
from .enco_timing import PROBABILITIES, baseline, blocks


ARCHIVED = ("mocho-enco", "hudson-1991", "mocho-pirehueico", "sakurajima-bunmei", "mazama")
INCOMING = {
    "calbuco-2015": ("calbuco-2015-two-pulses-observations.csv",
                     "2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b"),
    "tajogaite-2021": ("tajogaite-2021-field-surveys-fitting.csv",
                       "8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe"),
    "chaiten-2008": ("chaiten-2008-may-fitting.csv",
                     "f7cd88a8dc1bd2dd7d726f5fad36e6169ef96861d075c1854c97afe36df1c5cd"),
}
# The 328-site Chaitén input was superseded during this comparison. Retain
# the frozen hash only as a separate numerical control selected explicitly.
PRIMARY = ARCHIVED+("calbuco-2015", "tajogaite-2021")
EXTENSION = ("chaiten-2008",)
REFERENCE_ENGINE = "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"
ACCELERATED_ENGINE = "4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571"
SIZES = (1, 8, 32)
REGIONS = ("vent", "survey", "outer", "antipodal", "mixed")
EVENT_KEYS = ("X", "sd", "target", "lower", "hi", "mean", "cov", "tau", "eta", "cs", "logz")


def state_arrays(states):
    """Collect every value the downstream correction reads, including event flags."""
    result = {k: np.array([s[k] for s in states]) for k in ("logz", "ep_residual")}
    if "bound_state" in states[0]:
        result["conditional_mean"] = np.array([s["conditional_mean"] for s in states])
        bounds = [s["bound_state"] for s in states]
        result["iterations"] = np.array([b.get("iterations", 0) for b in bounds])
        for k in EVENT_KEYS:
            result["event_"+k] = np.array([b[k] for b in bounds])
    return result


def error(reference, candidate):
    """Absolute difference and fraction of the abs+relative 1e-8 review threshold."""
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("Mismatched arrays or interval flags")
    keep = ~np.isnan(a)
    if not np.isfinite(a[keep]).all() or not np.isfinite(b[keep]).all():
        raise ArithmeticError("Nonfinite proposal field")
    gap = np.abs(a[keep] - b[keep])
    return gap.max(initial=0.), (gap/(1.e-8*(1.+np.abs(a[keep])))).max(initial=0.)


def compare_group(work, gid, shape, repeats=3):
    """Include geometry setup in each timing and change call order each repeat."""
    methods = (scalar_states, group_states)
    times = np.empty((2, repeats))
    records = [None, None]
    for j in range(repeats):
        for k in ((0, 1) if j % 2 == 0 else (1, 0)):
            start = process_time()
            states = methods[k](work.data, work.groups[gid], shape)
            times[k, j] = process_time()-start
            values = state_arrays(states)
            if records[k] is not None:
                for label in values:
                    np.testing.assert_array_equal(values[label], records[k][label])
            records[k] = values
    ref, batched = records
    if ref.keys() != batched.keys():
        raise ValueError("Missing event diagnostics")
    delta = {k: error(v, batched[k]) for k, v in ref.items() if k != "iterations"}
    typical = np.median(times, axis=1)
    steps = ref.get("iterations", np.zeros(len(shape)))
    return dict(
        shapes=len(shape), repeats=repeats, scalar_cpu_s=typical[0], batched_cpu_s=typical[1],
        speedup=typical[0]/typical[1], scalar_min_s=times[0].min(), scalar_max_s=times[0].max(),
        batched_min_s=times[1].min(), batched_max_s=times[1].max(),
        min_iterations=steps.min(), max_iterations=steps.max(),
        changed_stops=int(np.count_nonzero(steps != batched.get("iterations", steps))),
        max_residual=ref["ep_residual"].max(),
        review_ratio=max(v[1] for v in delta.values()), **{k+"_error": v[0] for k, v in delta.items()},
    )


def timed_groups(work, repeats=3):
    labels, counts = np.unique(work.selected[:, 0], return_counts=True)
    gid = labels[counts.argmax()]
    rank = work.selected[work.selected[:, 0] == gid, 1]
    for size in SIZES:
        selected = rank[np.linspace(0, len(rank)-1, min(size, len(rank)), dtype=int)]
        result = compare_group(work, gid, selected, repeats)
        yield dict(
            refined=len(work.selected), groups=len(labels), min_group=counts.min(),
            median_group=np.median(counts), max_group=counts.max(), group_id=gid,
            requested=size, **result,
        )


def timed_maps(field, domain, coords, repeats):
    """Measure historical three-quartile computation separately from the fit."""
    for region in REGIONS:
        xy = coords[region]
        samples = []
        baseline_q = None
        for _ in range(repeats):
            start = process_time()
            law = field.distribution(xy)
            split = process_time()
            q = np.asarray([baseline(law, p) for p in PROBABILITIES])
            end = process_time()
            samples.append((split-start, end-split, end-start))
            if baseline_q is not None:
                np.testing.assert_array_equal(q, baseline_q)
            baseline_q = q
        cpu = np.median(samples, axis=0)
        r = domain.rho(xy)
        yield dict(region=region, repeats=repeats, components=len(field.weights), locations=len(xy),
                   min_radius_km=r.min(), max_radius_km=r.max(),
                   distribution_cpu_s=cpu[0], quartiles_cpu_s=cpu[1], block_cpu_s=cpu[2])


def compare_posterior(work, field, report, xy):
    """Restore original component order and check the complete corrected posterior."""
    start = process_time()
    result = posterior(work)
    reg = RegionalField.from_fit(result)
    elapsed = process_time()-start
    prior = report["fit"]
    if result.detail["retained"] != prior["retained"] or result.detail["refined"] != prior["refined"]:
        raise ValueError("Screened component count changed")
    metrics = {}
    def update(key, a, b):
        absolute, fraction = error(a, b)
        metrics[key] = max(metrics.get(key, 0.), absolute)
        metrics["review_ratio"] = max(metrics.get("review_ratio", 0.), fraction)
    update("ep_error", prior["max_ep_residual"], result.detail["max_ep_residual"])
    for a, b in zip(prior["corrections"], result.detail["corrections"], strict=True):
        if a["seed"] != b["seed"] or a["power"] != b["power"]:
            raise ValueError("Changed sampler or precision")
        for key in ("relative_ess", "log_evidence_correction", "largest_weight"):
            update(key+"_error", a[key], b[key])
    update("weight_error", field.weights, reg.weights)
    if field.continuation.mode != reg.continuation.mode:
        raise ValueError("Group continuation mode changed")
    # Archived coordinates can differ in the last few digits across numerical
    # libraries. Record continuous inputs explicitly and flag the usual tolerance.
    for attr in ("inner_radius_km", "upwind_variance", "support"):
        update(attr+"_error", getattr(field.continuation, attr), getattr(reg.continuation, attr))
    changed = 0
    for a, b in zip(field.groups, reg.groups, strict=True):
        if tuple(a.design) != tuple(b.design):
            raise ValueError("Changed coefficient design")
        changed += int(np.count_nonzero((a.index != b.index) | (a.shape != b.shape)))
        update("coefficient_error", a.beta, b.beta)
        update("covariance_error", a.covariance, b.covariance)
    a, b = field.distribution(xy), reg.distribution(xy)
    update("log_mean_error", a.means, b.means)
    update("variance_error", a.variances, b.variances)
    for level in PROBABILITIES:
        q = baseline(a, level)
        update("cdf_error", a.cdf(q), b.cdf(q))
    return dict(retained=prior["retained"], components=len(reg.weights), locations=len(xy),
                batched_posterior_cpu_s=elapsed, changed_assignments=changed,
                weight_total_variation=.5*np.sum(np.abs(reg.weights-field.weights)), **metrics)


def check_packet_engine(slug, folder, report):
    """Separate historical reference packets from the later accelerated fixture."""
    expected = "accelerated" if slug in EXTENSION else "reference"
    with np.load(folder / "posterior.npz", allow_pickle=False) as packet:
        if (str(packet.get("numerical_backend", "reference")) != expected
                or report.get("numerical_backend", "reference") != expected
                or str(packet["continuation"]) != report["fit"]["continuation"]):
            raise ValueError(f"Changed numerical backend or continuation for {slug}")
    engine = ACCELERATED_ENGINE if slug in EXTENSION else REFERENCE_ENGINE
    if slug in INCOMING and report["engine_sha256"] != engine:
        raise ValueError(f"Use the specified fitting engine for {slug}")


def prepare(slug, root, incoming, packets):
    if slug in INCOMING:
        filename, expected = INCOMING[slug]
        path = incoming / filename
        folder = packets / slug
    else:
        record = cases(root)[slug]
        path, folder = record["path"], record["folder"]
        expected = None
    d, meta = audited_data(path)
    field, domain, edges, report, _ = archived(folder)
    check_packet_engine(slug, folder, report)
    if (meta["input_sha256"] != report["input_sha256"] or report["vent_lonlat"] != meta["vent_lonlat"]
            or expected and expected != meta["input_sha256"]):
        raise ValueError(f"Input edition mismatch for {slug}")
    np.testing.assert_array_equal(d.row_ids, report["fit"]["training_rows"])
    start = process_time()
    work = plan(d, meta["vent_lonlat"][1], field.continuation.mode)
    t = process_time()-start
    if len(work.selected) != report["fit"]["refined"]:
        raise ValueError("Archived screen size differs")
    identity = dict(slug=slug, input_sha256=meta["input_sha256"],
                    posterior_sha256=report["artifacts_sha256"]["posterior.npz"],
                    mode=field.continuation.mode, rows=len(d.xy),
                    intervals=int(d.interval.sum()), upper_only=int((d.censored & ~d.interval).sum()))
    return identity, work, t, field, report, domain, blocks(domain, edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--incoming", type=Path, default=Path("data/inputs"))
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--case", action="append", choices=ARCHIVED+tuple(INCOMING))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--posterior", action="store_true")
    args = parser.parse_args()
    selected = args.case or PRIMARY
    if (not args.packets and set(INCOMING).intersection(selected)) or args.repeats < 1:
        parser.error("Provide --packets for new cases and use positive repeats")
    args.output.mkdir(parents=True, exist_ok=True)
    for slug in selected:
        identity, work, timing, field, report, domain, coords = prepare(
            slug, args.root, args.incoming, args.packets)
        print(slug, "screen", timing, flush=True)
        rows = []
        for result in timed_groups(work, args.repeats):
            rows.append(dict(**identity, screen_cpu_s=timing, **result))
            print(slug, result["shapes"], result["speedup"], result["review_ratio"],
                  result["changed_stops"], flush=True)
        pd.DataFrame(rows).to_csv(args.output / (slug+"-groups.csv"), index=False, float_format="%.12g")
        if args.posterior:
            result = compare_posterior(work, field, report, coords["mixed"])
            print(slug, "posterior", result, flush=True)
            pd.DataFrame([dict(**identity, **result)]).to_csv(
                args.output / (slug+"-posterior.csv"), index=False, float_format="%.12g")
        rows = []
        for result in timed_maps(field, domain, coords, args.repeats):
            print(slug, result["region"], result["block_cpu_s"], flush=True)
            rows.append(dict(**identity, **result))
        pd.DataFrame(rows).to_csv(args.output / (slug+"-blocks.csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
