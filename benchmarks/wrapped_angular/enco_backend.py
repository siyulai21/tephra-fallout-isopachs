"""Check the integrated grouped conditioner against scalar and prototype paths."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.batched import evaluate_selected
from .enco_ep import group_states, posterior, regional, scalar_states
from .enco_ep_benchmark import ARCHIVED, INCOMING, PRIMARY, SIZES, error, prepare, state_arrays
from .enco_ep_pairs import compare, summary


def check_group(work, size, repeats=3):
    ids, counts = np.unique(work.selected[:, 0], return_counts=True)
    gid = ids[counts.argmax()]
    group = work.groups[gid]
    rank = work.selected[work.selected[:, 0] == gid, 1]
    shapes = rank[np.linspace(0, len(rank)-1, min(len(rank), size), dtype=int)]
    score_shape = len(work.groups), len(work.continuation.log_shape_prior)
    indices = gid*score_shape[1] + shapes

    def backend():
        return evaluate_selected(work.data, work.groups, indices, score_shape)

    methods = (lambda: scalar_states(work.data, group, shapes),
               lambda: group_states(work.data, group, shapes), backend)
    results = [None]*3
    timing = np.empty((3, repeats))
    for r in range(repeats):
        for k in np.roll(np.arange(3), r):
            start = process_time()
            output = methods[k]()
            timing[k, r] = process_time()-start
            if k == 2:
                np.testing.assert_array_equal([g*score_shape[1]+j for g, j, _ in output], indices)
                output = [part[2] for part in output]
            record = state_arrays(output)
            if results[k] is not None:
                for name, a in record.items():
                    np.testing.assert_array_equal(a, results[k][name])
            results[k] = record
    cpu = np.median(timing, axis=1)
    errors = {}
    for i, method in enumerate(("scalar", "prototype")):
        a, b = results[i], results[2]
        if a.keys() != b.keys():
            raise ValueError("The set of proposal outputs changed")
        selected = {key: error(a[key], b[key]) for key in a if key != "iterations"}
        exact = all(np.array_equal(a[key], b[key], equal_nan=True) for key in a)
        errors[method+"_identical"] = exact
        errors[method+"_changed_stops"] = int(np.count_nonzero(
            a.get("iterations", 0) != b.get("iterations", 0)))
        errors[method+"_max_error"] = max(v[0] for v in selected.values())
        errors[method+"_review_ratio"] = max(v[1] for v in selected.values())
    return dict(requested=size, shapes=len(shapes), group_id=gid, repeats=repeats,
                scalar_cpu_s=cpu[0], prototype_cpu_s=cpu[1], production_cpu_s=cpu[2],
                scalar_speedup=cpu[0]/cpu[2], **errors)


def corrected(work, domain, xy, reference=False):
    """Compare multiple-event production posteriors at survey and remote locations."""
    result = []
    with using_numerics("batched-conditioning"):
        actual = regional.Posterior.fit(work.data, domain.vent_latitude, continuation=work.continuation)
    values = summary(actual)
    for label in (("prototype", "reference") if reference else ("prototype",)):
        if label == "prototype":
            control = posterior(work)
        else:
            with using_numerics("reference"):
                control = regional.Posterior.fit(work.data, domain.vent_latitude, continuation=work.continuation)
        metrics = compare(summary(control), values)
        if control.continuation != actual.continuation:
            raise ValueError("Continued field geometry differs")
        log_mean, variance, cdf = 0., 0., 0.
        for noise in (False, True):
            a = control.distribution(xy, noise=noise)
            b = actual.distribution(xy, noise=noise)
            log_mean = max(log_mean, error(a.means, b.means)[0])
            variance = max(variance, error(a.variances, b.variances)[0])
            location = a.weights @ a.means
            cdf = max(cdf, error(a.cdf(location), b.cdf(location))[0])
        result.append(dict(control=label, components=len(actual.parts), probes=len(xy),
                           log_mean_error=log_mean, variance_error=variance, cdf_error=cdf, **metrics))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--incoming", type=Path, default=Path("data/inputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=ARCHIVED+tuple(INCOMING), action="append")
    parser.add_argument("--reference", action="append", choices=ARCHIVED+tuple(INCOMING),
                        default=["calbuco-2015", "chaiten-2008"])
    args = parser.parse_args()
    selected = args.case or PRIMARY
    if not args.packets and set(selected).intersection(INCOMING):
        parser.error("Provide --packets for incoming examples")
    args.output.mkdir(parents=True, exist_ok=True)
    for slug in selected:
        identity, work, _, _, _, domain, coords = prepare(slug, args.root, args.incoming, args.packets)
        timings = [dict(**identity, **check_group(work, size)) for size in SIZES]
        print(slug, "ratio", timings[-1]["scalar_speedup"], "worst",
              max(row["scalar_review_ratio"] for row in timings), flush=True)
        pd.DataFrame(timings).to_csv(args.output / (slug+"-backend-groups.csv"),
                                     index=False, float_format="%.12g")
        rows = corrected(work, domain, coords["mixed"], reference=slug in args.reference)
        print(slug, "posterior", rows, flush=True)
        pd.DataFrame([dict(**identity, **r) for r in rows]).to_csv(
            args.output / (slug+"-backend-posteriors.csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
