"""Paired, single-interpreter checks of complete scalar and batched posteriors.

Each timing includes screening, proposal generation, component retention,
importance correction and covariance preparation. The fixed continuation is
given to the scalar solver, matching the regional API. The batched route also
reconstructs the continuation from coordinates in its timed call.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core.numerics import using_numerics
from .enco_ep import plan, posterior, regional
from .enco_ep_benchmark import ARCHIVED, INCOMING, error, prepare


PAIRED = ("calbuco-2015", "sakurajima-bunmei", "hudson-1991", "tajogaite-2021")


def summary(fit):
    """Small and large arrays used by the corrected field and prediction methods."""
    ids = np.asarray([part[:2] for part in fit.parts])
    completed = np.asarray([part[2] for part in fit.parts])
    draws = np.asarray([[r["seed"], r["power"]] for r in fit.detail["corrections"]])
    metrics = np.asarray([[r[k] for k in ("relative_ess", "log_evidence_correction", "largest_weight")]
                          for r in fit.detail["corrections"]])
    arrays = dict(
        assignments=ids, logs=completed, weights=fit.weights, samplers=draws, corrections=metrics,
        ep=np.asarray(fit.detail["max_ep_residual"]),
        sizes=np.array([fit.detail["refined"], fit.detail["retained"]]),
    )
    arrays["beta"] = np.zeros((len(ids), next(iter(fit.geometry.values()))[4].shape[1]))
    for ix, _, _, _, beta, _ in fit.geometry.values():
        arrays["beta"][ix] = beta
    arrays["covariance"] = np.stack([g[5] for g in fit.geometry.values()])
    return arrays


def fingerprint(arrays):
    digest = sha256()
    for key in sorted(arrays):
        digest.update(str((key, arrays[key].shape, arrays[key].dtype)).encode())
        digest.update(np.ascontiguousarray(arrays[key]).tobytes())
    return digest.hexdigest()


def compare(a, b):
    for key in ("sizes", "samplers"):
        np.testing.assert_array_equal(a[key], b[key])
    changed = np.count_nonzero(np.any(a["assignments"] != b["assignments"], axis=1))
    delta = {key: error(a[key], b[key]) for key in ("logs", "weights", "corrections", "ep", "beta", "covariance")}
    return dict(changed_assignments=changed, weight_total_variation=.5*np.abs(a["weights"]-b["weights"]).sum(),
                review_ratio=max(v[1] for v in delta.values()), **{key+"_error": v[0] for key, v in delta.items()})


def paired(data, latitude, continuation, repeats):
    """Alternate order across repeats and check every simulated log and assignment."""
    fingerprints = [None, None]
    for j in range(repeats):
        records = [None, None]
        elapsed = np.zeros(2)
        for k in ((0, 1) if j % 2 == 0 else (1, 0)):
            with using_numerics("reference"):
                start = process_time()
                if k == 0:
                    fit = regional.Posterior.fit(data, latitude, continuation=continuation)
                else:
                    fit = posterior(plan(data, latitude, continuation.mode))
                elapsed[k] = process_time()-start
            if fit.continuation != continuation:
                raise ValueError("The two calculations require identical continuations")
            records[k] = summary(fit)
            del fit
            check = fingerprint(records[k])
            if fingerprints[k] and fingerprints[k] != check:
                raise ValueError("Nonrepeatable complete posterior")
            fingerprints[k] = check
        refined, retained = records[0]["sizes"]
        yield dict(repeat=j+1, scalar_first=not bool(j % 2), refined=refined, retained=retained,
                   components=len(records[0]["weights"]), scalar_cpu_s=elapsed[0], batched_cpu_s=elapsed[1],
                   speedup=elapsed[0]/elapsed[1], **compare(*records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--incoming", type=Path, default=Path("data/replay"))
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--case", action="append", choices=ARCHIVED+tuple(INCOMING))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    selected = args.case or PAIRED
    if (not args.packets and set(INCOMING).intersection(selected)) or args.repeats < 1:
        parser.error("Provide --packets for new cases and use positive repeats")
    args.output.mkdir(parents=True, exist_ok=True)
    for slug in selected:
        identity, work, _, _, _, domain, _ = prepare(slug, args.root, args.incoming, args.packets)
        rows = []
        for result in paired(work.data, domain.vent_latitude, work.continuation, args.repeats):
            print(slug, result, flush=True)
            rows.append(dict(**identity, **result))
            pd.DataFrame(rows).to_csv(args.output / (slug+"-pairs.csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
