"""Check the moderate-coupling prototype against ALLOCATION.md. CPU replay, one thread."""
import argparse
from math import log

import numpy as np
from scipy.special import logsumexp

from benchmarks import novarupta_triplet as study
from benchmarks.phase_allocation import Conditional


def estimates(model, method, fold, diagnostics):
    proposal = model.proposal()
    runs = [model.sequence(proposal, seed) for seed in range(20261219, 20261223)]
    prior = None
    for step in range(1, 17):
        values = [next(run) for run in runs]
        if step not in (1, 4, 16):
            continue
        means, ess, peak = map(np.asarray, zip(*values, strict=True))
        if not np.isfinite(means).all() or not np.isfinite([ess, peak]).all():
            raise ArithmeticError(f"Numerical failure at {method} {fold}")
        pooled = means.mean(axis=0)
        excess = logsumexp(pooled[:, 1:], axis=1) - pooled[:, 0]
        if max(excess) > 1.e-10:
            raise ArithmeticError("Common-weight Jensen check failed")
        spread = np.ptp(means, axis=0).max()
        change = np.max(abs(pooled - prior)) if prior is not None else None
        passed = (change is not None and change <= .01 and spread <= .02 and ess.min() >= .02 and peak.max() < .01)
        diagnostics.append(dict(method=method, fold=fold, samples=8192*step, ratios=len(proposal.mode),
                                max_gradient=proposal.max_gradient, max_mode_change=proposal.mode_difference,
                                ess_fraction_min=ess.min(), weight_max=peak.max(), spread=spread,
                                change=change, passed=int(passed)))
        if passed:
            break
        prior = pooled
    return pooled, passed


def run():
    sites = study.sites()
    mu, c, k = study.components(sites, .5, 8.)
    cov = np.kron(k, c)
    rows, diagnostics = [], []
    for held, omit in study.folds(sites, 2.):
        ids = [i for i, s in enumerate(sites) if s.name in held]
        fold = held[0] if len(held) == 1 else "gap"
        for method in ("paired", "layers"):
            obs = study.training(sites, omit, "main", method)
            law = Conditional(mu.ravel(), cov, obs, ids)
            forecasts, ok = estimates(law, method, fold, diagnostics)
            for key, group, y in study.targets(sites, held):
                i, layer = divmod(key, 4)
                pred = forecasts[ids.index(i)]
                error = pred[layer] - log(y)
                rows.append(dict(method=method, fold=fold, site=sites[i].name, group=group, observed_cm=y,
                                 log_T=pred[0], log_W=pred[1], log_E=pred[2], log_H=pred[3],
                                 signed=error, loss=max(0., -error) if group == "minimum" else abs(error),
                                 passed=int(ok)))
        print(fold, "checked", flush=True)
    if len(rows) != 74 or len({(r["method"], r["fold"], r["group"], r["site"]) for r in rows}) != 74:
        raise ValueError("Incomplete allocation comparison")
    return rows, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing tables")
    args = parser.parse_args()
    rows, diagnostics = run()
    for filename, data in (("allocation.csv", rows), ("integration.csv", diagnostics)):
        path = study.OUT / filename
        if args.write and not path.exists():
            path.write_bytes(study.table(data))
        saved = study.survey.read_csv(path)
        for a, b in zip(saved, data, strict=True):
            for key, v in b.items():
                if isinstance(v, float):
                    if abs(float(a[key]) - v) > 1.e-6:
                        raise ValueError(f"Check {filename}, {key}")
                elif a[key] != ("" if v is None else str(v)):
                    raise ValueError(f"Check {filename}, {key}")
    failed = {(p["method"], p["fold"]) for p in rows if not p["passed"]}
    print(f"{len(failed)} of 66 integrations unresolved", sorted(failed))


if __name__ == "__main__":
    main()
