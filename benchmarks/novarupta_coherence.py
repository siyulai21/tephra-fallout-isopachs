"""Necessary Jensen inequality for a common conditional interpretation of the log forecasts."""
import argparse
from math import log

import numpy as np
from scipy.special import logsumexp

from benchmarks import novarupta_triplet as study


def check(law, obs, sites, indices, test):
    """Predict all unknown quantities at once, conditioning on any measured layers."""
    keys = [4*i + j for i in indices for j in range(4)]
    query = [k for k in keys if k not in obs]
    pred = dict(zip(query, law.project(obs, query)[0], strict=True))
    for i in indices:
        t = 4*i
        seen = [k for k in range(t+1, t+4) if k in obs]
        logs = [log(obs[k]) if k in obs else pred[k] for k in range(t+1, t+4)]
        difference = logsumexp(logs) - pred[t]
        known = sum(obs[k] for k in seen)
        yield dict(test=test, site=sites[i].name, projected_cm=np.exp(pred[t]),
                   sum_components_cm=np.exp(logs).sum(), known_cm=known,
                   log_excess=difference, reversal=int(difference > .001),
                   below_known=int(known > 0 and log(known) - pred[t] > .001))


def run(order, degree):
    sites = study.sites()
    isolated = [i for i, s in enumerate(sites) if not s.total and not s.minimum]
    rows = []
    for rho in study.COUPLINGS:
        laws = {scale: study.prior(sites, rho, scale, order, degree) for scale in (3., 8., 20.)}
        for setting in study.SETTINGS:
            law = laws[{"L3": 3., "L20": 20.}.get(setting, 8.)]
            trials = [((), set()), *study.folds(sites, 5. if setting == "buffer5" else 2.)]
            for held, omit in trials:
                obs = study.training(sites, omit, setting, "layers")
                test = "full" if not held else ("gap" if held == study.GAP else "held")
                indices = [i for i, s in enumerate(sites) if s.name in held] if held else isolated
                for row in check(law, obs, sites, indices, test):
                    rows.append(dict(setting=setting, rho=rho, **row))
    return rows


def build():
    low, high = run(40, 20), run(80, 40)
    errors = []
    for a, b in zip(low, high, strict=True):
        if any(a[k] != b[k] for k in ("setting", "rho", "test", "site", "reversal", "below_known")):
            raise ArithmeticError("Resolve classification before interpretation")
        errors.append(abs(a["log_excess"] - b["log_excess"]))
    if len(high) != 36 * (32 + 4 + 13) or max(errors) > .001:
        raise ValueError("Check roster or refine quadrature")
    print(f"{len(high)} checks, maximum absolute change in log excess {max(errors):.3g}")
    return study.table(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing table")
    args = parser.parse_args()
    path = study.OUT / "coherence.csv"
    payload = build()
    if args.write and not path.exists():
        path.write_bytes(payload)
    if path.read_bytes() != payload:
        raise ValueError("Check coherence results")


if __name__ == "__main__":
    main()
