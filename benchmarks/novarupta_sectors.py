"""Post hoc check on spatial clustering of the ash samples. See SECTORS.md."""
import argparse
from dataclasses import replace
from math import exp, log

import numpy as np

from benchmarks import novarupta_triplet as study

ALTERNATE = {"S33": 19., "S11": 2.3, "S106": 17.}
ORIENTATIONS = {"local": None, "quadrant": 0., "rotated": 45.}


def exclusions(stations, origin):
    def sector(s):
        return int(((s.az - origin) % 360) // 90)

    index = {s.name: s for s in stations}
    for held, omit in study.folds(stations, 2.):
        if held == study.GAP or index[held[0]].minimum:
            continue
        if origin is not None:
            omit.update(s.name for s in stations if sector(s) == sector(index[held[0]]))
            for pair in study.ALIASES:
                if omit & pair:
                    omit.update(pair)
        yield held, omit


def run(order, degree):
    rows = []
    for source in ("3a", "4"):
        sites = study.sites()
        if source == "4":
            sites = tuple(replace(s, km=ALTERNATE.get(s.name, s.km)) for s in sites)
        laws = {rho: study.prior(sites, rho, 8., order, degree) for rho in study.COUPLINGS}
        for region, origin in ORIENTATIONS.items():
            for held, omit in exclusions(sites, origin):
                paired = study.training(sites, omit, "main", "paired")
                layers = study.training(sites, omit, "main", "layers")
                e = {k: v for k, v in layers.items() if k not in paired and k % 4 == 2}
                h = {k: v for k, v in layers.items() if k not in paired and k % 4 == 3}
                training = dict(paired=paired, add_E=paired | e, add_H=paired | h, layers=layers)
                for k, group, cm in study.targets(sites, held):
                    for rho, model in laws.items():
                        row = dict(ranges=source, exclusion=region, site=held[0], group=group, rho=rho,
                                   excluded=" ".join(sorted(omit)), E_train=len(e), H_train=len(h), observed=cm)
                        for method, obs in training.items():
                            row[method] = exp(model.project(obs, [k])[0][0])
                        row.update(constant="", same="")
                        if group != "measured":
                            subset = e if group == "E" else h
                            row["constant"] = exp(model.mean[k])
                            # Without training cases the predictor is the prior mean on log scale.
                            row["same"] = exp(model.project(subset, [k])[0][0]) if subset else row["constant"]
                        rows.append(row)
    return rows


def build():
    low, high = run(40, 20), run(80, 40)
    ref = {(p["site"], p["group"], float(p["rho"]), p["method"]): float(p["predicted_cm"])
           for p in study.survey.read_csv(study.OUT / "forecasts.csv")
           if p["setting"] == "main" and p["method"] in {"paired", "layers"}
           and p["group"] in {"measured", "E", "H"}}
    diff = []
    seen = set()
    for a, b in zip(low, high, strict=True):
        key = b["site"], b["group"], b["rho"]
        seen.add((b["ranges"], b["exclusion"], *key))
        for m in ("paired", "add_E", "add_H", "layers", "same"):
            if b[m]:
                diff.append(abs(log(a[m] / b[m])))
            if b["ranges"] == "3a" and b["exclusion"] == "local" and m in ("paired", "layers"):
                if not np.isclose(b[m], ref.pop((*key, m)), atol=1e-7, rtol=0):
                    raise ValueError("Common comparison changed")
    if ref or len(seen) != len(high) or len(high) != 2 * 3 * 26 * 4 or max(diff) > .001:
        raise ValueError("Check sector coverage and convergence")
    print(f"{len(high)} contrasts, maximum absolute log change {max(diff):.3g}")
    return study.table(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create the missing comparison")
    args = parser.parse_args()
    path = study.OUT / "sectors.csv"
    payload = build()
    if args.write and not path.exists():
        path.write_bytes(payload)
    if path.read_bytes() != payload:
        raise ValueError("Check sector forecasts")


if __name__ == "__main__":
    main()
