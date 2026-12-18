"""Replay comparisons/taal-2020. No survey, production fit or random sampling."""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, product
from math import exp, inf, log, pi, sqrt, tanh
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

from . import taal_geometry
from .taal_laws import FACTOR, envelope, interpolate, log_fits, weibull, witness

HOME = Path(__file__).resolve().parents[1]/"comparisons"/"taal-2020"
SOURCE = "d313ebdcf0b302aa6b57d90025137f9dfd7d51620dbc6ceebf78491fe7559052"
PRINTED = np.array([.056797, .041502, .09042])
TARGETS = (.078, .081, .084, .100)


def readings():
    table = HOME/"levels.csv"
    if sha256(table.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Recheck the contour edition")
    df = pd.read_csv(table)
    return df.cm.to_numpy(), df.km2.to_numpy()


def tolerance(x, t, fraction=.1):
    """Necessary conditions only. Row numbers are one-based."""
    if len(x) != 7 or len(t) != 7 or not 0 <= fraction < 1:
        raise ValueError("Expected seven contours and a fractional tolerance")
    envelope(x*x, t)
    slack = log((1.+fraction)/(1.-fraction))
    u, y = np.log(x), np.log(t)
    out = {}
    for name, block in [("inner", range(4)), ("outer", range(3, 7))]:
        limits = []
        for i, j in combinations(block, 2):
            slope = (y[i]-y[j])/(x[j]-x[i])
            radius = slack/(x[j]-x[i])
            limits.append((slope-radius, slope+radius, f"{i+1}/{j+1}"))
        low, _, req = max(limits, key=lambda a: a[0])
        _, high, allowed = min(limits, key=lambda a: a[1])
        out.update({name+"_min": low, name+"_max": high,
                    name+"_required": req, name+"_allowed": allowed})
    gap, triple = max(((u[j]-u[i])/(u[k]-u[i])*(y[k]-y[i])+y[i]-y[j],
                       f"{i+1}/{j+1}/{k+1}") for i, j, k in combinations(range(7), 3))
    return dict(**out, triple=triple, gap=gap, slack=slack, necessary_tol=max(0., tanh(gap/2.)),
                exclude_exp=all(out[b+"_min"] > out[b+"_max"]+1.e-12 for b in ("inner", "outer")),
                exclude_power_weibull=gap > slack+1.e-12)


def rounding(x, t):
    rows = []
    for places in [None, 0, 1, 2, 3, 4]:
        v = np.round(x, places) if places is not None else x
        fits = [*log_fits(v, t), weibull(v, t)]
        totals = np.array([law.volume() for law in fits])
        differences = (totals-PRINTED)*[1.e6, 1.e6, 1.e5]
        rows.append(dict(precision="full" if places is None else str(places),
                         **{law.family: z for law, z in zip(fits, totals)},
                         **{law.family+"_units": d for law, d in zip(fits, differences)},
                         match=bool(np.all(abs(differences) <= 1.))))
    return pd.DataFrame(rows)


def corners(areas, t):
    shifted = areas + .005*np.array(list(product((-1., 1.), repeat=len(t))))
    v = np.array([[law.volume() for law in log_fits(np.sqrt(a), t)] for a in shifted])
    return pd.DataFrame(dict(law=["exponential", "power"], trials=len(v),
                             smallest=v.min(axis=0), largest=v.max(axis=0)))


def constraints(rows, case, a, t):
    x = np.sqrt(a)
    mid = interpolate(x, t)
    tail = FACTOR*t[-1]*(130.**2-a[-1])
    for factor in [.9, 1., 1.1]:
        low, high = envelope(a, factor*t)
        rows["bounds"].append(dict(case=case, factor=factor, low=low, high=high))
        if case == "direct45":
            for p in (1., 10.):
                curve = witness(a, factor*t, p)
                np.testing.assert_allclose([curve(s) for s in a], factor*t)
                value = FACTOR*quad(curve, 0., 130.**2, points=a)[0]
                np.testing.assert_allclose(value, (low+p*high)/(1.+p), atol=1.e-10, rtol=0.)
                rows["alternatives"].append(dict(case=case, factor=factor, power=p, km3=value))
    for goal in TARGETS:
        rows["core"].append(dict(case=case, target_km3=goal, middle_km3=mid, max_tail_km3=tail,
                                 zero_tail_cm=(goal-mid)/(FACTOR*a[0]),
                                 full_tail_cm=(goal-mid-tail)/(FACTOR*a[0])))
    if len(t) == 7:
        rows["tolerance"].append(dict(case=case, **tolerance(x, t)))


def scale_check(rows, case, x, t, lower):
    fit = weibull(x, t, lower)
    fine = weibull(x, t, lower, resolution=64)
    np.testing.assert_allclose(fit.volume(), fine.volume(), atol=1.e-7, rtol=0.)
    total = fine.volume()
    capped = fine.capped(100.)
    error = sum((fine.depth(s)/v-1.)**2 for s, v in zip(x, t))
    theta, scale, n = fine.params
    row = dict(case=case, lower_km=lower, theta_cm=theta, scale_km=scale, n=n, sse=error,
               coarse_km3=fit.volume(), km3=total, core_fraction=fine.volume(0., x[0])/total,
               capped_km3=capped, capped_area_km2=fine.crossing(100.)**2)
    for goal in TARGETS:
        if total > goal:
            cap = brentq(lambda cm: fine.capped(cm)-goal, 1.e-6, 1.e12)
            np.testing.assert_allclose(fine.capped(cap), goal, atol=1.e-8, rtol=0.)
        else:
            cap = np.nan
        row[f"cap_{round(1000*goal)}_cm"] = cap
    rows["scale"].append(row)
    return fine


def evaluate(rows, case, law, x, t):
    intervals = [(0., x[0]), (x[0], x[-1]), (x[-1], inf)]
    parts = [law.volume(a, b) for a, b in intervals]
    total = law.volume()
    capped = law.capped(100.)
    checks = [law.integrate(a, b) for a, b in intervals]
    np.testing.assert_allclose(checks+[law.integrate(cap=100.), sum(parts)],
                               parts+[capped, total], atol=1.e-7, rtol=0.)
    core, middle, tail = parts
    rows["volumes"].append(dict(case=case, law=law.family, km3=total, core_km3=core,
                                middle_km3=middle, tail_km3=tail, core_fraction=core/total,
                                tail_fraction=tail/total, capped_km3=capped))
    for s, v in zip(x, t):
        pred = law.depth(s)
        rows["predictions"].append(dict(case=case, law=law.family, x_km=s, level_cm=v,
                                        fit_cm=pred, relative_error=pred/v-1.,
                                        in_support=law.start <= s <= law.stop))


def run():
    t0, printed = readings()
    outlines, graph = taal_geometry.compare(t0, printed)
    tables = dict(map=outlines, plot=graph, directions=taal_geometry.directions(),
                  rounding=rounding(np.sqrt(printed), t0),
                  corners=corners(printed, t0))
    rows = defaultdict(list)
    for case in ["direct45", "direct40", "direct50", "omit", "bands45", "bands40", "bands50"]:
        a, t, shared = printed.copy(), t0.copy(), 3
        if case == "omit":
            a, t, shared = a[1:], t[1:], 2
        else:
            t[0] = float(case[-2:])
            if case.startswith("bands"):
                a = a.cumsum()
        constraints(rows, case, a, t)
        x = np.sqrt(a)
        exponential, power = log_fits(x, t, shared)
        lowers = [1., 2.5, 5., 7.5, 10.] if case.endswith("45") else [5.]
        fits = {v: scale_check(rows, case, x, t, v) for v in lowers}
        for law in (exponential, power, fits[5.]):
            evaluate(rows, case, law, x, t)
        u, k, v, h, join = exponential.params
        rows["segments"].append(dict(case=case, near_cm=exp(u), far_cm=exp(v), k=k, h=h, join_km=join,
                                     bracketed=x[0] <= join <= x[-1], shared_km=x[shared],
                                     near_half=log(2)/k, far_half=log(2)/h,
                                     near_radius=log(2)/k/sqrt(pi), far_radius=log(2)/h/sqrt(pi)))
        c, m = power.params
        rows["power"].append(dict(case=case, coefficient=exp(c), m=m, start_km=power.start,
                                  omitted_km2=power.start**2, intercept_cm=exp(u),
                                  add_flat_km3=FACTOR*power.start**2*exp(u),
                                  **{f"to_{z}_km3": replace(power, stop=z).volume()
                                     for z in [104, 130, 156]}))
    return {**tables, **{name: pd.DataFrame(records) for name, records in rows.items()}}


def check_or_write(tables, output, write):
    if write:
        output.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        path = output/(name+".csv")
        if write:
            table.to_csv(path, index=False, float_format="%.11g", lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path), table, rtol=2.e-7, atol=1.e-8,
                                          check_dtype=False, obj=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=HOME/"results")
    parser.add_argument("--source", type=Path, help="Optional original XML and PDF directory")
    args = parser.parse_args()
    if args.source:
        taal_geometry.verify_source(args.source, *readings())
    tables = run()
    check_or_write(tables, args.output, args.write)
    print("Wrote" if args.write else "Verified", len(tables), "tables for seven contour cases")


if __name__ == "__main__":
    main()
