"""Conditional comparison of two published Dos Herraduras bone assays.

The layer order, individual identity and dating quality are uncertain.
This is neither a pooled age nor a test of when the eruption occurred.
"""
import argparse
from math import erfc, isfinite, sqrt
from pathlib import Path

import numpy as np

from benchmarks import andes_reclus_ages as ages
from benchmarks import andes_reclus_del_carlo as dc


SRC = ages.SRC / "herraduras"
OUT = ages.OUT.parent / "herraduras"
PLAN = ages.SRC / "DH-CHECK.md"
DIGEST = "e59c05bf0afc80ea0cfe4957c53b32c104ff160d0ba97bc4e6d67168d26c4d77"
FILES = ("differences.csv", "calibrations.csv", "resolution.csv")


def inputs():
    if ages.digest(PLAN) != DIGEST:
        raise ValueError("Dos Herraduras plan changed")
    published = dc.read_csv(SRC / "assays.csv")
    a, b = tuple(ages.Sample(r["id"], int(r["years_BP"]), int(r["sigma"]), "", "bone")
                 for r in published)
    if ((a.key, b.key) != ("AA-12574", "LP-421") or published[0]["alias"] != "A-7233"
            or published[1]["object"] != "Mylodon rib"
            or not int(published[0]["from_cm"]) <= int(published[1]["from_cm"])
            == int(published[1]["to_cm"]) <= int(published[0]["to_cm"])):
        raise ValueError("Check the 1996 and 1997 tables and depths")
    existing, curves, _ = ages.load()
    old, = (s for s in existing if s.key == "DH-within")
    if (old.age, old.sd, old.direction) != (a.age, a.sd, ""):
        raise ValueError("Changed S11 association")
    return (a, b), curves[0]


def difference(a, b, rho):
    """Absolute contrast under a common-mean null and a specified correlation."""
    if not isfinite(rho) or abs(rho) > 1:
        raise ValueError("Inadmissible correlation")
    delta = abs(a.age-b.age)
    # Stable near +1. Endpoints are attainable for perfectly correlated errors.
    variance = (a.sd-b.sd)**2 + 2*(1-rho)*a.sd*b.sd
    if delta == 0 or variance == 0:
        raise ValueError("Nonzero difference and dispersion required")
    sd = sqrt(variance)
    z = delta/sd
    return dict(correlation=rho, difference_yr=delta, sd_yr=round(sd, 6), z=round(z, 7),
                gaussian_two_sided=f"{erfc(z/sqrt(2)):.9g}",
                variance_only_upper=f"{min(1., variance/delta**2):.9g}",
                offset_to_two_sd_yr=round(max(0., delta-2*sd), 6))


def normalizer(curve, sample, order):
    """Integrate on native interpolation segments. No age ordering imposed."""
    x, w = np.polynomial.legendre.leggauss(order)
    i = np.flatnonzero(curve.t[:-1] < ages.LIMIT)
    width = np.minimum(curve.t[i+1], ages.LIMIT) - curve.t[i]
    fraction = width[:, None] * (1+x) / (2*np.diff(curve.t)[i, None])

    def interp(z):
        return z[i, None]*(1-fraction) + z[i+1, None]*fraction

    mean, error = interp(curve.mean), np.hypot(sample.sd, interp(curve.sigma))
    likelihood = np.exp(-.5*((mean-sample.age)/error)**2) / (np.sqrt(2*np.pi)*error)
    return float(np.sum(likelihood*w*width[:, None])/2)


def separately(samples, entry, directory):
    curve = ages.curve(directory/entry["filename"], entry)
    annual, fine = ages.grid(curve, 1.), ages.grid(curve, .25)
    retained, diagnostics = [], []
    for sample in samples:
        p, q = annual(sample), fine(sample)
        row, _ = ages.summary("SHCal20", sample, p)
        check = ages.resolution("SHCal20", sample, p, q)
        # Independent segment quadrature without an age-ordering hypothesis.
        a = normalizer(curve, sample, 12)
        b = normalizer(curve, sample, 24)
        if abs(a/b-1.) > 1e-11:
            raise ArithmeticError("Recheck normalisation")
        check["annual_vs_GL24"] = round(abs(p.normalizer/b-1.), 12)
        check["quarterly_vs_GL24"] = round(abs(q.normalizer/b-1.), 12)
        retained.append(row)
        diagnostics.append(check)
    replay, = (r for r in dc.read_csv(ages.OUT/"ages.csv")
               if r["key"] == "DH-within" and r["curve"] == "SHCal20")
    if any(str(v) != replay[k] for k, v in retained[0].items() if k not in ("key", "role")):
        raise ValueError("Earlier calibration disagrees")
    return retained, diagnostics


def manifest():
    files = (PLAN, SRC/"assays.csv", SRC/"documents.csv", ages.SRC/"age-curves.csv",
             ages.SRC/"age-contacts.csv", ages.OUT/"ages.csv", *(OUT/f for f in FILES))
    return {str(f.relative_to(ages.ROOT)): ages.digest(f) for f in files}


def run(*, directory=None, write=False):
    if write and directory is None:
        raise ValueError("Use original SHCal20 for calibration")
    samples, curve = inputs()
    rows = [[difference(*samples, rho) for rho in (-1, 0, 1)]]
    if directory is not None:
        rows.extend(separately(samples, curve, directory))
    for name, table in zip(FILES[:len(rows)], rows, strict=True):
        payload = dc.tab(table)
        if write:
            (OUT/name).write_bytes(payload)
        elif (OUT/name).read_bytes() != payload:
            raise ValueError(f"Changed Dos Herraduras result {name}")
    receipt = dc.json_bytes(manifest())
    if write:
        (OUT/"files.json").write_bytes(receipt)
    elif (OUT/"files.json").read_bytes() != receipt:
        raise ValueError("Changed calibration inputs or outputs")
    return rows[0]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, help="Local directory containing r1-shcal20.14c")
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
    print("Checked Dos Herraduras contrast and calibration identities.")
