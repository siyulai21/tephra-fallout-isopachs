"""Independent integer interval check of P5 minimum-width brackets.

This module reads only the source table, printed projected station coordinates
and the proposed brackets. It uses no circle intersection or sweep code.
Lengths in the certificate are tenths of a millimetre. Integer squaring uses
64-bit products after an explicit size guard. Boxes are closed and cover the
continuous plane, without reducing it to sampled grid points.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_FLOOR
from io import StringIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/pelee-p5-a/table-s1.csv"
AUDIT = ROOT / "data/audits/pelee-p5-a"
RECEIPTS = AUDIT / "range-box-check.csv"
UNIT = 10000
PAD = 8  # 0.8 mm covers radial error from two nearest-mm coordinate roundings.
WITNESS_PAD = 1  # each witness axis rounded to 1e-5 m then to 1e-4 m


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def scaled(text):
    return int((Decimal(text)*UNIT).to_integral_value())


def safe(xy, r, dz, w):
    if w < 0 or r.min() < 0:
        raise ValueError("Expected positive widths and ranges")
    # All comparisons are relative. This ensures the difference on a given
    # axis cannot exceed 9e8, with squared 3-vectors below the int64 limit.
    if (int(np.abs(xy).max()) > 300_000_000 or int(np.abs(dz).max()) > 300_000_000 or
            int(r.max())+int(w) > 300_000_000):
        raise ValueError("Out of integer certificate domain")


def prove_empty(xy, r, dz, w, budget=2_000_000):
    """Return the number of tested boxes and any still unresolved."""
    safe(xy, r, dz, w)
    lower2 = np.maximum(0, r-w)**2
    upper2 = (r+w)**2
    first = np.max(xy-(r+w)[:, None], axis=0)
    last = np.min(xy+(r+w)[:, None], axis=0)
    if np.any(first > last):
        return 0, 0
    a, b = first[None, :], last[None, :]
    visits = 0
    unresolved = 0
    while len(a):
        if visits+len(a) > budget or len(a) > 50000:
            return visits, unresolved+len(a)
        visits += len(a)
        lo = a[:, None, :]-xy
        hi = b[:, None, :]-xy
        near = np.maximum(0, np.maximum(lo, -hi))
        far = np.maximum(abs(lo), abs(hi))
        near2 = (near*near).sum(axis=2)+dz**2
        far2 = (far*far).sum(axis=2)+dz**2
        eligible = np.all((near2 <= upper2) & (far2 >= lower2), axis=1)
        if not eligible.any():
            break
        axis = np.argmax(b-a, axis=1)
        widths = np.max(b-a, axis=1)
        unresolved += int(np.sum(eligible & (widths <= 1)))
        split = eligible & (widths > 1)
        a, b, axis = a[split], b[split], axis[split]
        j = np.arange(len(a))
        middle = (a[j, axis]+b[j, axis])//2
        a1, b0 = a.copy(), b.copy()
        b0[j, axis], a1[j, axis] = middle, middle
        a, b = np.vstack((a, a1)), np.vstack((b0, b))
    return visits, unresolved


def check_upper(xy, r, dz, w, witness):
    safe(xy, r, dz, w)
    if np.abs(witness).max() > 600_000_000:
        return False
    d2 = ((xy-witness)**2).sum(axis=1)+dz**2
    return bool(np.all((d2 >= np.maximum(0, r-w)**2) & (d2 <= (r+w)**2)))


def check_all():
    sites = read(SOURCE)
    points = {(r["plate"], r["reading"], r["site"]):
              tuple(scaled(r[k]) for k in ("e_32620", "n_32620"))
              for r in read(AUDIT / "range-positions.csv") if r["scope"] == "range"}
    for record in read(AUDIT / "range-minima.csv"):
        key = {k: record[k] for k in ("plate", "reading", "geometry", "omitted")}
        keep = [s for s in sites if s["site"] != key["omitted"]]
        xy = np.array([points[key["plate"], key["reading"], s["site"]] for s in keep], np.int64)
        origin = xy[0].copy()
        xy -= origin
        r = np.array([scaled(s["distance_km"])*1000 for s in keep], np.int64)
        dz = np.array([1400*UNIT-scaled(s["altitude_m"]) for s in keep], np.int64)
        if key["geometry"] == "horizontal":
            dz[:] = 0

        # If no box survives w on the rounded coordinates, w-PAD is impossible
        # on the original centres by the reverse triangle inequality.
        lower = Decimal(record["lower_m"])*UNIT
        probe = max(0, int(lower.to_integral_value(rounding=ROUND_FLOOR))-10)
        visits, unknown = prove_empty(xy, r, dz, probe)
        upper = scaled(record["upper_m"])+PAD+WITNESS_PAD+1
        point = np.array([scaled(record[f"witness_{k}_m"]) for k in ("e", "n")], np.int64)-origin
        success = check_upper(xy, r, dz, upper, point)
        # A true retained witness has at most PAD further radial error when
        # translated back from the mm-rounded station coordinates.
        limit = upper+PAD
        lower_valid = not unknown and probe >= PAD
        yield dict(**key, tested_boxes=visits, unresolved=unknown,
                   lower_m=f"{(probe-PAD)/UNIT:.4f}" if lower_valid else "",
                   upper_m=f"{limit/UNIT:.4f}" if success else "",
                   gap_m=f"{(limit-probe+PAD)/UNIT:.4f}" if lower_valid and success else "")


def run(verify=False):
    rows = list(check_all())
    out = StringIO()
    csvfile = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    csvfile.writeheader()
    csvfile.writerows(rows)
    payload = out.getvalue().encode("utf-8")
    if verify:
        if payload != RECEIPTS.read_bytes():
            raise ValueError("Interval certificate changed")
    else:
        RECEIPTS.write_bytes(payload)
    valid = [float(r["gap_m"]) for r in rows if r["gap_m"]]
    print(f"{len(valid)} of {len(rows)} bounds certified, worst gap {max(valid, default=None)} m")
    if len(valid) != 78 or max(valid) > .01:
        raise ValueError("Incomplete independent certificate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
