"""Check whether printed May 18 thicknesses and loadings support a common density.

The intervals below concern arithmetic and rounding. They are not estimates of
observational errors and they never replace a field reading or enter a fit.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path

from benchmarks import helens_reinspection as h
from benchmarks.european_airfall import json_bytes, read_csv

SOURCE = h.SOURCE / "loading"
AUDIT = h.AUDIT / "loading"
HALF = Q(".05")      # last printed unit is .1 in both kg/m² columns
FIXED = Q(".45")     # g/cm³ in header
REFERENCE = Q(".11")  # Missoula, PP 1250 p. 584


def printed(x):
    return f"{float(x):.8f}"


def conversion(t, f, v, d, mode):
    """Return inferred thickness and coefficient intervals, in mm and g/cm³.

    The indirect modes discard the MM reading entirely. They allow any
    thickness consistent with the printed fixed-density load and rounding.
    """
    if mode == "printed_mm":
        low, high = t, t
    else:
        low, high = max(0, f-HALF)/FIXED, (f+HALF)/FIXED
    if mode == "truncate_variable":
        vl, vh = v, v + 2*HALF
    elif mode == "loose_variable":
        vl, vh = max(0, v-2*HALF), v + 2*HALF
    elif mode in {"printed_mm", "rounded_loads"}:
        vl, vh = max(0, v-HALF), v + HALF
    else:
        raise ValueError(mode)
    lo = max(d-HALF, vl/high)
    hi = min(d+HALF, vh/low) if low else d+HALF
    return low, high, lo, hi


def summary(key, mode, rows):
    """Intersection across sites, allowing a separate unknown thickness at each."""
    group, d = key
    strongest_low = max(rows, key=lambda r: r[3])
    strongest_high = min(rows, key=lambda r: r[4])
    lo, hi = strongest_low[3], strongest_high[4]
    out = sum(not (r[3] <= d <= r[4]) for r in rows)
    failed = sum(r[3] > r[4] for r in rows)
    # The least symmetric allowance e on all variable loads follows from
    # (v_i-e)/high_i <= (v_j+e)/low_j, plus the printed density interval.
    allowance = ""
    if mode in {"printed_mm", "rounded_loads"}:
        eps = max((a[5]*b[1] - b[5]*a[2]) / (a[2]+b[1]) for a, b in product(rows, repeat=2))
        eps = max(eps, max(max(0, r[5]-(d+HALF)*r[2], (d-HALF)*r[1]-r[5]) for r in rows))
        if (eps <= HALF) != (lo <= hi):
            raise ValueError("Coefficient and load-allowance checks disagree")
        allowance = printed(eps)
    return dict(group=group, density_as_printed=round(float(d), 1), mode=mode, count=len(rows),
                nominal_conflicts=out, row_conflicts=failed, common_possible=lo <= hi,
                largest_lower=printed(lo), lower_site=strongest_low[0],
                smallest_upper=printed(hi), upper_site=strongest_high[0],
                necessary_halfwidth_kg_m2=allowance)


def classify(r):
    if r["source_class"] == "ZERO":
        return "unverified_control"
    if not r["source_mm"]:
        return "no_thickness"
    if not Q(r["source_mm"]):
        return "transect_zero"
    if not r["density_g_cm3"]:
        return "no_density"
    return "tested"


def checks(rows):
    marks, groups = [], defaultdict(list)
    fields = ("source_mm", "density_g_cm3", "variable_kg_m2", "fixed_kg_m2")
    for r in rows:
        status = classify(r)
        group = "WH_UNKNOWN" if r["site"] == "WH_UNKNOWN" else r["source_class"]
        record = dict(id=r["id"], source_line=r["source_line"], group=group, status=status,
                      **{k: r[k] for k in fields}, exact_mm_lo="", exact_mm_hi="",
                      inferred_mm_lo="", inferred_mm_hi="", loads_lo="", loads_hi="",
                      fits_nominal="", fits_missoula="", fits_missoula_rounded="")
        marks.append(record)
        if status != "tested":
            continue
        t, d, v, f = [Q(r[k]) for k in fields]
        if min(t, d) <= 0 or min(v, f) < 0 or abs(t*FIXED - f) > HALF:
            raise ValueError(f"Check fixed-density calculation at {r['id']}")
        for mode in ("printed_mm", "rounded_loads", "truncate_variable", "loose_variable"):
            low, high, lo, hi = conversion(t, f, v, d, mode)
            groups[group, d, mode].append((r["id"], low, high, lo, hi, v))
            if mode == "printed_mm":
                record.update(exact_mm_lo=printed(lo), exact_mm_hi=printed(hi))
            if mode == "rounded_loads":
                record.update(inferred_mm_lo=printed(low), inferred_mm_hi=printed(high),
                              loads_lo=printed(lo), loads_hi=printed(hi), fits_nominal=lo <= d <= hi)
                if group == "TB":
                    record.update(fits_missoula=lo <= REFERENCE <= hi,
                                  fits_missoula_rounded=max(lo, REFERENCE-HALF/10) <= min(hi, REFERENCE+HALF/10))
    return marks, [summary((g, d), mode, group) for (g, d, mode), group in groups.items()]


def build():
    _, rows = h.original.survey()
    marks, groups = checks(rows)
    parent = h.indexed(read_csv(h.AUDIT / "localities.csv"), "id")
    for row in marks:
        if any(str(row[k]) != parent[row["id"]][k] for k in (
                "source_line", "source_mm", "density_g_cm3", "variable_kg_m2", "fixed_kg_m2")):
            raise ValueError(f"Check the principal audit at {row['id']}")
    commission, = read_csv(SOURCE / "commission.csv")
    volume = Q(commission["volume_times_million_m3"]) * 10**6
    density = Q(commission["density_kg_m3"])
    if commission["tephra_accumulation"] != "thickness file" or density != 1000 * FIXED:
        raise ValueError("Unexpected metadata for the May 18 survey")
    sources = [h.original.FOLDER / h.original.FIELD, h.original.FOLDER / "USGS-OFR-80-1078.pdf",
               h.SOURCE / "pp1250-p583.png", h.SOURCE / "pp1250-p584.png",
               SOURCE / "pp1250-p582.png", SOURCE / "commission.csv"]
    receipt = dict(counts=dict(Counter(row["status"] for row in marks)),
                   if_commission_values_share_a_target_kg=int(volume*density),
                   source_sha256={str(p.relative_to(h.ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources})
    return {"sites.csv": h.table(marks), "coefficients.csv": h.table(groups),
            "provenance.json": json_bytes(receipt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--commission", type=Path, help="Optional full archived HTML for the source hash check")
    args = parser.parse_args()
    if args.commission:
        info, = read_csv(SOURCE / "commission.csv")
        data = args.commission.read_bytes()
        if len(data) != int(info["bytes"]) or sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("Wrong edition of the IAVCEI table")
    for name, payload in build().items():
        path = AUDIT / name
        if args.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"Loading check differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


if __name__ == "__main__":
    main()
