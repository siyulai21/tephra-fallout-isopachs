"""Test the Layer 5 transects against the earlier thickness map without using distance to assign depths."""
import argparse

import numpy as np
from scipy.optimize import least_squares

from benchmarks.cotopaxi import (DIAMETER, EARTH, HERE, SUMMIT, csv_bytes, marks, position,
                                  read_csv, register, similarity)


def compare():
    original = read_csv(HERE/"marks.csv")
    earlier = marks(original, 5)
    depths = {r["figure_id"]: int(r["cm"]) for r in original if r["layer"] == "5"}
    diagram = read_csv(HERE/"transect-marks.csv")
    points = [complex(float(r["x_px"]), float(r["y_px"])) for r in diagram]
    controls = {r["control"]: p for r, p in zip(diagram, points, strict=True) if r["control"]}
    checks = register(controls, earlier)
    if len(checks) != 15 or not all(r["unique"] for r in checks):
        raise ValueError("Unstable control match")
    scale, offset = similarity(list(controls.values()), [earlier[k] for k in controls])
    terrain = next(r for r in read_csv(HERE/"terrain.csv") if r["layer"] == "5" and r["terrain"] == "Skadi")
    # Register the coloured points as a separate set, including possible new marks.
    rows, used = [], set(controls)
    for i, (r, p) in enumerate(zip(diagram, points, strict=True)):
        if r["control"]:
            continue
        q = scale*p + offset
        (gap, key), (alternative, _) = sorted((abs(z-q), k) for k, z in earlier.items())[:2]
        if alternative < DIAMETER or (gap < DIAMETER and key in used):
            raise ValueError("Ambiguous reuse of an earlier mark")
        matched = key if gap < DIAMETER else ""
        if matched:
            used.add(matched)
        lon, lat = position(5, q, terrain)
        rows.append(dict(mark=i+1, axis={"red": "DW", "white": "XW", "black": ""}[r["symbol"]],
                         earlier_id=matched, nearest_pt=f"{gap:.3f}", second_pt=f"{alternative:.3f}",
                         longitude=f"{lon:.5f}", latitude=f"{lat:.5f}"))
    if used != set(earlier):
        raise ValueError("Unmatched 2011 section")
    table = read_csv(HERE/"transects.csv")
    for axis in ("DW", "XW"):
        group = [r for r in rows if r["axis"] == axis]
        reference = [r for r in table if r["axis"] == axis]
        remaining = {int(t["cm"]): float(t["km"]) for t in reference}
        if len(remaining) != len(group) or len(group) != len(reference):
            raise ValueError("Check transect membership and depth uniqueness")
        for r in group:
            if r["earlier_id"]:
                cm = depths[r["earlier_id"]]
                r.update(cm=cm, table_km=remaining.pop(cm))
        (extra,) = [r for r in group if not r["earlier_id"]]
        ((cm, km),) = remaining.items()
        extra.update(cm=cm, table_km=km)
    # Estimate a common source only from the ten older station matches.
    # The residuals for the two remaining coloured marks are predictions.
    coloured = [r for r in rows if r["axis"]]
    lon, lat, km = np.array([[float(r[k]) for r in coloured] for k in ("longitude", "latitude", "table_km")])
    known = np.array([bool(r["earlier_id"]) for r in coloured])

    def errors(origin):
        return EARTH.inv(*[np.full_like(km, v) for v in origin], lon, lat)[2]/1000-km

    def estimate(mask):
        fit = least_squares(lambda o: errors(o)[mask], SUMMIT)
        if not fit.success:
            raise ValueError("Distance fit failed")
        return fit.x

    source = estimate(known)
    for i, r in enumerate(coloured):
        omit = estimate(known & (np.arange(len(known)) != i)) if known[i] else source
        r.update(summit_km=f"{km[i]+errors(SUMMIT)[i]:.3f}", fitted_km=f"{km[i]+errors(source)[i]:.3f}",
                 withheld_minus_table_km=f"{errors(omit)[i]:.3f}")
    return rows, checks, source


def encode(rows):
    return csv_bytes(list(dict.fromkeys(k for r in rows for k in r)), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing comparison only")
    rows, controls, origin = compare()
    file = HERE/"transect-check.csv"
    if parser.parse_args().write and not file.exists():
        file.write_bytes(encode(rows))
    if file.read_bytes() != encode(rows):
        raise ValueError("Review transect links and distances")
    print("Largest control error (pt)", max(float(r["residual_pt"]) for r in controls))
    print("Inferred source longitude and latitude", *origin, "offset (m)", EARTH.inv(*SUMMIT, *origin)[2])
