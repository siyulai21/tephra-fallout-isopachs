"""Recover the northwest Tambora bed comparison and check the 22 conditional fits."""

import argparse
import csv
from decimal import Decimal
from itertools import combinations
import math

from pyproj import Geod

from .tambora_archive import digest, encode
from .wrapped_angular import tambora_numeric as numeric
from .wrapped_angular.tambora_trenches import AUDIT, DESIGN, READINGS, design

BEDS = "0f4ddcbe35877b50d9c2fa928d722f6d3c512d16ccc6db948bd0731b093ffd84"
OUTPUTS = {
    "fits.csv": "68662368ebcdc3c8bda3fbb6f4d72b38c272993d3e53e292d2f9246eb2f013e4",
    "minima.csv": "93e53ad4a41109bb2201ca5030f12228e65f98c27de8e470ba0cf12efcd24de3",
    "joint.csv": "a2f1e0825ecb8975f039b1d611e000132ee8ca58d23016d5ac6eb1064b1d51d9",
}


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def intervals():
    """Printed road depths share contacts. Square bed thicknesses are direct entries."""
    path = AUDIT / "beds.csv"
    if digest(path) != BEDS:
        raise ValueError("Check the transcribed contacts and units")
    log = records(path)
    road, square = log[:4], log[4:]
    if any(a["top_m"] != b["base_m"] for a, b in zip(road, road[1:])):
        raise ValueError("Discontinuous gully column")
    depths = [Decimal(road[0]["base_m"]), *(Decimal(r["top_m"]) for r in road)]
    g = [int(100 * (a - b)) for a, b in zip(depths, depths[1:])]
    t = [int(r["reported_cm"]) for r in square]
    if READINGS != {
        "gully": sum(g[1:]), "gully-all": sum(g), "gully-pumices": g[1] + g[3],
        "square": sum(t), "square-upper": sum(t[1:]), "square-pumice": t[1],
    }:
        raise ValueError("Fit threshold inconsistent with local beds")
    return g, t


def blocks(gully, square):
    """All ordered intervals. Each has two road depths and j-i direct readings."""
    if len(square) != len(gully):
        raise ValueError("Compare aligned beds only")
    for i, j in combinations(range(len(square) + 1), 2):
        left, right = sum(gully[i:j]), sum(square[i:j])
        yield dict(gully_units="+".join(f"F-{k+1}" for k in range(i, j)),
                   local_units="+".join("FED"[i:j]), gully_cm=left, square_cm=right,
                   difference_cm=left - right, rounding_budget_cm=(2 + j - i) / 2,
                   required_cm=abs(left - right) / (2 + j - i))


def pit_geometry():
    """Geria (2015), p. 74. Rotate both longitudes by the same angle."""
    # Difference in longitude = 54.7 - 54.4 arcsec. Both latitudes are south.
    def lat(seconds):
        return -(8 + 10 / 60 + seconds / 3600)

    azimuth, _, metres = Geod(ellps="WGS84").inv(0, lat(22.3), 0.3 / 3600, lat(23.1))
    # Both WGS84 principal radii are < 6400 km. Bound the length of a straight
    # path in (latitude, longitude) from each printed centre to any point in its bin.
    radius = 6_400_000 * math.sqrt(2) * math.radians(0.05 / 3600)
    return azimuth, metres, metres - 2 * radius, metres + 2 * radius


def offsets():
    """Conditional only. Haribuana (2013), p. 128 gives two offsets on a 5 m grid."""
    anchors = [(13, 4, 60, 15), (21, 6, 100, 25)]
    origins = {(east - 5*t, south - 5*s) for t, s, east, south in anchors}
    if len(origins) != 1:
        raise ValueError("Inconsistent grid")
    east, south = origins.pop()
    return 5*7 + east, 5 + south


def backgrounds():
    """Use the published binary coordinates, even if local projection versions differ."""
    root = AUDIT.parent / "legacy"
    with (root / "numeric.csv").open(newline="", encoding="utf-8") as stream:
        points = numeric.table(stream)
    rows = records(root / "conditions.csv")
    recovered = numeric.recover(rows, points)
    controls = {}
    for row in records(root / "surveys.csv"):
        name = row["survey"]
        if name not in {"factorial-00", "factorial-15"}:
            continue
        if recovered[name] != row["evidence"]:
            raise ValueError("Legacy evidence differs")
        controls[name] = [points[numeric.key(r)] for r in rows
                          if r["survey"] == name and r["included"] == "True"]
    return controls


def check_inputs(rows):
    base = backgrounds()
    for r, (background, scope, position, point) in zip(rows, design(), strict=True):
        if (r["background"], r["scope"], r["position"]) != (background, scope, position):
            raise ValueError("Mismatched scenario")
        selected = base[background].copy()
        if point is None:
            if any(r[k] for k in ("minimum_cm", "lon", "lat", "x_km", "y_km", "ln_cm")):
                raise ValueError("Unexpected intervention")
        else:
            xy = float(r["x_km"]), float(r["y_km"])
            ll = float(r["lon"]), float(r["lat"])
            value = float(r["ln_cm"])
            if not (math.dist(ll, point) <= 1e-10 and math.dist(xy, numeric.project(*ll)) <= 1e-9
                    and int(r["minimum_cm"]) == READINGS[scope]
                    and abs(value - math.log(READINGS[scope])) <= 2e-15):
                raise ValueError("Changed position or minimum")
            selected.append((*xy, value))
        if len(selected) != int(r["n"]) or numeric.fingerprint(selected) != r["evidence"]:
            raise ValueError("Changed numeric evidence")
        if r["passed"] != "True" or r["posterior_checks"] != "True":
            raise ValueError("Unresolved fit diagnostics")
        refinement = abs(previous(r) / float(r["volume_km3"]) - 1)
        if not (refinement <= .01 and abs(refinement - float(r["refinement"])) < 1e-12
                and float(r["vent_cm"]) > 0 and float(r["volume_km3"]) > 0):
            raise ValueError("Check reported precision")


def previous(row):
    bearings = int(row["final_bearings"])
    if bearings == 144 and row["volume_km3"] == row["standard_km3"]:
        return float(row["coarse_km3"])
    if bearings == 288:
        return float(row["standard_km3"])
    raise ValueError("Unexpected integration rule")


def change(value, reference):
    return 100 * (float(value) / float(reference) - 1)


def contrasts(rows):
    lookup = {(r["background"], r["scope"], r["position"]): r for r in rows}
    for r in rows:
        bg, scope, position = r["background"], r["scope"], r["position"]
        if scope == "omit":
            continue
        comparisons = [("inclusion", lookup[bg, "omit", ""])]
        if position != "centre":
            comparisons.append(("displacement", lookup[bg, scope, "centre"]))
        elif "-" in scope:
            comparisons.append(("scope", lookup[bg, scope.split("-")[0], "centre"]))
        for test, ref in comparisons:
            volume = change(r["volume_km3"], ref["volume_km3"])
            prior = change(previous(r), previous(ref))
            vent = change(r["vent_cm"], ref["vent_cm"])
            yield dict(background=bg, scope=scope, position=position, test=test,
                       reference=ref["scope"], vent_pct=f"{vent:.6f}", volume_pct=f"{volume:.6f}",
                       previous_pct=f"{prior:.6f}", vent_over_10=abs(vent) > 10,
                       volume_over_10=abs(volume) > 10,
                       stable=(volume > 0) == (prior > 0) and (volume < 0) == (prior < 0)
                       and (abs(volume) > 10) == (abs(prior) > 10))


def check_minima(fits):
    """Check reported ranks and brackets without fitting a posterior."""
    centre = [row for row in fits if row["position"] == "centre"]
    for fit, m, j in zip(centre, records(AUDIT / "minima.csv"), records(AUDIT / "joint.csv"), strict=True):
        if any(fit[k] != m[k] or m[k] != j[k] for k in ("background", "scope", "minimum_cm")):
            raise ValueError("Changed location-only comparison")
        p, rank = float(m["exceedance"]), float(m["rank"])
        gap = max(p / 2 - rank, rank - (1 - p / 2))
        event = float(j["event_vent_cm"])
        if not (0 < p <= 1 and 0 <= rank <= 1 and abs(gap - float(m["outside_by"])) < 1e-10
                and m["excluded"] == str(gap > 1e-4)
                and float(m["lower_cm"]) - .001 <= event <= float(m["upper_cm"]) + .001
                and abs(change(event, m["location_vent_cm"]) - float(j["event_pct"])) < 1e-8
                and m["point_vent_cm"] == fit["vent_cm"]
                and abs(change(j["conditional_point_cm"], fit["vent_cm"])) <= .1
                and 0 <= float(j["order_error"]) <= 1e-7):
            raise ValueError("Check exceedance diagnostic")


def verify(write=False):
    if digest(AUDIT / "PLAN.md") != DESIGN:
        raise ValueError("Changed study design")
    g, t = intervals()
    checks = list(blocks(g[:3], t))
    azimuth, metres, lo, hi = pit_geometry()
    print(f"Joint allowance {max(r['required_cm'] for r in checks)} cm. "
          f"Pit displacement {metres:.3f} m at {azimuth:.2f}°, "
          f"enclosed by [{math.floor(lo*100)/100}, {math.ceil(hi*100)/100}] m. "
          f"Conditional T7S1 offset {offsets()} m east, south.")
    for filename, expected in OUTPUTS.items():
        if digest(AUDIT / filename) != expected:
            raise ValueError(f"Unreviewed model output in {filename}")
    fits = records(AUDIT / "fits.csv")
    check_inputs(fits)
    check_minima(fits)
    effects = list(contrasts(fits))
    for name, rows in (("contacts.csv", checks), ("contrasts.csv", effects)):
        path = AUDIT / name
        if write:
            path.write_bytes(encode(rows))
        elif path.read_bytes() != encode(rows):
            raise ValueError(f"Changed comparison in {name}")
    print(f"Verified {len(fits)} inputs and {len(effects)} paired contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify(parser.parse_args().write)
