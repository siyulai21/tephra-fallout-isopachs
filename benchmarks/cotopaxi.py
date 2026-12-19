"""Verify the 43 readings and their tentative ties to the two Cotopaxi outcrop maps."""
import argparse
from math import hypot
from pathlib import Path

import numpy as np
from pyproj import Geod

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

HERE = ROOT / "data/audits/cotopaxi"
SUMMIT = (-78.436, -.677)
EARTH = Geod(ellps="WGS84")
DIAMETER = 3.526  # pt, median of filled circle bounds
# Left, top, width, height (page points), pixel columns. Coordinates increase downward.
BOX = {3: (178.567642, 570.258667, 181.469116, 143.669266, 378),
       5: (362.874664, 569.712769, 180.989075, 143.789261, 377)}


def position(layer, point, fit):
    left, top, width, height, count = BOX[layer]
    x, y = point.real, point.imag
    i = float(fit["i"]) + ((x-left)*count/width - .5)*float(fit["sx"])
    j = float(fit["j"]) + ((y-top)*300/height - .5)*float(fit["sy"])
    return -79+i/1200, -j/1200


def similarity(x, y):
    x, y = np.asarray(x), np.asarray(y)
    scale = np.vdot(x-x.mean(), y-y.mean()) / np.vdot(x-x.mean(), x-x.mean())
    return scale, y.mean() - x.mean()*scale


def register(a, b):
    """Direct similarity only, refitting on the other named pairs for every prediction."""
    matches = []
    common = sorted(a.keys() & b.keys())
    for key in common:
        other = [k for k in common if k != key]
        x, y = (np.array([points[k] for k in other]) for points in (a, b))
        scale, offset = similarity(x, y)
        prediction = a[key]*scale + offset
        residual = abs(prediction-b[key])
        competitor = min(abs(prediction-z) for k, z in b.items() if k != key)
        reverse = min(abs((b[key]-offset)/scale-z) for k, z in a.items() if k != key)
        matches.append(dict(id=key, residual_pt=f"{residual:.4f}", next_pt=f"{competitor:.4f}",
                            reverse_next_pt=f"{reverse:.4f}",
                            unique=bool(residual < DIAMETER < min(competitor, reverse))))
    return matches


def marks(rows, layer, prefix=""):
    return {row["figure_id"]: complex(float(row[prefix+"x_pt"]), float(row[prefix+"y_pt"]))
            for row in rows if int(row["layer"]) == layer and row[prefix+"x_pt"]}


def results():
    rows = read_csv(HERE/"marks.csv")
    fits = {(int(r["layer"]), r["terrain"]): r for r in read_csv(HERE/"terrain.csv")}
    checks, stations, xy = [], [], {}
    for layer in (3, 5):
        xy[layer] = marks(rows, layer)
        keys = marks(rows, layer, "key_")
        checks.extend(dict(link=f"key{layer}", **r) for r in register(keys, xy[layer]))
        for name, point in xy[layer].items():
            one, two = [position(layer, point, fits[layer, grid]) for grid in ("Skadi", "Copernicus")]
            az, _, d = EARTH.inv(*SUMMIT, *one)
            delta = EARTH.inv(*one, *two)[2]
            stations.append(dict(layer=layer, figure_id=name, longitude=f"{one[0]:.5f}", latitude=f"{one[1]:.5f}",
                                 bearing_deg=f"{az%360:.1f}", radius_km=f"{d/1000:.2f}",
                                 between_fits_m=f"{delta:.1f}"))
    checks.extend(dict(link="between", **r) for r in register(xy[3], xy[5]))
    if len(stations) != 43 or len(checks) != 57 or not all(r["unique"] for r in checks):
        raise ValueError("Review ambiguous links before combining the two map readings")
    return {"stations": stations, "links": checks}


def verify_terrain(folder):
    for name in ("terrain", "patches"):
        new = read_csv(folder/f"{name}.csv")
        for row, expected in zip(new, read_csv(HERE/f"{name}.csv"), strict=True):
            for field, value in expected.items():
                if field in ("terrain", "resolved"):
                    if row[field] != value:
                        raise ValueError("Terrain or patch conclusion changed")
                else:
                    np.testing.assert_allclose(float(row[field]), float(value), rtol=0, atol=.001)


def describe():
    records = read_csv(HERE/"marks.csv")
    paired = {r["id"] for r in results()["links"] if r["link"] == "between"}
    depths = {k: {r["figure_id"]: int(r["cm"]) for r in records if r["layer"] == str(k) and r["cm"]}
              for k in (3, 5)}
    for layer, data in depths.items():
        print(layer, "all / paired medians (cm)", np.median(list(data.values())),
              np.median([data[k] for k in paired]))
    print("Layer 3 thinner at", sorted(k for k in paired if depths[3][k] < depths[5][k]))
    patches = [p for p in read_csv(HERE/"patches.csv") if p["resolved"] == "True"]
    print(len(patches), "resolved. Maximum shift (posts)",
          max(hypot(float(p["dx"]), float(p["dy"])) for p in patches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing derived CSVs only")
    parser.add_argument("--terrain", type=Path, help="Compare a fresh local alignment")
    args = parser.parse_args()
    if args.terrain:
        verify_terrain(args.terrain)
    for name, rows in results().items():
        path = HERE / f"{name}.csv"
        payload = csv_bytes(list(rows[0]), rows)
        if args.write and not path.exists():
            path.write_bytes(payload)
        if payload != path.read_bytes():
            raise ValueError(f"Review {path}")
    describe()
