"""Measure the undivided Hōei pumice in TR17 at Yubune Castle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Polygon

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, require

SOURCE = BASE/"yubune-2019/controls.json"
OUT = REVIEW/"yubune-2019"
MAP = REVIEW/"station-registration/positions.csv"
LAYER = ROOT/"data/audits/fuji-1707/layer-table.csv"
FIXED = {
    SOURCE: "400f8b5e6f5e6e6730bad8f0ed05450de80a5e7495e44f808b876eb15c35f791",
    MAP: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    LAYER: "ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c",
}


def load(pdf=None):
    for path, digest in FIXED.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Check {path.name}")
    fig = json.loads(SOURCE.read_text(encoding="utf8"))
    if pdf is not None:
        verify_original(fig, pdf)
    return fig


def verify_original(f, pdf):
    """Optional check on the full operator file. Offline derivation needs no PDF reader."""
    import fitz
    require(pdf.stat().st_size == f["bytes"] and sha256(pdf.read_bytes()).hexdigest() == f["sha256"],
            "Use the archived edition of the full PDF")
    a, b = f["fig18"], f["fig19"]
    with fitz.open(pdf) as doc:
        wall = doc[a["pdf_page"]-1].get_drawings()
        plan = doc[b["pdf_page"]-1].get_drawings()
        require("TR17北壁" in doc[43].get_text() and "TR17" in doc[44].get_text(),
                "Review section identity")
        for idx, side in enumerate(("base", "top")):
            paths = [[[round(p.x, 3), round(p.y, 3)] for p in segment[1:]]
                     for segment in wall[idx]["items"]]
            require(paths == a[f"{side}_curves_{idx}"], f"Contact of V, {side}")
            require(round(wall[idx]["width"], 3) == a[f"{side}_width_pt"], "Pen size")
        outline = [[round(s[1].x, 3), round(s[1].y, 3)] for s in plan[158]["items"]]
        require(outline == b["outline_158"], "TR17 outline")
        for table, features in ((a, wall), (b, plan)):
            for k in [k for k in table if k.startswith(("x", "y"))]:
                item = features[int(k.split("_")[-1])]["items"][0]
                require(all(round(getattr(point, k[0]), 3) == table[k] for point in item[1:]),
                        f"Grid {k}")


def ordinate(x, segments):
    """Intersect one piecewise cubic Bézier contact with a vertical line."""
    for points in segments:
        pts = sorted(points)
        require(points == pts or points[::-1] == pts, "Nonmonotone contact")
        if not pts[0][0] <= x <= pts[-1][0]:
            continue

        def bezier(t, j):
            a, b, c, d = [p[j] for p in pts]
            s = 1-t
            return a*s**3+3*b*s*s*t+3*c*s*t*t+d*t**3

        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo+hi)/2
            if bezier(mid, 0) < x:
                lo = mid
            else:
                hi = mid
        return bezier((lo+hi)/2, 1)
    raise ValueError(f"Outside contact at x={x}")


def depths(a):
    scale = a["y388_33"]-a["y389_38"]
    half_strokes = (a["base_width_pt"]+a["top_width_pt"])/2
    rows = []
    for x in range(125, 201):
        top = ordinate(x, a["top_curves_1"])
        base = ordinate(x, a["base_curves_0"])
        rows.append(dict(x_pt=x, top_pt=round(top, 4), base_pt=round(base, 4),
                         thickness_cm=round(100*(base-top)/scale, 4),
                         outer_strokes_cm=round(100*(base-top+half_strokes)/scale, 4),
                         inner_strokes_cm=round(100*(base-top-half_strokes)/scale, 4)))
    return rows


def position(f):
    b = f["fig19"]
    # The printed map increases easting up the page. Northing decreases to the right.
    scale_x, scale_y = (b["x69670_86"]-b["x69610_92"])/60, (b["y43150_52"]-b["y43180_55"])/30
    outline = Polygon([(43180-(y-b["y43180_55"])/scale_y, -69610-(x-b["x69610_92"])/scale_x)
                       for x, y in b["outline_158"]])
    e, n = list(outline.centroid.coords)[0]
    modern = Transformer.from_crs(6676, 6668, always_xy=True)

    def decimal(d, m, s):
        return d+m/60+s/3600

    site = (decimal(*f["site_longitude_dms"]), decimal(*f["site_latitude_dms"]))
    rows = []
    for key, point in (("TR17", (e, n)), ("exchanged_axes", (n, e))):
        lon, lat = modern.transform(*point)
        rows.append(dict(key=key, easting_m=round(point[0], 2), northing_m=round(point[1], 2),
                         longitude=round(lon, 7), latitude=round(lat, 7),
                         from_site_m=round(GEOD.inv(lon, lat, *site)[2], 2)))
    require(rows[0]["from_site_m"] < 100 < 100000 < rows[1]["from_site_m"], "Check grid order")
    return rows


def compare(trench):
    refs = []
    for table, station_id in ((LAYER, "loc_id"), (MAP, "mark")):
        for site in read_csv(table):
            d = GEOD.inv(trench["longitude"], trench["latitude"],
                         float(site["longitude"]), float(site["latitude"]))[2]
            if d <= 1500:
                refs.append(dict(station=site[station_id], distance_m=round(d, 1)))
    return sorted(refs, key=lambda r: (r["distance_m"], r["station"]))


def build(f):
    ll, picked = position(f), depths(f["fig18"])
    files = {"positions.csv": as_csv(ll), "depths.csv": as_csv(picked),
             "nearby.csv": as_csv(compare(ll[0]))}
    files["provenance.json"] = json_bytes({
        "sources": {str(p.relative_to(ROOT)): v for p, v in FIXED.items()},
        "outputs": {k: sha256(v).hexdigest() for k, v in files.items()},
        "survey": "2015 fiscal year, site 10, Yubune Castle, north wall of TR17",
        "crs": "EPSG:6676 to EPSG:6668, numerical approximation to WGS84",
        "scale_pt_per_m": round(f["fig18"]["y388_33"]-f["fig18"]["y389_38"], 3),
        "layer": "V, Ho-I undivided",
        "min_cm": min(r["thickness_cm"] for r in picked),
        "max_cm": max(r["thickness_cm"] for r in picked),
        "max_outer_cm": max(r["outer_strokes_cm"] for r in picked),
        "proposed_trial": "9 cm ceiling for the preserved layer at this wall only",
    })
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, help="Optional full 54343 report, PyMuPDF 1.26.6")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    files = build(load(args.pdf))
    for name, data in files.items():
        if args.verify:
            require((OUT/name).read_bytes() == data, f"Review {name}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT/name).write_bytes(data)
    print("One undivided Hōei pumice layer, no separate Ho-Ia reading.")


if __name__ == "__main__":
    main()
