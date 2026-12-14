"""T1 thickness reference, field and angular tests. No model fit.

See data/audits/aniakchak-1931/walker/PLAN.md and README.md.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import cos, dist, exp, inf, log, radians, sin, sqrt
from pathlib import Path
import subprocess

from pyproj import Geod

from benchmarks.aniakchak_1931_walker_fines import profiles, compare

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / "data/audits/aniakchak-1931"
OUT = T1 / "walker"
SOURCE = ROOT / "data/sources/aniakchak-1931-t1"
GEOD = Geod(ellps="WGS84")
EPS = 1e-8
D = 181.0
MEASURED_CM = 164.0
WINDOWS = (11.25, 22.5, 45, 180)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def indexed(path, key="site"):
    data = rows(path)
    by_id = {r[key]: r for r in data}
    if len(by_id) != len(data):
        raise ValueError(f"Repeated {key} in {path}")
    return by_id


def output(data):
    """Stable full tables with decimal display precision separate from comparison."""
    buf = StringIO()
    table = None
    for row in data:
        if table is None:
            table = csv.DictWriter(buf, row.keys(), lineterminator="\n")
            table.writeheader()
        if row.keys() != table.fieldnames:
            raise ValueError("Varying columns")
        table.writerow({k: (f"{v:.7f}" if isinstance(v, float) else v) for k, v in row.items()})
    if table is None:
        raise ValueError("Missing rows")
    return buf.getvalue().encode()


def levels():
    """Test each source relation with its own intercepts and the field maximum."""
    refs = {"M": MEASURED_CM}
    results = []
    contour = next(r for r in rows(T1 / "published-areas.csv")
                   if r["unit"] == "T1" and r["label_cm"] == "150")
    lines = [r for r in rows(T1 / "published-volume.csv") if r["unit"] == "T1"]
    for i, r in enumerate(lines, 1):
        a, b, c, d = [float(r[x]) for x in ("near_T0_cm", "near_k_per_km",
                                             "far_T0_cm", "far_k_per_km")]
        x = log(c/a) / (d-b)  # intersection using the archived decimal coefficients
        if abs(x - float(r["sqrt_area_break_km"])) > 0.0001:
            raise ValueError("Review discontinuity")
        first = (sqrt(float(contour["mp164_straight_closure_km2"]))
                 if r["method"].startswith("mp164") else float(contour["sqrt_area_km"]))
        last = float(r["last_sqrt_area_km"])

        def thickness(area):
            z = sqrt(area)
            return (a*exp(-b*z) if z <= x else c*exp(-d*z))

        def inversion(t, name):
            if t > a:
                raise ValueError("No positive-area solution")
            n = log(a/t) / b
            f = log(c/t) / d
            z = n if n <= x else f
            return {name + "_cm": t, name + "_branch": "near" if n <= x else "far",
                    name + "_area_km2": z*z,
                    name + "_domain": ("inside" if first <= z <= last
                                        else "beyond" if z > last else "before"),
                    name + "_near_km2": n*n, name + "_near_in_branch": int(0 <= n <= x),
                    name + "_far_km2": f*f, name + "_far_in_branch": int(f >= x)}

        for tag, value in (("M", MEASURED_CM), (f"N{i}", a), (f"R{i}", c)):
            refs[tag] = value
            out = inversion(value / 100, "D")
            results.append(dict(
                ref=tag, method=r["method"], reference_cm=value, sqrt_break_km=x,
                first_km2=first**2, last_km2=last**2, **inversion(value/10, "F"), **out,
                D_round=int(abs(out["D_area_km2"] - D) <= .5+EPS),
                T_at_181_cm=thickness(D), exact_D_reference_cm=100*thickness(D),
                min_D_reference_cm=100*thickness(D+.5), max_D_reference_cm=100*thickness(D-.5)))
    if len(refs) != 15:
        raise ValueError("Unexpected set of figure readings")
    return refs, results


def half_unit(s):
    return .5 * 10 ** -len(s.partition(".")[2])


def field_envelope(r):
    """Adverse rounding of each separately printed component, including mm."""
    low = high = 0.
    for token in r["components"].split():
        text = token.split("=")[1].lstrip("~")
        scale = .1 if text.endswith("mm") else 1.
        left, *rest = text.removesuffix("mm").split("-")
        right = rest[0] if rest else left
        low += scale * max(0, float(left)-half_unit(left))
        high += scale * (float(right)+half_unit(right))
    return low, high


def site_checks(beds, refs):
    """Only a supported bed can meet a target. Keep minimum compatibility separate."""
    mapped = {r["site"]: r for r in rows(SOURCE / "marks.csv") if r["panel"] == "10"}
    for site, r in beds.items():
        kind = r["fitted_kind"]
        row = dict(site=site, page=r["page"], field=kind or r["reading"] or "skipped",
                   map_symbol=r["map_symbol"], qualifier=r["qualifier"])
        applicable = bool(kind)
        if applicable:
            lo, hi, label = (r[k] for k in ("lower_cm", "upper_cm", "map_statistic_cm"))
            if mapped[site]["label"] != label or mapped[site]["symbol"] != r["map_symbol"]:
                raise ValueError(f"Map mismatch at {site}")
            minimum = kind == "lower_limit"
            a, b, m = float(lo), float(hi), float(label)
            c, d = field_envelope(r)
            z = half_unit(label)
            if not c <= a <= b <= d:
                raise ValueError("Check range or units")
        else:
            lo = hi = label = ""
            c = d = ""
        row.update(field_lo_cm=lo, field_hi_cm=hi, map_cm=label,
                   component_lo_cm=c, component_hi_cm=d,
                   T0_lo_cm=a*10 if applicable else "",
                   T0_hi_cm=b*10 if applicable and not minimum else "",
                   T0_map_cm=m*10 if applicable else "")
        for factor, letter in ((10, "F"), (100, "D")):
            def tags(x, y):
                return " ".join(k for k, v in refs.items() if x-EPS <= v/factor <= y+EPS)

            # Display both literal local values and the physically one-sided test.
            row[letter+"_local"] = tags(a, b) if applicable else ""
            row[letter+"_field"] = tags(a, inf if minimum else b) if applicable else ""
            row[letter+"_rounded"] = tags(max(0, a-half_unit(lo)), inf if minimum
                                          else b+half_unit(hi)) if applicable else ""
            row[letter+"_components"] = tags(c, inf if minimum else d) if applicable else ""
            row[letter+"_map"] = tags(m, inf if minimum else m) if applicable else ""
            row[letter+"_map_round"] = tags(m-z, inf if minimum else m+z) if applicable else ""
        yield row


def polar(origin, end):
    angle, _, metres = GEOD.inv(*origin, *end)
    return angle % 360., metres / 1000.


def contour_points(path, origin):
    """Optional offline replay from a supplied Alaska geodatabase archive."""
    from pyproj import Transformer
    from shapely.geometry import Polygon

    source = indexed(SOURCE / "sources.csv", "source")["MP164"]
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    if h.hexdigest() != source["sha256"]:
        raise ValueError("Use the cited MP164 edition")
    collection = json.loads(subprocess.check_output([
        "ogr2ogr", "-f", "GeoJSON", "/vsistdout/",
        f"/vsizip/{path.resolve()}/arc_gis_pub/mp164.gdb", "alaska_tephra_contours",
        "-where", "citationid = 3658", "-preserve_fid", "-lco", "COORDINATE_PRECISION=4"]))
    if not collection["crs"]["properties"]["name"].endswith("::3338"):
        raise ValueError("Expected Alaska Albers")
    features = {str(f["id"]): f for f in collection["features"]}
    transform = Transformer.from_crs(3338, 4326, always_xy=True).transform
    for r in rows(SOURCE / "checks/mp164-contours.csv"):
        if r["sub_unit"] != "T1":
            continue
        lines = features[r["fid"]]["geometry"]["coordinates"]
        a, *other = lines
        loop = a
        if other:
            b, = other
            loop = a + min((b, b[::-1]), key=lambda z: dist(a[-1], z[0]) + dist(z[-1], a[0]))
        area = Polygon(loop)
        if not area.is_valid or f"{area.area/1e6:.6f}" != r["straight_closure_km2"]:
            raise ValueError("Review MP164 closure")
        x, y = area.centroid.coords[0]
        north = max(transform(*vertex)[1] for vertex in loop)
        points = [("center", (x, y))]
        if r["isopach_cm"] == "10":
            points.append(("farthest", max(loop, key=lambda p: polar(origin, transform(*p))[1])))
        for kind, p in points:
            lon, lat = transform(*p)
            yield dict(fid=r["fid"], isopach_cm=r["isopach_cm"], proxy=kind,
                       east_3338_m=p[0], north_3338_m=p[1], lon=lon, lat=lat,
                       northernmost_lat=north)


def native_points(scan, origin):
    """Post-plan check for MP164 displacement. Never realign either source."""
    if scan:
        from PIL import Image
        target = indexed(SOURCE / "native-plates.csv", "figure")["10"]
        if sha256(scan.read_bytes()).hexdigest() != target["image_sha256"]:
            raise ValueError("Use the native JPEG for N03 p. 26")
        with Image.open(scan) as source:
            img = source.convert("L")
    west, east = [], []
    for item in rows(OUT / "native-spans.csv"):
        y = int(item["y"])
        for side, points in (("west", west), ("east", east)):
            left, right = [int(item[side+"_"+k]) for k in ("first", "last")]
            if scan:
                expected = [False] + [True]*(right-left+1) + [False]
                if [img.getpixel((x, y)) < 125 for x in range(left-1, right+2)] != expected:
                    raise ValueError(f"Review native stroke at {side} y={y}")
            points.append(((left+right)*.5, y))
    if west[0] != east[0] or west[-1] != east[-1]:
        raise ValueError("Unclosed outer shape")
    polygon = west + east[::-1]
    # Signed shoelace moments under the affine graticule transform.
    edges = list(zip(polygon[:-1], polygon[1:], strict=True))
    w = [a*d-b*c for (a, b), (c, d) in edges]
    centroid = tuple(sum((p[j]+q[j])*v for (p, q), v in zip(edges, w, strict=True)) /
                     (3*sum(w)) for j in (0, 1))
    tick = indexed(T1 / "registration.csv", "panel")["10"]

    def geographic(p):
        return tuple(float(tick[k+"_x"])*p[0] + float(tick[k+"_y"])*p[1] +
                     float(tick[k+"_offset"]) for k in ("lon", "lat"))

    boundary = [geographic(p) for p in polygon]
    area = abs(GEOD.polygon_area_perimeter(*zip(*boundary))[0])/1e6
    far = max(polygon, key=lambda p: polar(origin, geographic(p))[1])
    for kind, point in (("native-center", centroid), ("native-tip", west[0]),
                        ("native-farthest", far)):
        lon, lat = geographic(point)
        yield dict(isopach_cm="10", proxy=kind, x=point[0], y=point[1],
                   lon=lon, lat=lat, area_km2=area)


def origins(vent):
    return {"adopted": vent["accepted_lonlat"], "avo": vent["avo_volcano_lonlat"],
            "gvp": vent["gvp_volcano_lonlat"],
            **{"ray-"+r["site"]: r["inverse_lonlat"] for r in vent["rays"]},
            **{"rim-"+r["figure"]: r["extent_center"] for r in vent["rim_checks"]}}


def geometry(beds, vent, points):
    locations = indexed(T1 / "positions.csv")
    xy = {s: [float(locations[s]["adopted_"+k]) for k in ("lon", "lat")]
          for s, r in beds.items() if r["fitted_kind"]}
    if len(xy) != 37:
        raise ValueError("Review positive coverage")
    directions = []
    windows = []
    for name, start in origins(vent).items():
        axes = {"north": 0., "max": polar(start, xy["45"])[0]}
        if name == "adopted":
            for p in points:
                q = [float(p[k]) for k in ("lon", "lat")]
                axes[p["proxy"] + "-" + p["isopach_cm"]] = polar(start, q)[0]
        for axis, angle in axes.items():
            groups = {w: [] for w in WINDOWS}
            for site, loc in xy.items():
                az, distance = polar(start, loc)
                delta = (az - angle + 180.) % 360. - 180.
                for w in groups:
                    if abs(delta) <= w+EPS:
                        groups[w].append(site)
                directions.append(dict(origin=name, axis=axis, azimuth_deg=angle,
                                       site=site, bearing_deg=az, range_km=distance,
                                       delta_deg=delta, along_km=distance*cos(radians(delta)),
                                       cross_km=distance*sin(radians(delta))))
            for w, labels in groups.items():
                windows.append(dict(origin=name, axis=axis, azimuth_deg=angle, half_angle_deg=w,
                                    sites=" ".join(labels)))
    return directions, windows


def generate(mp164=None, details=None, native10=None):
    beds = indexed(T1 / "T1.csv")
    if len(beds) != 95:
        raise ValueError("Review T1 census")
    refs, area = levels()
    vent = json.loads((T1 / "vent.json").read_text(encoding="utf-8"))
    if mp164:
        points = output(contour_points(mp164, vent["accepted_lonlat"]))
    else:
        points = (OUT / "contour-points.csv").read_bytes()
    native = output(native_points(native10, vent["accepted_lonlat"]))
    axes = [p for data in (points, native) for p in csv.DictReader(StringIO(data.decode()))]
    directions, windows = geometry(beds, vent, axes)
    sieve = T1 / "sieve"
    labels, aggregates, represented = profiles(
        beds, rows(sieve / "appendixA.csv"), indexed(sieve / "readings.csv", "page"),
        indexed(sieve / "paired.csv", "page"))
    pools, brackets = compare(refs, windows, represented, details)
    return {"contour-points.csv": points, "native-points.csv": native, "levels.csv": output(area),
            "sites.csv": output(site_checks(beds, refs)), "directions.csv": output(directions),
            "windows.csv": output(windows), "samples.csv": output(labels),
            "profiles.csv": output(aggregates), "pools.csv": output(pools),
            "interpolation.csv": output(brackets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp164", type=Path, help="Optional local MP164 zip for contour replay")
    parser.add_argument("--native10", type=Path, help="Optional N03 p. 26 JPEG for stroke verification")
    parser.add_argument("--details", type=Path, help="New CSV for all ordered brackets")
    parser.add_argument("--write", action="store_true", help="Refresh derived CSVs instead of checking")
    args = parser.parse_args()
    for name, result in generate(args.mp164, args.details, args.native10).items():
        if args.write:
            (OUT / name).write_bytes(result)
        elif (OUT / name).read_bytes() != result:
            raise ValueError(f"Different Walker results in {name}")
        print(f"{name} {len(result.splitlines())-1}")


if __name__ == "__main__":
    main()
