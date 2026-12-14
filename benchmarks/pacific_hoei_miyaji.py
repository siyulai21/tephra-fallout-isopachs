"""Reconcile Hōei station marks in Miyaji (1984) and the 1988 reprint.

The source files record visual readings, including points that touch other ink.
No interpolated contour, apparent clast size or sieve measurement can become a
thickness here. The subsequent station audit decides which sites to use.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import math

import numpy as np

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import HISTORY, PIPELINE, TO_WGS84, lake_boundary
from benchmarks.pacific_fuji_sources import centre, crater_rims
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, records
from benchmarks.sakurajima_satsuma import csv_bytes

BASE = ROOT/"data/sources/fuji-hoei-revision"
REVIEW = ROOT/"data/audits/fuji-hoei-revision"
SOURCE, OUTPUT = BASE/"miyaji-1984", REVIEW/"miyaji-review"
REPRINT = HISTORY/"miyaji-hoei-total.csv"
FILES = {
    SOURCE/"map-marks.csv": "be02b50a1e3dd36516d7873ae9e16339fd2283feb7086ba97804ba3de013d7f6",
    SOURCE/"grain-marks.csv": "53db2df761564ab1c3dc85adb6aad3cfab28bfd210cd4a49409ab650208706d9",
    SOURCE/"links.csv": "2b1056026f5d623603917ff7c6b32344d1179d3e6ff919733cf66139884d249d",
    SOURCE/"density-marks.csv": "2b56ca57381fbaf8cca80c7c31b248378167166db197107b026b8a21fa150f9e",
    REPRINT: "3be802cc290cf4c3f310eea630479b2559ac2cac0dbd9f2d8fcfeaa36414515e",
    HISTORY/"yamanaka.csv": "86c699faf0390301e42e347d950b84358e75f9a0cccbb4d2943e1fae6bdade7a",
}
PANELS = {
    "R": "p. 18, Fig. 1, regional Ho-Ia cm, white pumice (+), or other units only (open)",
    "A": "p. 21, Fig. 4A, whole surviving 1707 deposit in cm",
    "B": "p. 21, Fig. 4B, basal Ho-Ia thickness in cm",
    "M": "p. 22, Fig. 5A, maximum pumice long axis in mm",
    "L": "p. 22, Fig. 5B, maximum lithic long axis in mm",
    "D": "p. 22, Fig. 5C, median grain size in phi",
    "V": "p. 23, Fig. 6, regional maximum pumice long axis in mm",
    "T": "p. 25, Fig. 10A, apparent pumice density in g/cm³",
    "U": "p. 25, Fig. 10B, true density of pulverized pumice in g/cm³",
    "P": "p. 25, Fig. 10C, pumice porosity in percent",
    "H": "Miyaji (1988) Fig. 5 Ho inset, independently screened whole 1707 marks",
}
PAPER = {
    "doi": "10.18940/kazanc.29.1_17",
    "title": "Wind Effect on the Dispersion of the Fuji 1707 Tephra",
    "author": "Naomichi Miyaji (1984)",
    "url": "https://www.jstage.jst.go.jp/article/kazanc/29/1/29_KJ00003269885/_pdf/-char/ja",
    "sha256": "35e6cbdbd514176df5802ef785a6eb15bcd8824e0bab39a178ee0c1a6af806d1",
}
# Opposite-edge graticule picks. Each panel uses PDF image coordinates, not
# a rendered screenshot. The R inset obscures one tick on each of two edges.
TICKS = {
    "A": (
        [(668, 560), (978, 558.5), (1287, 556), (1599.5, 554), (1914, 553)],
        [(676.5, 1428), (985.5, 1426), (1294, 1425), (1604.5, 1424), (1912.5, 1423)],
        [(570, 762), (573, 1154)], [(2138, 743.5), (2141, 1135.5)]),
    "B": (
        [(676, 1449), (987, 1447), (1294, 1445), (1607, 1443), (1913, 1441)],
        [(683, 2318), (993.5, 2316), (1301.5, 2315), (1613, 2313), (1913, 2311)],
        [(578, 1649.5), (581, 2041.5)], [(2145, 1632), (2148, 2024.5)]),
    "R": (
        [(1216, 543), (1559, 543), (1915, 543)],
        [(863.5, 1643), (1215, 1644), (1562.5, 1645), (1917.5, 1646)],
        [(588, 1108), (589, 1539)], [(2175, 682.5), (2176, 1110.5), (2176, 1543)]),
}
SUMMIT = {"A": (626, 1056), "B": (631, 1943), "R": (684, 1233)}
CRATER = {"A": (672, 1119), "B": (682, 2010)}
LAKE = {
    "A": [(1060, 727), (1053, 746), (1093, 789), (1124, 817), (1149, 816), (1175, 821),
          (1206, 797), (1229, 782), (1234, 767), (1249, 758), (1245, 741), (1227, 732),
          (1215, 745), (1202, 762), (1171, 754), (1141, 740)],
    "B": [(1066, 1616), (1060, 1636), (1092, 1677), (1116, 1698), (1137, 1706),
          (1155, 1706), (1166, 1710), (1183, 1707), (1208, 1690), (1235, 1668),
          (1239, 1657), (1259, 1642), (1254, 1634), (1233, 1618), (1220, 1632),
          (1236, 1631), (1231, 1640), (1209, 1646), (1185, 1646), (1175, 1640),
          (1145, 1626), (1118, 1623)],
}
VARIABLE = {"M": "mp_mm", "V": "mp_mm", "L": "ml_mm", "D": "md_phi"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def xy(mark):
    return float(mark["x_px"]), float(mark["y_px"])


def kml_ll(row):
    return float(row["longitude"]), float(row["latitude"])


def as_csv(rows):
    return csv_bytes(list(rows[0]), rows)


def tables():
    for path, expected in FILES.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Changed Hōei source at {path}")
    marks = read_csv(SOURCE/"map-marks.csv")
    grains = read_csv(SOURCE/"grain-marks.csv")
    links = read_csv(SOURCE/"links.csv")
    reprints = read_csv(REPRINT)
    require(len({r["mark"] for r in marks+grains}) == len(marks)+len(grains), "Repeated mark")
    require(Counter(r["mark"][0] for r in marks if r["reviewed"]) == {"R": 25, "A": 44, "B": 75},
            "Maps need a fresh station count")
    require(Counter(r["mark"][0] for r in grains if r["linked"]) == {"M": 57, "L": 61, "D": 45, "V": 14},
            "Grain inventory changed")
    require(len(links) == 44 and len(reprints) == 53, "Recheck the printed whole-fall map")
    checked = [r for r in marks if r["second"]]
    require(Counter(r["mark"][0] for r in checked) == {"R": 13, "B": 75}, "Recheck blind readings")
    for r in checked:
        delta = math.dist(xy(r), (float(r["second_x"]), float(r["second_y"])))
        require(delta <= 1.5, f"Unresolved second reading at {r['mark']}")
    return marks, grains, links, reprints


def tick_coefficients(controls):
    """Exact centred least squares for printed minutes and half-pixel picks."""
    # A small change in the last bit of an SVD intercept can change the
    # archived 13-place rounding. Carry the measured coordinates as rationals.
    x = [Fraction(xp) for _, xp, _, _ in controls]
    y = [Fraction(yp) for _, _, yp, _ in controls]
    z = [Fraction(round(60 * degrees), 60) for _, _, _, degrees in controls]
    require(all(float(d) == float(c[3]) for d, c in zip(z, controls, strict=True)),
            "Unexpected sub-minute graticule")
    mx, my, mz = (sum(v) / len(v) for v in (x, y, z))

    def cross(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True)) - sum(u) * sum(v) / len(u)

    xx, xy, yy = cross(x, x), cross(x, y), cross(y, y)
    xz, yz = cross(x, z), cross(y, z)
    det = xx * yy - xy * xy
    require(det > 0, "Degenerate graticule")
    a = (xz * yy - yz * xy) / det
    b = (yz * xx - xz * xy) / det
    return a, b, mz - a * mx - b * my


def graticule():
    """Fit each angular coordinate only to that coordinate's own edge ticks."""
    frames, rows = {}, []
    for p, sides in TICKS.items():
        frames[p] = []
        lons = [139, 139.5, 140, 140.5] if p == "R" else [138+i/60 for i in range(45, 66, 5)]
        lats = [36, 35.5, 35] if p == "R" else [35+i/60 for i in (25, 20)]
        for axis, values, names, pair in (
                ("lon", lons, ("top", "bottom"), sides[:2]),
                ("lat", lats, ("left", "right"), sides[2:])):
            controls = [(name, x, y, degree)
                        for name, side in zip(names, pair, strict=True)
                        for (x, y), degree in zip(side, values[-len(side):], strict=True)]
            design = np.asarray([(x, y, 1) for _, x, y, _ in controls])
            expected = np.asarray([v for _, _, _, v in controls])
            coef = np.asarray(tick_coefficients(controls), dtype=float)
            frames[p].append(coef)
            for (side, x, y, degree), diff in zip(controls, design@coef-expected, strict=True):
                distance = (GEOD.inv(degree, 35.35, degree+diff, 35.35)[2] if axis == "lon" else
                            GEOD.inv(139, degree, 139, degree+diff)[2])
                rows.append(dict(panel=p, side=side, x_px=x, y_px=y, axis=axis, printed_deg=round(degree, 9),
                                 residual_arcsec=round(diff*3600, 5)+0.,
                                 absolute_residual_m=round(distance, 2)))
        frames[p] = np.vstack(frames[p])
    return frames, rows


def locate(frame, pixel, *, tokyo=True):
    ll = tuple(float(v) for v in frame@[*pixel, 1])
    return TO_WGS84.transform(*ll) if tokyo else ll


def controls(frames):
    rings = crater_rims(include_hoei=True)
    shore = lake_boundary()
    rows = []
    for panel, frame in frames.items():
        tests = [("summit", SUMMIT[panel], centre(rings[56]))]
        if panel in CRATER:
            tests.append(("Hōei crater 1", CRATER[panel], centre(rings[82])))
        tests.extend((f"shore {i}", xy, None) for i, xy in enumerate(LAKE.get(panel, ()), 1))
        for tokyo in (True, False):
            for name, pixel, target in tests:
                pos = locate(frame, pixel, tokyo=tokyo)
                if target is None:
                    # Distance to the inside of the mapped shoreline, not to a
                    # known survey point. These residuals are lower estimates.
                    _, _, d = GEOD.inv(np.full_like(shore[0], pos[0]), np.full_like(shore[1], pos[1]), *shore)
                    j = int(np.argmin(d))
                    near = float(shore[0][j]), float(shore[1][j])
                else:
                    near = target
                rows.append(dict(panel=panel, datum="Tokyo" if tokyo else "WGS84", check=name,
                                 x_px=pixel[0], y_px=pixel[1], longitude=round(pos[0], 7),
                                 latitude=round(pos[1], 7), target_lon=round(near[0], 7),
                                 target_lat=round(near[1], 7), error_m=round(GEOD.inv(*pos, *near)[2], 2)))
    return rows


def affine(source, destination):
    transform, _, rank, _ = np.linalg.lstsq(np.c_[source, np.ones(len(source))], destination, rcond=None)
    require(rank == 3, "Degenerate panel alignment")
    return transform


def correspondence(marks, grains, links, previous):
    """Audit visual ties by held-out mark reprojection without using any thickness."""
    panels = {p: {} for p in PANELS}
    for r in marks+grains:
        name = r["mark"]
        if r.get("reviewed") or r.get("linked"):
            panels[name[0]][name] = xy(r)
    panels["H"] = {r["key"]: xy(r) for r in previous}
    panels["H-revised"] = panels["H"].copy()
    for r in links:
        if r["revised_x_px"]:
            panels["H-revised"][r["reprint"]] = float(r["revised_x_px"]), float(r["revised_y_px"])
    rows = []
    for a, b in (("A", "B"), ("A", "H"), ("A", "H-revised"),
                 ("B", "M"), ("B", "L"), ("B", "D"), ("R", "V")):
        if a == "A":
            field = "basal" if b == "B" else "reprint"
            ties = [(r["whole"], r[field]) for r in links if r[field]]
        else:
            ties = [(r["linked"], r["mark"]) for r in grains if r["mark"][0] == b and r["linked"]]
        src, dst = zip(*ties)
        require(len(set(src)) == len(set(dst)) == len(ties), f"Repeated tie {a}/{b}")
        x = np.array([panels[a][key] for key in src])
        y = np.array([panels[b][key] for key in dst])
        all_predicted = np.c_[x, np.ones(len(x))] @ affine(x, y)
        for i, (s, t) in enumerate(ties):
            mask = np.arange(len(ties)) != i
            pred = np.append(x[i], 1) @ affine(x[mask], y[mask])
            nearest = min(panels[b], key=lambda k: math.dist(pred, panels[b][k]))
            rows.append(dict(reference=s, match=t, register=f"{a} to {b}", ties=len(ties),
                             full_error_px=round(math.dist(all_predicted[i], y[i]), 3),
                             held_out_x=round(pred[0], 3), held_out_y=round(pred[1], 3),
                             held_out_error_px=round(math.dist(pred, y[i]), 3),
                             nearest_when_held_out=nearest, agrees=nearest == t))
    return rows


def readings(marks, grains, links, previous, frames):
    names = {r["mark"]: r["reviewed"] for r in marks if r["reviewed"]}
    linked = {r["basal"]: r["whole"] for r in links if r["basal"]}
    reprint = {r["whole"]: r["reprint"] for r in links}
    old = {r["key"]: r["literal_cm"] for r in previous}
    grain = {(r["linked"], VARIABLE[r["mark"][0]]): r["reading"] for r in grains if r["linked"]}
    require(len(grain) == sum(bool(r["linked"]) for r in grains), "Competing grain readings")
    rows = []
    for r in marks:
        key, value = r["mark"], r["reviewed"]
        if not value:
            continue
        panel, pixel = key[0], xy(r)
        ll = locate(frames[panel], pixel)
        alternative = locate(frames[panel], pixel, tokyo=False)
        total = key if panel == "A" else linked.get(key, "")
        old_key = reprint.get(total, "")
        thickness = "" if panel == "A" or value in ("+", "open") else value
        site = dict(mark=key, x_px=pixel[0], y_px=pixel[1], longitude=round(ll[0], 7),
                    latitude=round(ll[1], 7), modern_lon=round(alternative[0], 7), modern_lat=round(alternative[1], 7),
                    printed=value, basal_cm=thickness, total_mark=total, preserved_cm=names.get(total, ""),
                    reprint=old_key, earlier_transcript_cm=old.get(old_key, ""))
        site.update({v: grain.get((key, v), "") for v in ("mp_mm", "ml_mm", "md_phi")})
        for name in ("mp_mm", "ml_mm"):
            size = site[name]
            site[name[:2]+"_exceeds_thickness"] = (float(size) > 10*float(thickness)) if size and thickness else ""
        rows.append(site)
    return rows


def neighbours(positions):
    """Summarize the geographic candidates. Equality is not an identity rule."""
    stations = records()
    pairs = []
    for site in positions:
        key = site["mark"]
        pos = kml_ll(site)
        tol = 6500 if key.startswith("R") else 1000
        nearest = sorted((GEOD.inv(*pos, *kml_ll(r))[2], idx) for idx, r in stations.items())
        same_value = next((j for _, j in nearest if site["basal_cm"] and
                           site["basal_cm"] == stations[j]["A"].removesuffix("kg/m^2")), None)
        for rank, (d, idx) in enumerate(nearest, 1):
            if d > tol and rank > 3 and idx != same_value:
                continue
            station = stations[idx]
            azimuth = math.radians(GEOD.inv(*pos, *kml_ll(station))[0])
            pairs.append(dict(mark=key, rank=rank, loc_id=idx, kml_site=station["site"],
                              offset_m=round(d, 1), east_m=round(d*math.sin(azimuth), 1),
                              north_m=round(d*math.cos(azimuth), 1), within_screen=d <= tol,
                              basal_cm=site["basal_cm"], kml_A=station["A"].removesuffix("kg/m^2"),
                              nearest_equal_positive=idx == same_value))
    return pairs


def density_marks():
    rows = read_csv(SOURCE/"density-marks.csv")
    require(len(rows) == 100 and len({r["mark"] for r in rows}) == 100, "Review Fig. 10 candidates")
    require(Counter(r["mark"][0] for r in rows if r["reading"]) == {"T": 25, "U": 23, "P": 23},
            "Review Fig. 10 density and porosity")
    return rows


def density_check(frame, marks):
    """Link grain data without introducing a new thickness or inferring a bulk density."""
    basals = {r["mark"]: xy(r) for r in marks if r["mark"][0] == "B" and r["reviewed"]}
    density = {r["mark"]: r for r in density_marks() if r["reading"]}
    paired = {(r["mark"][0], r["paired"]): r for r in density.values()}
    require(len(paired) == len(density), "Duplicate density assignment")
    ties = []
    for panel in "TUP":
        subset = [r for r in density.values() if r["mark"][0] == panel]
        src = [r for r in subset if panel != "T" or r["linked"]]
        dest = basals if panel == "T" else {n: xy(r) for n, r in density.items() if n[0] == "T"}
        labels = [r["linked"] if panel == "T" else r["paired"] for r in src]
        x, y = np.array(list(map(xy, src))), np.array([dest[k] for k in labels])
        if panel == "T":
            to_basal = affine(x, y)
        for i, (row, expected) in enumerate(zip(src, labels, strict=True)):
            keep = np.arange(len(x)) != i
            predicted = np.append(x[i], 1) @ affine(x[keep], y[keep])
            nearest = min(dest, key=lambda k: math.dist(predicted, dest[k]))
            ties.append(dict(mark=row["mark"], expected=expected, nearest=nearest,
                             held_out_error_px=round(math.dist(predicted, dest[expected]), 3)))
            require(expected == nearest, "Review held-out density match")
    output = []
    for name, row in density.items():
        if name[0] != "T":
            continue
        linked = row["linked"]
        transformed = np.array([*xy(row), 1]) @ to_basal
        lon, lat = locate(frame, basals.get(linked, transformed))
        nearest = min(basals, key=lambda k: math.dist(transformed, basals[k]))
        entry = dict(mark=name, linked=linked, longitude=round(lon, 7), latitude=round(lat, 7),
                     nearest_basal=nearest, separation_px=round(math.dist(transformed, basals[nearest]), 3),
                     apparent_read=row["reading"], true_mark="", true_read="", porosity_mark="",
                     porosity_read="", implied_porosity_pct="", implied_apparent="", compatible_reading="")
        if ("U", name) in paired:
            u, p = (paired[key, name] for key in "UP")
            require(u["linked"] == p["linked"] == linked, "Density panels disagree on station")
            td, por = float(u["reading"]), int(p["reading"])
            candidates = [row["reading"], *row["alternative"].split()]
            matches = [c for c in candidates if round(100*(1-float(c)/td)) == por]
            require(len(matches) == 1, f"Reconsider Fig. 10 values for {name}")
            entry.update(true_mark=u["mark"], true_read=u["reading"], porosity_mark=p["mark"],
                         porosity_read=por, implied_porosity_pct=round(100*(1-float(row["reading"])/td), 3),
                         implied_apparent=round(td*(1-por/100), 4), compatible_reading=matches[0])
        output.append(entry)
    return output, ties


def build():
    marks, grain, links, old = tables()
    frames, ticks = graticule()
    check = controls(frames)
    sites = readings(marks, grain, links, old, frames)
    matches = correspondence(marks, grain, links, old)
    pairs = neighbours(sites)
    density, tests = density_check(frames["B"], marks)
    files = {OUTPUT/name: as_csv(rows) for name, rows in (
        ("ticks.csv", ticks), ("controls.csv", check), ("marks.csv", sites),
        ("alignments.csv", matches), ("kml-neighbours.csv", pairs), ("particle-density.csv", density),
        ("density-alignments.csv", tests))}
    grain_flags = {k: sum(r[k] is True for r in sites) for k in
                   ("mp_exceeds_thickness", "ml_exceeds_thickness")}
    receipt = dict(source=PAPER, panels=PANELS, reprint_doi="10.5575/geosoc.94.433",
                   kml_sha256=SOURCES[KMZ], pipeline=PIPELINE,
                   frames={k: np.round(v, 13).tolist() for k, v in frames.items()},
                   coordinate_order="longitude, latitude. Each frame multiplies [x_px, y_px, 1].",
                   whole_fall_marks=44, basal_marks=75, extra_regional_thicknesses=8,
                   regional_presence=6, other_horizons=11, basal_and_total_pairs=34,
                   independent_marks=88, median_grain_size_published_count=48,
                   median_grain_size_marks=45, grain_comparisons=grain_flags,
                   particle_density_rows=len(density), particle_class_phi=[-3.5, -3],
                   section_6_page_26=dict(method="Suzuki et al. (1973) cross-section method",
                                          ho_ia_km3=0.067, ho_ia_tonnes=4.4e7,
                                          calculated_ho_ia_mean_bulk_g_cm3=0.66, whole_km3=1.7),
                   sources_sha256={str(p.relative_to(ROOT)): s for p, s in FILES.items()},
                   tables_sha256={p.name: sha256(v).hexdigest() for p, v in files.items()})
    files[OUTPUT/"provenance.json"] = json_bytes(receipt)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            require(path.read_bytes() == content, f"Review changed at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(path.relative_to(ROOT), sha256(content).hexdigest())


if __name__ == "__main__":
    main()
