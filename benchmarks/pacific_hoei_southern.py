"""Cross-check the southern Hōei exposures and the reported Tarōbō assays."""
import argparse
from decimal import Decimal as D
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import TO_WGS84
from benchmarks.pacific_fuji_sources import (
    FOLDER, coordinate, crater_rims, shirotsuka, source_hashes, table,
)
from benchmarks.pacific_fuji_trenches import STATIONS, trench_points
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, literal, records
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, kml_ll, require
from benchmarks.pacific_hoei_registration import FROM_GRID, TO_GRID

SOURCE, OUTPUT = (p / "southern-trenches" for p in (BASE, REVIEW))
POINTS = REVIEW / "station-registration/positions.csv"
GSJ = REVIEW / "gsj-review/sites.csv"
HS = REVIEW / "magill-review/whole-sequence.csv"
DIGESTS = {
    SOURCE / "controls.json": "42545c536f27c887db7d425c412f988f3154f8b961fda165175266df495eb55e",
    SOURCE / "chemistry.csv": "22abbb0703c2cc73a92b4ac877cf8a5f2a156c31b7c7bc9b6b4ebda3c5868e82",
    POINTS: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    GSJ: "3830052ec65bedd60ee68a5aa9d74e4244b54b28d105d42302a06c0d53f4ee65",
    HS: "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
}
ANCHORS = ("A02", "A07", "A08", "B02", "B03", "B05", "B06", "B08")
SITES = {
    "A10": ("dark scoria", "Fig. 11, §3.6. Dense glassy blocks 20–30 cm and larger surface blocks. No white layer."),
    "B07": ("eroded margin", "Fig. 17, §3.13. A channel cuts the scoria and banded pumice. The textual 18 cm is a clast diameter."),
    "B08": ("scattered", "Fig. 18, §3.14. Sparse scattered Hōei scoria near surface above the lava. No isolated depth."),
    "B09": ("dark scoria", "Fig. 3, §3.15. Black to dark grey material below topsoil. No explicit white bed or detection limit."),
    "B10": ("truncated", "Fig. 3 upper diagonal break. The legend codes the darker small dots below it as surge. Fig. 1 and §3.16 use a different Tarōbō identifier."),
}
FOOTNOTES = {
    "1": ("Whole rock, scoria IV", "250 m W of Dainichi-do"),
    "2": ("Whole rock, pyroclastic flow", "Osawa"),
    "3": ("Whole rock, scoria", "Fuji Ground Canyon, upper part"),
    "4": ("Whole rock, lava", "N of Hiratsuka cone"),
    "5": ("Melt inclusion in orthopyroxene", "Zunasawa scoria"),
}


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def coordinates(r):
    return float(r[0]), float(r[1])


def project(ll):
    return complex(*TO_GRID.transform(*ll))


def geographic(point):
    return FROM_GRID.transform(point.real, point.imag)


def mean(values):
    return complex(math.fsum(v.real for v in values), math.fsum(v.imag for v in values)) / len(values)


def similarity(pixels, targets, keys):
    """East and north versus right and up. No eruption depths in the solve."""
    p = [pixels[k] for k in keys]
    q = [project(targets[k]) for k in keys]
    a, b = mean(p), mean(q)
    products = [(x - a).conjugate() * (y - b) for x, y in zip(p, q, strict=True)]
    scale = mean(products) / (math.fsum(abs(x - a)**2 for x in p) / len(p))
    return b - a * scale, scale


def estimate(fit, z):
    origin, scale = fit
    return geographic(origin + z * scale)


def register(c, hashes):
    chart = c["map_controls"]
    pixels = {k: complex(x, -y) for k, (x, y) in chart["positions"].items()}
    require(pixels.keys() == STATIONS.keys(), "Missing trench")
    survey = table(hashes, "702_1")
    require((survey[2]["F"], survey[3]["F"]) == ("Longitude", "W"), "Check longitude heading")
    printed = {}
    for k, (name, _, loc, *_) in STATIONS.items():
        if loc:
            row = survey[loc + 3]
            require(row["C"].replace("'", "′") == name and int(row["A"]) == loc, "Check control")
            printed[k] = coordinates((coordinate(row["F"]), coordinate(row["E"])))
    require(printed.keys() == set(ANCHORS) | {"A01"}, "Review 702 anchors")
    rims = crater_rims()
    checks = trench_points(rims)
    corrected = {**printed, "A01": coordinates(shirotsuka(rims))}
    maps = {
        "eight": similarity(pixels, printed, ANCHORS),
        "plus_summit": similarity(pixels, corrected, tuple(corrected)),
        "plus_176": similarity(pixels, printed, tuple(printed)),
    }
    withheld = {k: similarity(pixels, printed, [j for j in ANCHORS if j != k]) for k in ANCHORS}
    x0, y0, lon0, lat0 = chart["cross"]
    x1, x2, km = chart["scale"]
    mpp = km * 1000 / (x2 - x1)
    keys = [*maps, "bar_WGS84", "bar_Tokyo"]
    trials, residuals, sites = [], [], {}
    for mode in keys:
        for k, z in pixels.items():
            if mode in maps:
                estimate_ll = estimate(maps[mode], z)
            else:
                ll = (lon0, lat0)
                if mode == "bar_Tokyo":
                    ll = TO_WGS84.transform(*ll)
                v = z - complex(x0, -y0)
                bearing = math.degrees(math.atan2(v.real, v.imag))
                estimate_ll = GEOD.fwd(*ll, bearing, abs(v) * mpp)[:2]
            if mode == "eight":
                sites[k] = estimate_ll
            trial = dict(setting=mode, card=k, longitude=round(estimate_ll[0], 7),
                         latitude=round(estimate_ll[1], 7), check_m="")
            if k in ANCHORS:
                trial["check_m"] = round(distance(estimate_ll, printed[k]), 2)
            trials.append(trial)
    for k, ll in sites.items():
        name, place, loc, _, section = STATIONS[k]
        source = "OFR 702" if loc else ""
        target = corrected.get(k)
        if k in checks:
            source = checks[k][2]
            target = coordinates(checks[k])
        if k == "A01":
            source = "C053 southeast summit proxy"
        lon, lat = target or ("", "")
        other = estimate(withheld[k], pixels[k]) if k in withheld else None
        role, note = SITES.get(k, ("unlisted", "No separate Hōei reading identified."))
        rawx, rawy = printed.get(k, ("", ""))
        residuals.append(dict(card=k, station=name, site=place, section=section,
                              map_id="021112-03" if k == "B10" else name,
                              chart_id="021108-3" if k == "A03" else name,
                              loc702=loc or "", f_value=rawx, e_value=rawy,
                              x_px=pixels[k].real, y_px=-pixels[k].imag,
                              anchor=k in ANCHORS, longitude=round(ll[0], 7), latitude=round(ll[1], 7),
                              reference=source, reference_lon=lon, reference_lat=lat,
                              difference_m=round(distance(ll, target), 2) if target else "",
                              withheld_m=round(distance(other, target), 2) if other else "",
                              role=role, decision=note))
    stats = []
    for mode in keys:
        errors = [t["check_m"] for t in trials if t["setting"] == mode and t["check_m"] != ""]
        stats.append(dict(setting=mode, m_per_px=round(abs(maps[mode][1]), 5) if mode in maps else round(mpp, 5),
                          rms_on_eight_m=round(math.sqrt(math.fsum(v*v for v in errors) / len(errors)), 2),
                          largest_m=max(errors)))
    return sites, residuals, trials, stats


def section_readings(c):
    result = []
    x0, x1, metres = c["CB18_horizontal"]
    for site, series, x, top, bottom in c["readings"]:
        y0, y1, depth = c["graphic_scales"][series]
        span = y1 - y0
        # A stress on the graphic, independent of accuracy of the fieldwork.
        cm = depth * 100
        lo = math.floor((bottom - top - 3) * cm / (span + 2))
        hi = math.ceil((bottom - top + 3) * cm / (span - 2))
        require(top < bottom and lo > 0, "Check graphic thickness")
        dx = (x - 1100) * metres / (x1 - x0) if site == "CB18" else None
        result.append(dict(station=site, image=series, x_px=x, top_y_px=top, bottom_y_px=bottom,
                           px_per_m=round(span / depth, 4), depth_cm=round((bottom-top)*cm/span, 3),
                           graphic_low_cm=lo, graphic_high_cm=hi,
                           west_from_first_m=round(dx, 3) if dx is not None else ""))
    return result


def chemistry(c):
    """A feasibility check with rounded oxides, total and normalized silica coupled."""
    rows = read_csv(SOURCE / "chemistry.csv")
    expected = ["F198", *(f"FTA{key}" for key in range(2020, 2190, 10)),
                "F728/PF2", "FGS-24-1", "HT551", "ZNS-9.glass MI-2-3"]
    require([r["sample"] for r in rows] == expected, "Unexpected sample order")
    oxides = list(rows[0])[3:-2]
    require(len(oxides) == 10 and oxides[0] == "SiO2", "Oxide order")
    results = []
    for r in rows:
        key = r["sample"]
        note = r["footnote"]
        if note:
            kind, source = FOOTNOTES[note]
        else:
            suffix = int(key[3:])
            kind = "Whole rock, pyroclastic flow" if suffix == 2140 else "Whole rock, scoria"
            source = "Tarōbō " + ("north wall" if suffix <= 2140 else "south wall")
        step = D("0.05")
        silica, total, norm = map(D, (r["SiO2"], r["total_print"], r["norm_silica_print"]))
        so3 = D(c["so3_note5"]) if note == "5" else None
        for addition in ([None, so3] if so3 else [None]):
            rest = sum(D(r[o]) for o in oxides[1:]) + (addition or 0)
            half = step * (len(oxides) - 1) + (D("0.005") if addition else 0)
            s0, s1 = max(silica-step, total-step-rest-half), min(silica+step, total+step-rest+half)
            require(s0 < s1, "Oxides inconsistent with the total")
            lower = 100*s0 / min(total+step, s0+rest+half)
            upper = 100*s1 / max(total-step, s1+rest-half)
            compatible = max(lower, norm-step) < min(upper, norm+step)
            results.append(dict(sample=key, horizon=r["horizon"], material=kind, source=source,
                                SO3_added=addition or "", total_calc=silica+rest, total_print=total,
                                difference=silica+rest-total, silica_norm_from_print=round(100*silica/total, 4),
                                feasible_min=round(lower, 4), feasible_max=round(upper, 4),
                                silica_norm_print=norm, consistent=compatible))
    return results


def dms(raw):
    return tuple(d + m/60 + s/3600 for d, m, s in raw)


def local_checks(c, sites):
    kml = records()
    points = {r["mark"]: r for r in read_csv(POINTS)}
    gs = {r["site_id"]: r for r in read_csv(GSJ)}
    hs = {int(r["loc_id"]): r["measured_axis_cm"] for r in read_csv(HS) if r["loc_id"]}
    groups = {
        "KML": [(str(i), r["site"], kml_ll(r), literal(r, "A"), hs.get(i, "")) for i, r in kml.items()],
        "GSJ": [(i, r["locality"], kml_ll(r), r["trial_cm"], r["surviving_hoei_cm"]) for i, r in gs.items()
                if r["working_use"] != "unlisted"],
        "1984": [(m, r["paired_panel"], kml_ll(r), r["reading"],
                  points[r["paired_panel"]]["reading"] if r["paired_panel"] else "")
                 for m, r in points.items() if m.startswith("B")],
    }
    rows = []
    for key in SITES:
        ll = sites[key]
        for source, inventory in groups.items():
            match = sorted((distance(ll, item[2]), *item) for item in inventory)
            for rank, (metres, other, name, _, a, whole) in enumerate(match, 1):
                if rank <= 3 or metres <= 1000:
                    rows.append(dict(card=key, comparison=source, rank=rank, key=other,
                                     name_or_panel=name, metres=round(metres, 2), a_field=a,
                                     sequence_or_HS_cm=whole))
    cb = dms(c["CB18_dms"])
    guide = dms(c["stop2_dms"])
    positions = {
        "KML 2": kml_ll(kml[2]), "GSJ 011130-1": kml_ll(gs["011130-1"]),
        "TK07 Fig. 1": sites["B10"], "JA96 CB18": TO_WGS84.transform(*cb), "JA96 modern": cb,
        "YA16 Stop 2": guide, "YA16 Tokyo": TO_WGS84.transform(*guide),
        "1984 B055": kml_ll(points["B055"]), "1984 B057": kml_ll(points["B057"]),
    }
    tarobo = [dict(source=k, longitude=round(xy[0], 7), latitude=round(xy[1], 7),
                   kml2_m=round(distance(xy, positions["KML 2"]), 2),
                   gsj_m=round(distance(xy, positions["GSJ 011130-1"]), 2),
                   b055_m=round(distance(xy, positions["1984 B055"]), 2),
                   b057_m=round(distance(xy, positions["1984 B057"]), 2))
              for k, xy in positions.items()]
    return rows, tarobo



def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build():
    for path, sha in DIGESTS.items():
        require(digest(path) == sha, f"Inspect changed data at {path}")
    c = json.loads((SOURCE / "controls.json").read_text(encoding="utf-8"))
    hashes = source_hashes()
    sites, positions, trials, settings = register(c, hashes)
    neighbours, tarobo = local_checks(c, sites)
    output = {
        OUTPUT / "positions.csv": as_csv(positions),
        OUTPUT / "alternatives.csv": as_csv(trials),
        OUTPUT / "registration.csv": as_csv(settings),
        OUTPUT / "comparisons.csv": as_csv(neighbours),
        OUTPUT / "tarobo.csv": as_csv(tarobo),
        OUTPUT / "graphic-depths.csv": as_csv(section_readings(c)),
        OUTPUT / "chemistry-check.csv": as_csv(chemistry(c)),
    }
    residuals = [v["withheld_m"] for v in positions if v["anchor"]]
    reference = [v["difference_m"] for v in positions if not v["anchor"] and v["difference_m"] != ""]
    orig = positions[0]
    ll = (orig["longitude"], orig["latitude"])
    receipt = dict(
        hashes={str(p.relative_to(ROOT)): v for p, v in DIGESTS.items()},
        GSJ={f: hashes[f] for f in ["gsj_openfile_702_1.xlsx", "Fuji_craters.zip", "shirotsuka-dem.csv",
                                     "figure-3-left.jpeg", "figure-3-right.jpeg", "column-17.png"]},
        KML={KMZ: SOURCES[KMZ]},
        anchors=list(ANCHORS),
        map="Fig. 1. Rotate clockwise 90 degrees to 1317 × 932. Zero-based pixel centres.",
        position="WGS84 from a four-parameter similarity in EPSG 32654",
        withheld_rms_m=round(math.sqrt(math.fsum(x*x for x in residuals) / len(residuals)), 2),
        withheld_max_m=max(residuals),
        untrained_comparisons=len(reference), untrained_max_m=max(reference),
        printed_176_m=round(distance(ll, (orig["f_value"], orig["e_value"])), 2),
        literal_west_minimum_m=round(min(
            distance(sites[v["card"]], (-v["f_value"], v["e_value"]))
            for v in positions if v["anchor"]), 1),
        chemistry="Kaneko et al. Table 1. Major oxide wt%, FeO* as printed. No A analysis.",
        tables_sha256={p.name: sha256(body).hexdigest() for p, body in output.items()},
    )
    output[OUTPUT / "provenance.json"] = json_bytes(receipt)
    return output


def native(papers):
    """Authenticate the PDF editions, image streams, map symbols and read contacts."""
    c = json.loads((SOURCE / "controls.json").read_text(encoding="utf-8"))
    for name, path in papers.items():
        require(digest(path) == c["papers"][name]["sha256"], f"Unexpected {name} edition")
    images = {}
    with TemporaryDirectory() as directory:
        for source, (book, page, index, w, h, kind, expected) in c["streams"].items():
            if book not in papers:
                continue
            prefix = Path(directory) / source
            subprocess.run(["pdfimages", "-f", str(page), "-l", str(page),
                            "-j" if kind == "jpg" else "-png", str(papers[book]), str(prefix)],
                           check=True, capture_output=True)
            suffix = "jpg" if kind == "jpg" else "png"
            f = Path(f"{prefix}-{index:03d}.{suffix}")
            im = Image.open(f).convert("L")
            images[source] = im
            if expected.endswith(".jpeg"):
                expected = digest(FOLDER / expected)
            actual = digest(f) if kind == "jpg" else sha256(im.tobytes()).hexdigest()
            require(actual == expected and im.size == (w, h), f"Check {source} image")
    if "TK07" in papers:
        chart = images["TK07-map"].transpose(Image.Transpose.ROTATE_270)
        for key, (x, y) in c["map_controls"]["positions"].items():
            i, j = round(x), round(y)
            region = chart.crop((i-3, j-3, i+4, j+4))
            count = sum(region.histogram()[:85])
            require(count >= 43, f"Map symbol moved at {key}")
    for _, series, x, top, bottom in c["readings"]:
        if series not in images:
            continue
        im = images[series]
        for y in (top, bottom):
            clip = im.crop((x-3, round(y)-2, x+4, round(y)+3))
            if series == "KA14-2c":
                require(clip.getextrema()[0] < 190 and clip.getextrema()[1] > 230, "Check grey boundary")
            else:
                require(sum(clip.histogram()[:135]) >= 4, f"Missing line at {series}, {x}, {y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    for name in ["tk07", "ja96", "ka14", "ya16"]:
        parser.add_argument("--"+name, type=Path)
    args = vars(parser.parse_args())
    verify = args.pop("verify")
    outputs = build()
    native({k.upper(): p for k, p in args.items() if p})
    for path, body in outputs.items():
        if verify:
            require(path.read_bytes() == body, f"Stale southern-trench review at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
    print("Checked 20 southern sections and 22 analytical rows. No additional Ho-Ia measurement.")


if __name__ == "__main__":
    main()
