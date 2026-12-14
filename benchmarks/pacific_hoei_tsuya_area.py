"""Test Tsuya's Table III by direct arithmetic and independent contour readings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pyproj import Geod
from scipy import ndimage as ndi, optimize, stats
from shapely.geometry import LineString, Point, Polygon, box

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_baba_map import rounded
from benchmarks.pacific_hoei_miyaji import as_csv, require
from benchmarks.pacific_hoei_tsuya import FILES, SITES, ledger, save
from benchmarks.pacific_hoei_tsuya_terrain import (
    DIGESTS, FIG4, OUTPUT, SOURCE, TERRAIN, TRACE, check, controls, lonlat, page, positions, seed,
)

TABLE = SOURCE/"table-iii.csv"
HASHES = DIGESTS | {
    TABLE: "f927963819e62548651e476cfa0c75b55825d15272cac8e807060ebf7cc3888a",
    SITES: FILES[SITES],
}
BESSEL = Geod(ellps="bessel")
SCALES = ("graticule", "centre", "full")
LOCAL = ("affine", "no_lake", "shore", "similarity", "bar")
BREAKS = (5., 4., 3., 2., 1., .10, .05, .0)


def published():
    rows = read_csv(TABLE)
    require([r["division"] for r in rows] ==
            ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "I–V", "VI–VIII", "I–VIII"],
            "Check band order")
    mean = np.array([float(r["mean_m"]) for r in rows[:8]])
    area = np.array([int(r["area_1000m2"]) for r in rows])
    volume = np.array([int(r["volume_1000m3"]) for r in rows])
    for items in (area, volume):
        require(items[:5].sum() == items[8] and items[5:8].sum() == items[9]
                and items[8]+items[9] == items[10], "Table III grouping changed")
    return rows[:8], mean, area[:8]/1000, volume[:8]/1.e6


def arithmetic():
    bands, mean, area, volume = published()
    for i, row in enumerate(bands):
        product = area[i]*mean[i]/1000
        yield dict(division=row["division"], inner_m=BREAKS[i-1] if i else "", outer_m=BREAKS[i],
                   mean_m=mean[i], band_km2=area[i], enclosed_km2=rounded(area[:i+1].sum(), 3),
                   volume_km3=volume[i], direct_km3=rounded(product, 9),
                   difference_m3=rounded(1.e9*(product-volume[i]), 1))


def acid(meta):
    text = meta["table_iii_acidic"]
    _, _, area, volume = published()
    for name, first in [("V", 4), ("I–V", 0)]:
        total = volume[first:5].sum()
        support = area[first:5].sum()
        estimate = support*text["assumed_cm"]/100/1000
        yield dict(support=name, area_km2=rounded(support, 3), mean_cm=text["assumed_cm"],
                   all_km3=rounded(total, 6), acidic_km3=rounded(estimate, 8),
                   acidic_share_percent=rounded(100*estimate/total, 4),
                   matches_printed=bool(np.isclose(estimate, text["volume_1000m3"]/1.e6)))


def strokes(proof, rec):
    """Position of the strongest long dark stroke in each thin strip."""
    plane = proof if rec["axis"] == "lon" else proof.T
    middle, start, end = rec["window"]
    ranges = np.linspace(start, end, 12).astype(int)
    marks = []
    for first, last in zip(ranges[:-1], ranges[1:], strict=True):
        region = plane[first:last, middle-20:middle+21]
        dark = ndi.gaussian_filter1d(region, 9, axis=1)-region
        signal = np.mean(np.clip(dark, -20, 45), axis=0)
        marks.append([(first+last)//2, middle-20+int(signal.argmax())])
    return marks


def verify_source(article, fig):
    page(article, 24)
    page(article, 25)
    proof = page(article, 14).astype(np.float32)
    for record in fig["inferred_graticule"]:
        require(strokes(proof, record) == record["strokes"], "Check Figure 2 graticule picks")
    for tick in fig["scale_20km_x"]:
        segment = proof[2090:2137, tick-7:tick+8]
        require(abs(int((segment < 196).sum(axis=0).argmax())-7) <= 1, "Check 20 km bar")


def graticule(fig):
    """Infer four lines. The paper omits grid coordinates and explicit projection."""
    results = []
    for r in fig["inferred_graticule"]:
        s, z = np.asarray(r["strokes"]).T
        slope, intercept, _, _ = stats.theilslopes(z, s, method="joint")
        keep = abs((slope*s+intercept)-z) <= 5
        require(keep.sum() >= 8, "Too few coherent grid marks")
        m, b = np.polyfit(s[keep], z[keep], 1)
        results.append(dict(axis=r["axis"], value=r["value"], slope=rounded(m, 10),
                            intercept=rounded(b, 8), used=int(keep.sum()),
                            rejected=" ".join(map(str, 1+np.flatnonzero(~keep))),
                            max_retained_residual_px=rounded(max(abs((m*s[keep]+b)-z[keep])), 3)))
    return results


def dms(v):
    return v[0]+v[1]/60+v[2]/3600


def native(pixels, frame):
    return (np.asarray(pixels, float)+.5)/frame["factor"]-.5+frame["origin"]


def planar_lines(lines):
    return {r["value"]: np.array([r["slope"], r["intercept"]]) for r in lines}


def geographic(xy, lines):
    x, y = np.asarray(xy).T
    west, east = (np.polyval(lines[n], y) for n in (139, 140))
    south, north = (np.polyval(lines[n], x) for n in (35, 36))
    return 139+(x-west)/(east-west), 35+(south-y)/(south-north)


def west_of(polygon, meridian, lines):
    """An interpolated meridian is straight in this grid model."""
    m, b = lines[139]+(lines[140]-lines[139])*(meridian-139)
    west = Polygon([(0, 0), (b, 0), (m*3000+b, 3000), (0, 3000)])
    result = polygon.intersection(west)
    require(result.geom_type == "Polygon" and not result.is_empty, "Check meridian clipping")
    return result


def km2(longitude, latitude, geod):
    return abs(geod.polygon_area_perimeter(longitude, latitude)[0])/1.e6


def regional_area(polygon, lines, mode, fig):
    if mode == "graticule":
        return km2(*geographic(polygon.exterior.coords, lines), BESSEL)
    count = np.ptp(fig["scale_20km_x"]) if mode == "centre" else fig["scale_width_alt"]
    return polygon.area*(20/count)**2


def contours(frame):
    wedge = Polygon(native(frame["north"]+frame["south"][::-1], frame))
    closed = {k: Polygon(native(v+[frame["north"][0]], frame)) for k, v in frame["levels_cm"].items()}
    require(wedge.is_valid and all(p.is_valid for p in closed.values()), "Check Figure 2 lines")
    return wedge, closed


def meridians(meta, lines):
    f = meta["fig2"]
    x0, x1 = f["tokyo_text_x"]
    return dict(historical_reference=dms(meta["tokyo"]["datum_dms"]), west_test=139.70, central=139.75,
                east_test=139.80, text_left=geographic((x0, f["tokyo_text_y"]), lines)[0],
                text_right=geographic((x1, f["tokyo_text_y"]), lines)[0], next_degree=140.)


def regional_tests(meta, linefits, trace):
    lines = planar_lines(linefits)
    fig = meta["fig2"]
    _, mean, area, volume = published()
    for key in ("fig2", "fig2_second"):
        wedge, rings = contours(trace[key])
        for mode in SCALES:
            def extent(meridian):
                return regional_area(west_of(wedge, meridian, lines), lines, mode, fig)

            complete = optimize.brentq(lambda u: extent(u)-area.sum(), 139.55, 140.02)
            final = optimize.brentq(lambda u: extent(u)-area[-1], 139.55, 140.02)
            for name, meridian in meridians(meta, lines).items():
                outer = extent(meridian)
                capped = {k: regional_area(west_of(p, meridian, lines), lines, mode, fig) for k, p in rings.items()}
                band = outer-capped["5"]
                alternate = volume[:-1].sum()+mean[-1]*(outer-area[:-1].sum())/1000
                yield dict(reader=key, scale=mode, cap=name, longitude=rounded(meridian, 7),
                           ten_cm_km2=rounded(capped["10"], 3) if "10" in rings else "",
                           five_cm_km2=rounded(capped["5"], 3), wedge_km2=rounded(outer, 3),
                           outer_band_km2=rounded(band, 3), cap_only_km3=rounded(alternate, 7),
                           lon_to_match_all=rounded(complete, 6), lon_to_match_eighth_as_all=rounded(final, 6))


def second_control(frame):
    """Repeat the other reader's simpler check in its own coordinate frame."""
    _, _, area, _ = published()
    wedge = Polygon(frame["north"]+frame["south"][::-1])
    five = Polygon(frame["levels_cm"]["5"])
    for scale, (dx, dy) in zip(("bar", "grid"), frame["scales_px_per_km"], strict=True):
        def extent(x):
            return wedge.intersection(box(0, 0, x, 2000)).area/(dx*dy)

        for name, target in (("all", area.sum()), ("VIII", area[-1])):
            x = optimize.brentq(lambda r: extent(r)-target, 500, 1310)
            selected = {f"area_x{v}_km2": rounded(extent(v), 3) for v in frame["control_x"]}
            yield dict(scale=scale, cumulative_target=name, x_for_target=rounded(x, 2),
                       longitude_for_target=rounded(139+(x-358)/887, 6),
                       five_cm_km2=rounded(five.area/(dx*dy), 3), **selected)


def inset(fig, linefits, trace):
    """A common level to check transfer between Figures 2 and 4."""
    lines = planar_lines(linefits)
    _, _, printed, _ = published()
    view = trace["fig2_inset"]
    wedge, rings = contours(trace["fig2"])
    side = view["sides"]
    for closure, outer in (("chord", []), ("north", side[1:]), ("south", side[:1]), ("both", side)):
        poly = Polygon(native(view["open_arc_1m"]+outer, view))
        require(poly.is_valid, "Check Figure 2 inner closure")
        for mode in SCALES:
            yield dict(closure=closure, scale=mode, one_m_km2=rounded(regional_area(poly, lines, mode, fig), 3),
                       printed_km2=rounded(sum(printed[:5]), 3),
                       one_outside_ten_cm_pct=rounded(poly.difference(rings["10"]).area/poly.area*100, 5),
                       ten_outside_five_cm_pct=rounded(rings["10"].difference(rings["5"]).area/rings["10"].area*100, 5),
                       five_outside_wedge_pct=rounded(rings["5"].difference(wedge).area/rings["5"].area*100, 5))


def local_tests(fig, trace):
    info = seed(fig)
    fits = json.loads(TERRAIN.read_bytes())["fits"]
    raw = {int(k): native(v, trace) for k, v in trace["levels_m"].items()}
    _, _, printed, _ = published()
    for closure, extra in {"chord": None, **fig["crater_symbols"]}.items():
        rings = {k: Polygon(p if extra is None else np.vstack([p, extra])) for k, p in raw.items()}
        require(all(p.is_valid for p in rings.values()), "Check proximal line closure")
        for mode in LOCAL:
            for level, p in rings.items():
                if mode == "bar":
                    area = p.area*(4/np.ptp(fig["bar_4000m_x"]))**2
                else:
                    cells = positions(fits[mode]["beta"], info, np.asarray(p.exterior.coords))
                    points = np.array([lonlat(cell) for cell in cells])
                    area = km2(*points.T, GEOD)
                high = rings.get(level+1)
                spill = high.difference(p).area/high.area if high is not None else 0.
                yield dict(closure=closure, transfer=mode, thickness_m=level, area_km2=rounded(area, 4),
                           published_km2=rounded(printed[:6-level].sum(), 3),
                           higher_outside_percent=rounded(spill*100, 5))


def local_distances(fig, trace):
    """Measure in the map plane. The sign can depend on closing the crater end."""
    lines = {int(k): native(v, trace) for k, v in trace["levels_m"].items()}
    scale = 4000./np.ptp(fig["bar_4000m_x"])
    marks = {r["number"]: r for r in read_csv(FIG4)}
    for row in ledger(marks):
        mark = marks.get(row["number"])
        if not mark:
            continue
        origin = Point(float(mark["x"]), float(mark["y"]))
        distances = {}
        uncertain, conflicts, historic = [], [], []
        for level, xy in lines.items():
            inner = Polygon(xy).covers(origin)
            length = LineString(xy).distance(origin)*scale
            distances[f"inside_{level}m_signed_m"] = rounded(length if inner else -length, 1)
            if any(Polygon(np.vstack([xy, p])).covers(origin) != inner for p in fig["crater_symbols"].values()):
                uncertain.append(str(level))
                continue
            for cm, errors in ((row["both_fig4_cm"], conflicts), (row["historical_from_cm"], historic)):
                if cm != "" and ((inner and cm < level*100) or (not inner and cm > level*100)):
                    errors.append(str(level))
        yield dict(number=row["number"], both_fig4_cm=row["both_fig4_cm"], historical_cm=row["historical_from_cm"],
                   **distances, closure_sensitive_m=" ".join(uncertain),
                   paired_conflicts_m=" ".join(conflicts), historical_conflicts_m=" ".join(historic))


def recombined(local, regional):
    """Apply original means to alternative enclosed areas. No new thinning law."""
    bands, mean, area, _ = published()
    modes = ["chord", "I", "II", "III"]
    for closure in modes:
        for transfer in LOCAL:
            inner = [r["area_km2"] for r in local if r["closure"] == closure and r["transfer"] == transfer]
            for rec in regional:
                if rec["reader"] != "fig2" or rec["cap"] not in ("historical_reference", "west_test", "east_test", "next_degree"):
                    continue
                cumulative = inner[::-1]+[rec[k] for k in ("ten_cm_km2", "five_cm_km2", "wedge_km2")]
                annular = np.diff([0., *cumulative])
                require(len(annular) == 8 and (annular > 0).all(), "Check band areas")
                terms = mean*annular/1000.
                yield dict(closure=closure, local=transfer, regional=rec["scale"], cap=rec["cap"],
                           **{r["division"]+"_km3": rounded(t, 7) for r, t in zip(bands, terms, strict=True)},
                           sum_km3=rounded(terms.sum(), 7), original_km3=rounded((mean*area).sum()/1000, 7))


def build(article=None):
    check(HASHES)
    meta = controls()
    trace = json.loads(TRACE.read_bytes())
    if article:
        verify_source(article, meta["fig2"])
    grid = graticule(meta["fig2"])
    regional = list(regional_tests(meta, grid, trace))
    local = list(local_tests(meta["fig4"], trace["fig4"]))
    outputs = {
        "bands.csv": list(arithmetic()), "acidic-volume.csv": list(acid(meta)),
        "graticule.csv": grid, "regional-area.csv": regional, "local-area.csv": local,
        "contour-checks.csv": list(local_distances(meta["fig4"], trace["fig4"])),
        "second-reader.csv": list(second_control(trace["fig2_second"])),
        "regional-inset.csv": list(inset(meta["fig2"], grid, trace)),
        "volume-sensitivity.csv": list(recombined(local, regional)),
    }
    files = {OUTPUT/name: as_csv(items) for name, items in outputs.items()}
    receipt = dict(paper=meta["paper"], sources_sha256={p.name: h for p, h in HASHES.items()},
                   outputs_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()},
                   tokyo=meta["tokyo"], text=meta["table_iii_acidic"])
    files[OUTPUT/"area-provenance.json"] = json_bytes(receipt)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path)
    args = parser.parse_args()
    save(build(args.article), args.verify)


if __name__ == "__main__":
    main()
