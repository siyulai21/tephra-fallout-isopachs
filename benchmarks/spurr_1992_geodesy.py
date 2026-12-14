"""Coordinates, native-plate checks and independent topographic tests for Crater Peak."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, degrees, hypot

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer

from benchmarks.european_airfall import read_csv
from benchmarks.spurr_1992_context import EAST, NORTH, SOURCE, SOUTH, WEST

GEOD = Geod(ellps="WGS84")
OLD = Geod(ellps="clrk66")
UTM = Transformer.from_crs(4267, 26706, always_xy=True)
# EPSG:1176 (NAD27 to WGS 84 (7)), Alaska onshore. Three-parameter
# transformation used as an independent scale/sign test, never as fallback.
THREE_PARAMETER = Transformer.from_pipeline(
    "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
    "+step +proj=cart +ellps=clrk66 +step +proj=helmert +x=-5 +y=135 +z=172 "
    "+step +inv +proj=cart +ellps=WGS84 +step +proj=unitconvert +xy_in=rad +xy_out=deg"
)
FIGURE = {1: 8, 3: 11, 5: 16}
MONTH = {8: "june", 11: "august", 16: "september"}
PREFIX = {8: "J", 11: "A", 16: "S"}
COUNT = {8: 10, 11: 51, 16: 56}
# Withhold both disputed June marks together in every station prediction.
# The second fit omits conspicuous discrepancies affecting other predictions.
JUNE_PAIR = {(8, 2), (8, 3)}
SECOND_PASS = JUNE_PAIR | {(11, 47), (16, 3), (16, 51), (16, 53), (16, 54)}


def key(figure, number):
    return f"CP92-{PREFIX[figure]}-{number:02d}"


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


@lru_cache(maxsize=1)
def grid():
    # Explicit path. A missing grid must fail, including on systems that
    # silently fall back to a three-parameter or a ballpark transformation.
    return Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f'+step +proj=hgridshift +grids="{SOURCE / "us_noaa_alaska.tif"}" '
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )


def modern(point):
    """NAD27 to NAD83. Use coincident WGS 84 at survey resolution (EPSG:1188)."""
    return grid().transform(*point, errcheck=True)


def old(point):
    return grid().transform(*point, direction="INVERSE", errcheck=True)


def decimal(s):
    fields = [int(v) for v in s.split()]
    if len(fields) not in (2, 3) or not (0 <= fields[1] < 60) or not 0 <= fields[-1] <= 60:
        raise ValueError(f"Unexpected DMS {s}")
    return sum(v / 60**k for k, v in enumerate(fields))


def roundoff(lonlat, record):
    """Maximum corner of the half-last-printed-unit rectangle, in metres."""
    dx, dy = (0.5 / 60**(len(record[axis].split())-1)
              for axis in ("west_dms_nad27", "north_dms_nad27"))
    x, y = lonlat
    return max(OLD.inv(x, y, x+i*dx, y+j*dy)[2] for i in (-1, 1) for j in (-1, 1))


def markers():
    rows = read_csv(SOURCE / "markers.csv")
    groups = defaultdict(dict)
    for row in rows:
        group = groups[int(row["figure"]), row["panel"]]
        n = int(row["station"])
        if n in group:
            raise ValueError("Duplicated plate symbol in a panel")
        group[n] = row
    return groups


def positions():
    result = {}
    for r in read_csv(SOURCE / "positions.csv"):
        fig = FIGURE[int(r["table"])-1]
        n = int(r["station"])
        if ((fig, n) in result or n < 1 or n > COUNT[fig]
                or r["pdf_page"] != str({8: 31, 11: 34, 16: 37}[fig])):
            raise ValueError(f"Station address changed in {r}")
        if r["west_dms_nad27"].endswith(" 60") != ((fig, n) == (11, 23)):
            raise ValueError(f"Unreviewed sexagesimal carry in {r}")
        result[fig, n] = (r, (-decimal(r["west_dms_nad27"]), decimal(r["north_dms_nad27"])))
    if len(result) != sum(COUNT.values()):
        raise ValueError("Incomplete coordinate tables")
    return result


def join(figure, station):
    return 5-station if (figure, station) in JUNE_PAIR else station


def align(source, target):
    """Least squares direct similarity in complex east + i*north coordinates."""
    x = source - source.mean()
    y = target - target.mean()
    factor = np.vdot(x, y) / np.vdot(x, x).real
    return factor, target.mean() - factor * source.mean()


def plate_checks(pos):
    """Two fixed control lists per panel, with the candidate always left out."""
    out = {}
    for (fig, panel), group in markers().items():
        nums = sorted(group)
        plotted = np.array([complex(float(group[n]["x_pt"]), -float(group[n]["y_pt"])) for n in nums])
        projected = np.array([complex(*UTM.transform(*pos[fig, join(fig, n)][1])) for n in nums])
        for i, n in enumerate(nums):
            r = group[n]
            full, bare = pos[fig, join(fig, n)][1], pos[fig, n][1]
            fits = []
            for excluded in (JUNE_PAIR, SECOND_PASS):
                ok = np.array([k != n and (fig, k) not in excluded for k in nums])
                factor, shift = align(plotted[ok], projected[ok])
                pred = factor * plotted[i] + shift
                point = UTM.transform(pred.real, pred.imag, direction="INVERSE", errcheck=True)
                fits.append((point, int(ok.sum()), factor, OLD.inv(*point, *full)[2]))
            p_all, _, _, d_all = fits[0]
            p, controls, multiplier, error = fits[1]
            x, y = modern(p)
            nearest = min(nums, key=lambda k: OLD.inv(*p, *pos[fig, join(fig, k)][1])[2])
            out[fig, panel, n] = dict(
                id=key(fig, n), panel=panel, detail=r["detail"], drawing=r["drawing"],
                x_pt=r["x_pt"], y_pt=r["y_pt"], controls=controls,
                scale_m_pt=f"{abs(multiplier):.4f}",
                rotation_deg=f"{degrees(atan2(multiplier.imag, multiplier.real)):.3f}",
                mark_diameter_m=f"{abs(multiplier)*float(r['diameter_pt']):.1f}",
                pass1_error_m=f"{d_all:.1f}", pass1_to_pass2_m=f"{OLD.inv(*p_all, *p)[2]:.1f}",
                lon_nad27=f"{p[0]:.8f}", lat_nad27=f"{p[1]:.8f}",
                lon_wgs84=f"{x:.8f}", lat_wgs84=f"{y:.8f}",
                literal_error_m=f"{OLD.inv(*p, *bare)[2]:.1f}",
                adopted_error_m=f"{error:.1f}", nearest_adopted=key(fig, nearest),
            )
    if len(out) != 119:
        raise ValueError("Expected 117 markers plus both repeated September markers")
    return out


@dataclass(frozen=True)
class Station:
    figure: int
    number: int
    original: tuple
    chosen: tuple
    corrected: tuple
    panel: dict

    @property
    def id(self):
        return key(self.figure, self.number)

    @property
    def plot(self):
        return tuple(float(self.panel[k]) for k in ("lon_wgs84", "lat_wgs84"))


def stations(pos, checks):
    for (fig, n), (_, literal) in sorted(pos.items()):
        observed = pos[fig, join(fig, n)][1]
        panels = [r for (k, _, j), r in checks.items() if (k, j) == (fig, n)]
        scale_best = min(panels, key=lambda r: float(r["scale_m_pt"]))
        yield Station(fig, n, literal, observed, modern(observed), scale_best)


def station_row(s, pos, vent):
    j = join(s.figure, s.number)
    source = pos[s.figure, j][0]
    x, y = s.corrected
    az, _, rng = GEOD.inv(*vent, x, y)
    alt = THREE_PARAMETER.transform(*s.chosen)
    return dict(
        id=s.id, printed_station=s.number, position_table=source["table"], position_row=j,
        literal_lon_nad27=f"{s.original[0]:.8f}", literal_lat_nad27=f"{s.original[1]:.8f}",
        adopt_lon_nad27=f"{s.chosen[0]:.8f}", adopt_lat_nad27=f"{s.chosen[1]:.8f}",
        row_change_m=f"{OLD.inv(*s.original, *s.chosen)[2]:.1f}",
        dms_roundoff_m=f"{roundoff(s.chosen, source):.1f}",
        lon_wgs84=f"{x:.8f}", lat_wgs84=f"{y:.8f}",
        datum_shift_m=f"{distance(s.chosen, s.corrected):.2f}",
        three_parameter_gap_m=f"{distance(alt, s.corrected):.2f}",
        round_trip_mm=f"{1000*OLD.inv(*s.chosen, *old(s.corrected))[2]:.5f}",
        vent_range_km=f"{rng/1000:.3f}", vent_bearing_deg=f"{az%360:.2f}",
        panel=s.panel["panel"], map_gap_m=s.panel["adopted_error_m"],
    )


def windows():
    """Locate centres and stroke widths in the native B2139 plate at PDF p. 88."""
    with Image.open(SOURCE / "usgs-b2139-p082.png") as image:
        if image.size != (3250, 4325):
            raise ValueError("Changed Bulletin page resolution")
        a = np.asarray(image.convert("L"))
    found = {}
    for r in read_csv(SOURCE / "vent-windows.csv"):
        left, top, right, bottom = (int(r[k]) for k in ("left", "top", "right", "bottom"))
        axis = {"x": 0, "y": 1}[r["measure"]]
        mask = (a[top:bottom, left:right] < 96).mean(axis=axis) > .65
        idx = np.flatnonzero(mask) + (left if axis == 0 else top)
        if not 3 <= len(idx) <= 16 or not np.all(np.diff(idx) == 1):
            raise ValueError(f"Review native tick or symbol at {r['name']}")
        found[r["name"]] = (float(idx.mean()), len(idx))
    return found


def vent_estimate(strokes):
    """Interpolate the cross between tick rows, correcting for page shear."""
    p = {k: v[0] for k, v in strokes.items()}
    x, y = p["cross_X"], p["cross_Y"]
    frac = lambda u, a, b: (u-a)/(b-a)
    meridian = frac(p["meridian_15"], p["edge_W_top"], p["edge_E_top"])
    # At the two tick rows, express the horizontal cross position as fraction
    # of the frame. Interpolate latitude between the left and right tick centres.
    def row(deg):
        f = frac(x, p[f"edge_W_{deg}"], p[f"edge_E_{deg}"])
        return f, (1-f)*p[f"parallel_{deg}_W"] + f*p[f"parallel_{deg}_E"]
    upper, y16 = row(16)
    lower, y15 = row(15)
    north = frac(y, y15, y16)
    east = frac(north*upper + (1-north)*lower, meridian, 1.0)
    return -152.25 + east/12, 61.25 + north/60


def vent_audit():
    strokes = windows()
    p = {k: v[0] for k, v in strokes.items()}
    center = vent_estimate(strokes)
    adopted = modern(center)
    span_km = (p["bar_km2"] - p["bar_zero"])/2
    span_mi = (p["bar_mi2"] - p["bar_zero"])/3.218688
    # Standalone scale check without east edge or right-hand latitude tick.
    g = (-152.25, 61 + 16/60)
    west = (p["cross_X"]-p["meridian_15"])*1000/span_km
    north = (p["parallel_16_W"]-p["cross_Y"])*1000/span_km
    via_scale = OLD.fwd(*g, degrees(np.arctan2(west, north)), hypot(west, north))[:2]
    alternative = modern(via_scale)
    edge = [(a, p["cross_X"] + a*strokes["cross_X"][1]/2,
             p["cross_Y"] + b*strokes["cross_Y"][1]/2) for a in (-1, 1) for b in (-1, 1)]
    corners = [modern(vent_estimate({**strokes, "cross_X": (x, 0), "cross_Y": (y, 0)}))
               for _, x, y in edge]
    return dict(
        accepted_lonlat=[round(x, 9) for x in adopted],
        cross_lonlat_nad27=[round(x, 9) for x in center],
        source_strokes_px={k: dict(center=v[0], width=v[1]) for k, v in strokes.items()},
        bar_px_per_km=round(span_km, 4), miles_bar_px_per_km=round(span_mi, 4),
        scale_only_lonlat=[round(x, 9) for x in alternative],
        scale_only_gap_m=round(distance(alternative, adopted), 2),
        cross_corner_radius_m=round(max(distance(a, adopted) for a in corners), 2),
        datum_shift_m=round(distance(center, adopted), 2),
        three_parameter_gap_m=round(distance(THREE_PARAMETER.transform(*center), adopted), 2),
        three_parameter_lonlat=[round(t, 9) for t in THREE_PARAMETER.transform(*center)],
        caveat="The cross is approximate. Stroke and scale checks exclude field and base-map errors.",
    )


# Heights from the comments columns (feet), checked independently of the map.
HEIGHT_FT = {
    (11, 1): 2300, (11, 3): 5000, (11, 4): 3700, (11, 10): 2600, (11, 14): 2300,
    (11, 15): 1600, (16, 1): 7750, (16, 2): 5540, (16, 3): 4100, (16, 5): 5800,
    (16, 8): 740,
}


def gazetteer():
    return {r["feature_id"]: (r["feature_name"], (float(r["prim_long_dec"]), float(r["prim_lat_dec"])))
            for r in read_csv(SOURCE / "gnis.csv")}


def nearest(rows, point):
    return min((distance(r.corrected, point), r.id) for r in rows)


def place_checks(items, vent):
    for ref, (name, point) in gazetteer().items():
        x, y = point
        az, _, rng = GEOD.inv(*vent, x, y)
        row = dict(gnis=ref, name=name, lon=x, lat=y,
                   vent_range_km=f"{rng/1000:.3f}", bearing_deg=f"{az%360:.1f}")
        for fig, month in MONTH.items():
            gap, ident = nearest([r for r in items if r.figure == fig], point)
            row[f"{month}_id"] = ident
            row[f"{month}_km"] = f"{gap/1000:.3f}"
        yield row


def neighbours(items):
    """Every station's nearest registered position in each event, including its own."""
    for s in items:
        result = dict(id=s.id)
        for fig, month in MONTH.items():
            candidates = [r for r in items if r.figure == fig and r.id != s.id]
            gap, ident = nearest(candidates, s.corrected)
            result[f"{month}_id"] = ident
            result[f"{month}_km"] = f"{gap/1000:.3f}"
        yield result


def modern_terrain():
    z = np.load(SOURCE / "spurr-elevation.npy", allow_pickle=False)
    if z.shape != (SOUTH-NORTH, EAST-WEST) or not np.isfinite(z).all() or z.min() < -10:
        raise ValueError("Review source elevation grid and voids")
    return z


def elevation(z, point):
    """Nearest cell, plus min/max of cell centres in illustrative search radii."""
    x, y = point
    u, v = (153+x)*3600-WEST-.5, (62-y)*3600-NORTH-.5
    ny, nx = z.shape
    if not (20 <= u < nx-20 and 10 <= v < ny-10):
        return {}
    dx = OLD.inv(x, y, x+1/3600, y)[2]
    dy = OLD.inv(x, y, x, y+1/3600)[2]
    i, j = round(u), round(v)
    window = z[j-10:j+11, i-20:i+21] / .3048
    xs, ys = np.meshgrid((np.arange(i-20, i+21)-u)*dx, (np.arange(j-10, j+11)-v)*dy)
    d = np.hypot(xs, ys)
    result = dict(dem_ft=round(float(z[j, i])/.3048))
    for radius in (100, 250):
        near = window[d <= radius]
        result.update({f"min_{radius}m_ft": round(float(near.min())),
                       f"max_{radius}m_ft": round(float(near.max()))})
    return result


# CRS parameters of USGS HTMC Tyonek B-6 GeoTIFF 360027, in metres NAD27.
# This is the delivery grid for the georeferenced scan. The printed map is UTM.
TYONEK = Transformer.from_crs(
    4267, "+proj=tmerc +lat_0=61.25 +lon_0=-152.0625 +datum=NAD27 +units=m +type=crs", always_xy=True
)


def historic_pixel(point):
    x, y = TYONEK.transform(*old(point), errcheck=True)
    return (x+14303.13299771788)/5.36448, (30279.015911856623-y)/5.36448


def terrain_records(items, vent):
    z = modern_terrain()
    labels = gazetteer()
    for ident, source, target, loc in [
        ("vent", "Miller 1995", "", vent),
        ("Crater Peak summit", "GNIS 1412855", "", labels["1412855"][1]),
        ("Spurr summit", "GNIS 1414051", "", labels["1414051"][1]),
        ("Crater Peak", "Smithsonian", "", (-152-14/60, 61+16/60)),
        ("CRP", "OFR 96-70 App A assuming NAD27", 1622/.3048, modern((-152-9.33/60, 61+16.02/60))),
        ("CPK", "OFR 96-70 App A assuming NAD27", 2017/.3048, modern((-152-14/60, 61+15.8/60))),
        ("CP2", "OFR 96-70 App A assuming NAD27", 1981/.3048, modern((-152-14.51/60, 61+15.85/60))),
        *((s.id, k, HEIGHT_FT.get((s.figure, s.number), ""), p) for s in items
          for k, p in (("Table", s.corrected), ("Plate", s.plot))),
    ]:
        info = elevation(z, loc)
        if not info:
            continue
        px, py = historic_pixel(loc)
        if not (-152.25 <= old(loc)[0] <= -151.875 and 61.25 <= old(loc)[1] <= 61.5):
            px = py = None
        yield dict(id=ident, source=source, lon=f"{loc[0]:.8f}", lat=f"{loc[1]:.8f}",
                   field_ft=round(target) if target else "", **info,
                   vent_distance_m=round(distance(loc, vent)),
                   tyonek_px="" if px is None else f"{px:.2f}",
                   tyonek_py="" if py is None else f"{py:.2f}")


def seismic_controls(items, vent):
    """Compare the independent historical register and network station service."""
    table = [line.split("|") for line in (SOURCE / "av-stations.txt").read_text().splitlines()
             if line and line[0] != "#"]
    service = {r[1]: (float(r[3]), float(r[2])) for r in table}
    if set(service) != {"CP2", "CRP"}:
        raise ValueError("Review FDSN network station crosswalk")
    s2, = [s for s in items if (s.figure, s.number) == (16, 2)]
    for name, (minutes_w, minutes_n) in {"CPK": (14, 15.80), "CP2": (14.51, 15.85),
                                         "CRP": (9.33, 16.02)}.items():
        p = (-152-minutes_w/60, 61+minutes_n/60)
        q = modern(p)
        z = service.get(name)
        yield dict(station=name, historical_lon=f"{p[0]:.8f}", historical_lat=f"{p[1]:.8f}",
                   if_nad27_lon=f"{q[0]:.8f}", if_nad27_lat=f"{q[1]:.8f}",
                   registered_lon=z[0] if z else "", registered_lat=z[1] if z else "",
                   register_raw_gap_m=f"{distance(p, z):.2f}" if z else "",
                   register_if_nad27_gap_m=f"{distance(q, z):.2f}" if z else "",
                   vent_gap_if_nad27_m=f"{distance(q, vent):.2f}",
                   s2_table_gap_m=f"{distance(s2.corrected, z):.2f}" if name == "CRP" else "",
                   s2_plate_gap_m=f"{distance(s2.plot, z):.2f}" if name == "CRP" else "")
