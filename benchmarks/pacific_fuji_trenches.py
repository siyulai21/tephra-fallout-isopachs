"""Recover only missing bed thicknesses in the southern Fuji trench survey."""
import math

from benchmarks.european_airfall import accept, hold, read_csv
from benchmarks.pacific_fuji_sources import FOLDER, centre

REFERENCE = "Takada & Kobayashi (2007), doi:10.9795/bullgsj.57.329"
# Figure 3: left-to-right on the two embedded native panels.
# IDs (A/B and index) survive outside the three unit tables.
STATIONS = {
    # station, site name, OFR 702 locality if any, x of column, field description
    "A01": ("GS-FJ-1", "Shirotsuka", 176, 55, "3.1"),
    "A02": ("GS-FJ-2", "Hinokizuka", 177, 122, "3.2"),
    "A03": ("021108-03", "Tenshokyosha east", None, 191, "3.3"),
    "A04": ("GS-FJ-5", "Takahachiyama", None, 257, "3.4.1"),
    "A05": ("021121-01", "Kita-Takahachi west", None, 324, "3.4.2"),
    "A06": ("GS-FJ-5′", "Kita-Takahachi southwest", None, 392, "3.4.3"),
    "A07": ("GS-FJ-4′", "Kita-Takahachi", 179, 459, "3.4.4"),
    "A08": ("GS-FJ-4", "Hokuto-Takahachiyama", 178, 525, "3.4.5"),
    "A09": ("GS-FJ-6", "Takayama", None, 592, "3.5"),
    "A10": ("GS-FJ-14", "Minami-Garanzuka", None, 660, "3.6"),
    "B01": ("GS-FJ-7", "Asakizuka", None, 106, "3.7"),
    "B02": ("GS-FJ-8", "Higashi-Usuzuka", 180, 173, "3.8"),
    "B03": ("GS-FJ-12", "Koshikirizuka", 181, 243, "3.9"),
    "B04": ("GS-FJ-9", "Kotengu", None, 312, "3.10"),
    "B05": ("021112-02", "South of Kurotsuka", 140, 380, "3.11"),
    "B06": ("021112-01", "Suyama", 139, 445, "3.12"),
    "B07": ("GS-FJ-10", "Azamizuka", None, 512, "3.13"),
    "B08": ("GS-FJ-13", "Sankakuyama shrine approach", 182, 580, "3.14"),
    "B09": ("021124-02", "Akatsuka", None, 646, "3.15"),
    "B10": ("041126-1", "Tarobo", None, 716, "Fig. 3"),
}
# Full metre ticks in native pixel rows (first pixel index zero), plus an interior check.
# Different graphic scales on the same page must be calibrated separately.
SCALES = {
    "A": ((61, 151, 240.5, 330), 0.5, 106),
    "B": ((60.5, 151, 240.5, 330), 0.5, 105),
    "6": ((88, 220, 352, 482), 1.5, 286),
    "7sw": ((86, 232, 378), 0.5, 158),
    "7s": ((87, 233), 0.5, 160),
    "8": ((85, 234, 383, 532, 682, 831), 0.5, 159),
    "12": ((84, 231), 0.5, 157),
    "17": ((106, 253, 399, 545), 0.5, 179),
}
# Unit, panel, x within the indicated layer, upper contact, base (or both edges of a wedge),
# check picks on the common-scale summary. Only direct, individually drawn beds can qualify.
PICKS = {
    ("A03", "Kng"): ("6", 93, 184, 198, 125.5, 135),
    ("A03", "Syk"): ("6", 93, 338, 348, 230, 237),
    ("A04", "Kng"): ("7s", 852, 129, 152, 87, 101),
    ("A04", "Msd"): ("7s", 852, 162, 170, 107.5, 112),
    ("A06", "Kng"): ("7sw", 614, 248, 262, 162, 170),
    ("A07", "Kng"): ("8", (126, 83), 242, (254, 290), 154, (161, 183)),
    ("B01", "Kng"): ("12", 95, 175, 201, 117, 134),
    ("B01", "Msd"): ("12", 95, 221.5, 230, 146, 151),
    ("B07", "Kng"): ("17", 104, 310, 334, 186, 200),
    ("B07", "Msd"): ("17", 104, 355, 364, 213, 218),
}
LABEL = {"Kng": "Yu-2", "Msd": "S-18", "Syk": "Os"}
HOLD = {
    ("A04", "Kng"): ("attribution_uncertain", "The authors explicitly allow Ob as an alternative. The later account confirms older scoria here but does not identify this specific bed."),
    ("A05", "Kng"): ("unclear_thickness", "Dark to red scoria mixed in weathered ash below Ob. Lateral correlation only. No discrete contacts or retained fraction."),
    ("A06", "Msd"): ("unclear_thickness", "The abundant red scoria mixed into soil beneath the separate Yu-2 bed lacks a distinct base or retained fraction."),
    ("A09", "Kng"): ("unclear_thickness", "The figure draws Yu-2 separately. The field description attributes abundant red scoria mixed in weathered ash to Yu-2 and S-18 together. Neither bed can be isolated reliably."),
    ("A09", "Msd"): ("attribution_uncertain", "The horizon is marked S-18? and consists of mixed scoria. The unseparated soil cannot transfer to a primary thickness."),
}
REASON = {
    "A03": "The original column gives a discrete bed. Site identity follows the F2 soil dated here (021108-03-3C).",
    "A04": "Distinct S-18 above A, below the disputed Yu-2/Ob. The trench is on the Takahachiyama summit.",
    "A06": "Use the protruding Yu-2 bed alone. Below the ledge the authors describe a different soil-mixed horizon tentatively correlated with S-18.",
    "A07": "Yu-2 cuts into older A. Use the entire preserved lateral range across the wedge, conditional on primary deposition on uneven relief. Exclude younger Tkc and older A.",
    "B01": "The field account identifies separate Yu-2 and S-18 beds. The mixed horizon above the two-part Yu-2 is uncorrelated.",
    "B07": "Use the distinct fall bed below O. The reworked Hōei material occupies a shallower channel.",
}


def scale(panel):
    ticks, depth, pick = SCALES[panel]
    length = len(ticks)-1
    span = ticks[-1]-ticks[0]
    slope = span/length
    checks = [round((y-ticks[0])/slope*100-d*100, 3)
              for d, y in [*enumerate(ticks[1:-1], 1), (depth, pick)]]
    if max(abs(e) for e in checks) > 1.3:
        raise ValueError(f"Review the depth scale on Fuji panel {panel}")
    return dict(panel=panel, metre_ticks_px=" / ".join(map(str, ticks)), control_depth_m=depth,
                control_y_px=pick, px_per_m=slope, check_errors_cm=" / ".join(map(str, checks)),
                end_to_end_m=length)


def read_edges(panel, top, base):
    """Propagate ±1.5 px at each ink boundary and ±1 px at each anchor tick, jointly."""
    s = scale(panel)
    ppm, n = s["px_per_m"], s["end_to_end_m"]
    if not isinstance(base, tuple):
        base = (base, base)
    thinnest, thickest = base[0]-top, base[1]-top
    lower = math.floor((thinnest-3)*100/(ppm+2/n))
    upper = math.ceil((thickest+3)*100/(ppm-2/n))
    if lower <= 0 or upper <= lower:
        raise ValueError(f"Unresolved layer at {panel}, {top}")
    return lower, upper, round(thinnest*100/ppm, 3), round(thickest*100/ppm, 3)


def trench_checks():
    independent = {(r["figure"], r["station"], r["horizon"]): r for r in read_csv(FOLDER / "trench-recheck.csv")}
    rows = []
    for (key, unit), (panel, x, top, base, top3, base3) in PICKS.items():
        station, _, _, x3, _ = STATIONS[key]
        # The right ledge is narrower than the soil-mixed band in its host column.
        # At GS-FJ-4′ the pair lists the short (right) then long (left) side.
        x3 = {"A06": 409, "A07": (476, 451)}.get(key, x3)
        literal = LABEL[unit]
        low, high, a, b = read_edges(panel, top, base)
        _, _, a3, b3 = read_edges(key[0], top3, base3)
        if not (low <= min(a3, b3) <= max(a3, b3) <= high):
            raise ValueError(f"Discrepant summary section at {station}, {unit}")
        check = {}
        if key not in {"A06", "A07"}:
            for figure in ("3", panel.rstrip("s")):
                t = independent.pop((figure, station, literal))
                thickness = (float(t["lower_px"])-float(t["upper_px"]))*100/float(t["pixels_per_m"])
                if not low <= thickness <= high or abs(thickness-a) > 1.5:
                    raise ValueError(f"Review blind contact picks at {station}, {literal}")
                check["second_overview_cm" if figure == "3" else "second_detail_cm"] = round(thickness, 3)
        rows.append(dict(key=key, station=station, label=literal, scale_id=panel, x=x,
                         top_px=top, base_px=str(base), graphic_min_cm=a, graphic_max_cm=b,
                         summary_x=x3, summary_top_px=top3, summary_base_px=str(base3),
                         summary_min_cm=a3, summary_max_cm=b3,
                         envelope_min_cm=low, envelope_max_cm=high,
                         use="hold" if (key, unit) in HOLD else "interval", **check))
    if independent:
        raise ValueError("Unreconciled blind picks")
    return rows


def rim_point(line, east, north):
    """Pick the named rim direction. Longitude scale applies at the latitude of Fuji."""
    angles = []
    midpoint = tuple((min(v)+max(v))/2 for v in zip(*line))
    for lon, lat in line:
        x, y = (lon-midpoint[0])*math.cos(math.radians(midpoint[1])), lat-midpoint[1]
        angles.append(((x*east+y*north)/math.hypot(x, y), lon, lat))
    return max(angles)[1:]


def trench_points(rims):
    """Use textual register positions and crater-based proxies. No coordinate from a drawn map."""
    west, southwest = (rim_point(rims[169], -1, dy) for dy in (0, -1))
    result = {
        "A03": ((138.7117, 35.2777), "Takada et al. (2016) date 112, Beta-175739"),
        "A04": (centre(rims[170]), "OFR 777 C075, summit proxy"),
        "A05": (west, "OFR 777 C027, west rim proxy"),
        "A06": (southwest, "OFR 777 C027, southwest rim proxy"),
        "A09": ((138.7437, 35.3143), "Takada et al. (2016) date 12, 06-2C"),
        "B01": (rim_point(rims[57], 1, 1), "OFR 777 C040, northeast rim proxy"),
        "B07": (centre(rims[164]), "OFR 777 C072, summit proxy"),
    }
    return {k: (f"{x:.4f}", f"{y:.4f}", note) for k, ((x, y), note) in result.items()}


def apply_trenches(rows, unit, rims):
    points = trench_points(rims)
    for key, (site, name, loc, _, section) in STATIONS.items():
        if loc:
            row = rows[loc-1]
            if row["site_id"].replace("'", "′") != site:
                raise ValueError(f"Check trench identity at {site}")
        elif key in points:
            lon, lat, note = points[key]
            row = dict.fromkeys(rows[0], "")
            row.update(id=f"FJTK-{key}", site=f"{name} ({site})", site_id=site,
                       longitude=lon, latitude=lat, source_class="GSJ trench log",
                       reference=f"{REFERENCE} §{section} / {note}")
            hold(row, "", "No separate target bed in the published trench profile.")
            rows.append(row)
        else:
            continue
        row["trench"] = key
        if (key, unit) in PICKS:
            panel, x, top, base, _, _ = PICKS[key, unit]
            lower, upper, a, b = read_edges(panel, top, base)
            row.update(profile=f"{LABEL[unit]} | graphic {a:g}–{b:g} cm | bracket {lower}–{upper} cm")
            if loc:
                if row["source_value_cm"] or row["kind"]:
                    raise ValueError(f"Retain tabulated value at {site}")
                row["reference"] += f" / {REFERENCE} §{section}"
                row["source_class"] = "GSJ trench log"
            row["reference"] += f", Fig. {panel.rstrip('sw')} ({key})"
            if (key, unit) not in HOLD:
                accept(row, "interval", lower, REASON[key]+" Endpoints include contact and graphic-scale uncertainty.", upper)
        if (key, unit) in HOLD:
            hold(row, *HOLD[key, unit])
