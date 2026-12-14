"""Reconcile surveyed Hōei sections at Nihon University with the phase archive."""
import argparse
from hashlib import sha256
import json
import math

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_magill import (
    KMZ, PHASES, REVIEW as MAGILL, SOURCES, literal, numeric, records,
)
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, kml_ll, require, xy

SOURCE = BASE/"nihon-2011"
OUTPUT = REVIEW/"nihon-review"
FILES = {
    SOURCE/"rows.csv": "4a20ddb1d3ad722b09fb709a4330497b2e8244d1139e00866b72956e096ad861",
    SOURCE/"fig5-marks.csv": "d3380543442c126836d794634726e5dbc9fd02e41461b8dd62fc11ddcd9bb298",
    SOURCE/"panels.json": "6b1617d1d8412914fe8f879bdc883fa5ecc9edfb4fefd070cd82be6d10e327cb",
    MAGILL/"phase-marks.csv": "9955f40fe823ba4b82bf06c5b2ffb5297d113a83b5a5792b6f718baa15611d73",
    MAGILL/"whole-sequence.csv": "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
}
GROUPS = {"Ho-I": "AB", "Ho-II": "CDEF", "Ho-III": "GHIJKLM", "Ho-IV": "NOPQ"}


def load():
    for path, expected in FILES.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Review {path.name}")
    return json.loads((SOURCE/"panels.json").read_text())


def correspondences(panels, sites):
    output = []
    for key, (name, lon, lat, locator) in panels["station_ll"].items():
        choices = [k for k, row in sites.items() if kml_ll(row) == (lon, lat)]
        require(choices == [int(key)], f"Unresolved Nihon coordinate at {name}")
        kml = sites[int(key)]
        output.append(dict(loc_id=key, name=name, locator=locator, longitude=lon, latitude=lat,
                           kml_site=kml["site"], kml_A=kml["A"]))
    return output


def fit(x, y):
    """Free slope and intercept. This tests order, spacing and thickness, not absolute calibration."""
    n = len(x)
    x0, y0 = math.fsum(x)/n, math.fsum(y)/n
    slope = math.fsum((p-x0)*(q-y0) for p, q in zip(x, y, strict=True))/math.fsum((p-x0)**2 for p in x)
    intercept = y0-slope*x0
    residuals = [b-intercept-slope*a for a, b in zip(x, y, strict=True)]
    maximum = max(map(abs, residuals))
    return residuals, dict(intercept_px=round(intercept, 6), slope=round(slope, 6),
                           rms_px=round(math.sqrt(math.fsum(e*e for e in residuals)/n), 6),
                           maximum_px=round(maximum, 6))


def profiles(key, panels, layers, marks):
    """Never discard a thickness because its paired grain analysis is missing."""
    units = [t for t in layers if t["loc_id"] == key]
    dots = [r for r in marks if r["loc_id"] == key]
    ordinals = [int(t["ordinal"]) for t in units]
    expected = panels["table2"][key]
    require(ordinals == list(range(1, expected["row_count"]+1)), "Review Table 2 row count")
    require([t["ordinal"] for t in units if t["md_phi"] != "*"] == [r["ordinal"] for r in dots],
            "Grain marks cannot be paired by table order")
    require([t["phase"] for t in units] == sorted((t["phase"] for t in units), reverse=True),
            "Read Table 2 from the top down")
    rows, matched = [], []
    depth = 0  # Tenths of a cm
    for t in units:
        width = round(float(t["cm"])*10)
        require(width > 0 and t["phase"] in PHASES, "Unexpected interval")
        rows.append(dict(**t, top_cm=depth/10, mid_cm=(2*depth+width)/20, base_cm=(depth+width)/10,
                         fig5_x_px="", fig5_y_px="", dx_px="", dy_px="", dx_from_scale_px=""))
        depth += width
        if t["md_phi"] != "*":
            matched.append(rows[-1])
    x, y = zip(*map(xy, dots), strict=True)
    phi = [float(t["md_phi"]) for t in matched]
    dx, horizontal = fit(phi, x)
    dy, vertical = fit([t["mid_cm"] for t in matched], y)
    scale = panels["fig5"][key]
    for row, u, v, p, ex, ey in zip(matched, x, y, phi, dx, dy, strict=True):
        row.update(fig5_x_px=u, fig5_y_px=v, dx_px=round(ex, 4), dy_px=round(ey, 4),
                   dx_from_scale_px=round(u-scale["zero_phi_x"]+p*scale["pixels_per_phi"], 4))
    require(horizontal["slope"] < 0 and vertical["slope"] > 0, "Reversed axis")
    require(max(horizontal["maximum_px"], vertical["maximum_px"]) < 1.4, "Check Fig. 5 alignment")
    info = dict(intervals=len(units), measured_sizes=len(dots), prose_sizes=expected["grain_count_text_p230"],
                thickness_cm=depth/10, x_from_phi=horizontal, y_from_depth_cm=vertical)
    if key == "6":
        y_no = scale["no_contact_y"]
        info["no_depth_from_figure5_cm"] = round((y_no-vertical["intercept_px"])/vertical["slope"], 3)
        info["n_centres_above_figure5_contact"] = [t["ordinal"] for t in matched
                                                  if t["phase"] == "N" and t["fig5_y_px"] < y_no]
    return rows, info


def figure3(key, panels):
    chart = panels["fig3"][key]
    ticks = chart["ruler_y"]
    scale = (ticks[-1]-ticks[0])/chart["ruler_cm"][0]
    y = chart["y"]
    numbers = {"HS": round((y["base"]-y["Q"])/scale, 3)}
    for lower, upper in zip(["base", *PHASES[:-1]], PHASES, strict=True):
        if lower in y and upper in y:
            numbers[upper] = round((y[lower]-y[upper])/scale, 3)
    return numbers


def comparison(key, site, profile, panels, phase, totals):
    chart = figure3(key, panels)
    numbers = {m["phase"]: m for m in phase if m["loc_id"] == key}
    whole = [r for r in totals if r["loc_id"] == key]
    require(len(whole) == 1, "Non-unique whole series")
    rows = []
    for name, phases in [*((u, u) for u in PHASES), *GROUPS.items(), ("HS", PHASES)]:
        found = "".join(u for u in phases if any(t["phase"] == u for t in profile))
        marks = [r for r in profile if r["phase"] in phases]
        total = round(math.fsum(float(r["cm"]) for r in marks), 1) if marks else None
        kml = literal(site, name)
        observed = whole[0] if name == "HS" else numbers.get(name)
        if observed:
            measured = observed.get("cm_from_axis", observed.get("measured_axis_cm"))
            delta = "" if total is None else round(float(measured)-total, 6)
            matches = "" if total is None else abs(delta) <= float(observed["half_tick_cm"])
        else:
            measured = delta = matches = ""
        rows.append(dict(loc_id=key, station=site["site"], unit=name, phases_in_table=found,
                         ordinal_rows=" ".join(r["ordinal"] for r in marks),
                         table_cm=total, figure3_cm=chart.get(name), kml_number=kml,
                         kml_minus_table_cm=round(float(kml)-total, 2) if numeric(kml) and total else "",
                         magill_cm=measured, magill_minus_table_cm=delta, magill_within_half_tick=matches))
    return rows


def build():
    panels = load()
    sites = records()
    positions = correspondences(panels, sites)
    layers = read_csv(SOURCE/"rows.csv")
    dots = read_csv(SOURCE/"fig5-marks.csv")
    phase = read_csv(MAGILL/"phase-marks.csv")
    whole = read_csv(MAGILL/"whole-sequence.csv")
    intervals, unit_table, results = [], [], {}
    for key in panels["table2"]:
        rows, results[key] = profiles(key, panels, layers, dots)
        intervals.extend(rows)
        unit_table.extend(comparison(key, sites[int(key)], rows, panels, phase, whole))
    require(len(intervals) == len(layers) == 79 and len(dots) == 72, "Review section coverage")
    files = {OUTPUT/"stations.csv": as_csv(positions), OUTPUT/"depth-check.csv": as_csv(intervals),
             OUTPUT/"units.csv": as_csv(unit_table)}
    info = dict(paper=panels["url"], pdf_sha256=panels["sha256"], kml_sha256=SOURCES[KMZ],
                source_sha256={p.name: value for p, value in FILES.items()},
                table_sha256={p.name: sha256(data).hexdigest() for p, data in files.items()},
                profiles=results)
    files[OUTPUT/"provenance.json"] = json_bytes(info)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
