"""Audit the Midono composite section and the unsplit initial pumice of 1986."""
import argparse
from math import fsum
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_baba_map import rounded
from benchmarks.pacific_hoei_midono_map import CHECKS, CONTROLS, OUTPUT, SOURCE, native, sources
from benchmarks.pacific_hoei_miyaji import as_csv, require

HASHES = {
    CONTROLS: CHECKS[CONTROLS],
    SOURCE/"major.csv": "ea0448a7359887463e804cdc0c276670c75e65b8eafdbf2c0a833756f84229b2",
    SOURCE/"minor.csv": "789b11a38bf7b34c2450899601e47deec69854003c1291b81317c979be3fff93",
    SOURCE/"densities.csv": "65acf773786bb6402e23fbce021249cac1fa0716510b9a60077f5db039154680",
    SOURCE/"chart.csv": "e9298aba17928722227cac47feffc4c22dca4bdc1969efbde3d6e5fd514af252",
}
MAJOR = "SiO2 TiO2 Al2O3 Fe2O3_star MnO MgO CaO Na2O K2O P2O5".split()
TRACE = "Li Co Ni Cu Zn Rb Sr Pb".split()
PANELS = ("size", "true", "apparent", "porosity")
FE_TO_FEO = 2*(55.845+15.999)/(2*55.845+3*15.999)
ORDINALS = list(range(1, 18))
# Boundaries correspond to the text on p. 255. No subdivision of Ho-I.
GROUPS = {"Ho-I": (1, 1), "Ho-II": (2, 5), "Ho-III": (6, 14), "Ho-IV": (15, 17), "all": (1, 17)}


def read(name, extra=False):
    rows = read_csv(SOURCE/(name+".csv"))
    require([r["unit"] for r in rows] == (["1+"] if extra else [])+list(map(str, ORDINALS)),
            f"Check order in {name}")
    return rows


def group(k):
    return next(name for name, (a, b) in GROUPS.items() if a <= k <= b)


def chemistry():
    minor = {r["unit"]: r for r in read("minor")}
    for row in read("major", extra=True):
        key = row["unit"]
        extra = key == "1+"
        total = sum(float(row[k]) for k in MAJOR)
        require(abs(total-float(row["Total"])) < 1.e-6, f"Check oxide sum at {key}")
        converted = total-float(row["Fe2O3_star"])*(1-FE_TO_FEO)
        trace = {k: (float(minor[key][k]) if not extra else "") for k in TRACE}
        yield dict(unit=key, group=group(int(key.rstrip("+"))), handpicked_white=extra,
                   silica_as_printed=row["SiO2"], sum=rounded(total, 2),
                   silica_100_Fe2O3=rounded(100*float(row["SiO2"])/total, 3),
                   sum_after_iron_conversion=rounded(converted, 4),
                   silica_100_FeO=rounded(100*float(row["SiO2"])/converted, 3), **trace)


def calibrated(x, limits, size):
    a, b = limits
    return size*(float(x)-a)/(b-a)


def profile(meta):
    panel = meta["fig7"]
    contacts = np.array(meta["fig2"]["contacts_y"])
    bar = np.diff(meta["fig2"]["scale_10cm_y"])[0]
    ticks = np.asarray(panel["ticks_x"]+meta["fig8"]["ticks_x"])
    axes = np.asarray([panel["height_axis_0_100_200_270"]]*3+meta["fig8"]["height_axis_0_100_200_270"])
    require(ticks.shape == (5, 18) and len(contacts) == 18 and (np.diff(contacts) < 0).all()
            and (np.diff(ticks) > 0).all() and (np.diff(axes) > 0).all(), "Check graph contact sequence")
    total = meta["whole_cm"]
    labels = ("Fig7a", "Fig7b", "Fig7c", "Fig8a", "Fig8b")
    for j in ORDINALS:
        x1, x2 = contacts[j-1:j+1]
        span = total*(ticks[:, j]-ticks[:, j-1])
        thickness = span/(ticks[:, -1]-ticks[:, 0])
        direct = span/(axes[:, -1]-axes[:, 0])
        yield dict(unit=j, group=group(j), bottom_px=x1, top_px=x2, Fig2_bar_cm=rounded(10*(x1-x2)/bar, 3),
                   Fig2_overall_cm=rounded(total*(x1-x2)/(contacts[0]-contacts[-1]), 3),
                   **{f"{k}_cm": rounded(t, 3) for k, t in zip(labels, thickness, strict=True)},
                   **{f"{k}_bar_cm": rounded(t, 3) for k, t in zip(labels, direct, strict=True)})


def grouped(meta, layers):
    for name, (a, b) in GROUPS.items():
        group_rows = layers[a-1:b]
        yield dict(group=name, first_unit=a, last_unit=b,
                   measured_cm=meta["whole_cm"] if name == "all" else "",
                   **{key: rounded(fsum(r[key] for r in group_rows), 2)
                      for key in layers[0] if key.endswith("_cm")})


def physical(meta):
    chart = meta["fig7"]
    size_axis, density_axis, pore_axis = chart["axes_y"]
    for dot, record in zip(read("chart"), read("densities"), strict=True):
        i = int(dot["unit"])
        tf, af = (calibrated(dot[k+"_y"], density_axis, 4) for k in ("true", "apparent"))
        td, ad = (float(record[k]) for k in ("true", "apparent"))
        require(0 < ad < td < 4 and 0 < af < tf < 4, "Density outside the plotted frame")
        for name, ticks in zip(PANELS, (chart["ticks_x"][i] for i in (0, 1, 1, 2)), strict=True):
            require(ticks[i-1] < float(dot[name+"_x"]) < ticks[i], f"Wrong dot ordinal in {name}")
        yield dict(unit=i, size_mm=rounded(calibrated(dot["size_y"], size_axis, 10), 2),
                   true_table=td, true_plot=rounded(tf, 3), apparent_table=ad, apparent_plot=rounded(af, 3),
                   apparent_plot_minus_table=rounded(af-ad, 3), porosity_from_table=rounded(100*(1-ad/td), 2),
                   porosity_from_plot=rounded(100*(1-af/tf), 2),
                   porosity_plotted=rounded(calibrated(dot["porosity_y"], pore_axis, 100), 2))


def centres(ink, box, ring):
    """Local maxima of distance to white for disks, centres of white holes for rings."""
    x, y, xmax, ymax = box
    block = ink[y:ymax, x:xmax]
    if ring:
        mask = ~block
    else:
        depth = ndi.distance_transform_edt(block)
        mask = (depth > 3.3) & (depth >= ndi.maximum_filter(depth, 9))
    field, _ = ndi.label(mask, structure=ndi.generate_binary_structure(2, 1 if ring else 2))
    points = []
    for j, (v, u) in enumerate(ndi.find_objects(field), 1):
        a, b = np.where(field[v, u] == j)
        if not ring or 40 < len(b) < 146:
            points.append([rounded(x+u.start+b.mean(), 2), rounded(y+v.start+a.mean(), 2)])
    return sorted(points)


def strokes(ink, box):
    x, y, xmax, ymax = box
    black = ink[y:ymax, x:xmax].sum(axis=0) >= 11
    changes = np.flatnonzero(np.diff(np.r_[0, black.astype(int), 0]))
    return [x+(a+b-1)/2 for a, b in changes.reshape((-1, 2)) if x+a >= 416]


def verify_native(path, meta):
    scans = native(path, list(map(int, meta["pages"])))
    section = scans[2]
    for y in meta["fig2"]["contacts_y"]:
        y = round(y)
        require(section[y-2:y+3, 1140:1261].sum(axis=1).max() >= 102,
                f"Verify section contact at y={y}")
    for y in meta["fig2"]["scale_10cm_y"]:
        y = round(y)
        require(section[y-2:y+3, 1360:1435].sum(axis=1).max() >= 45, "Check scale bar")
    panel = meta["fig7"]
    for area, ticks in zip(panel["tick_windows"], panel["ticks_x"], strict=True):
        require(strokes(scans[6], area) == ticks, "Check stratigraphic tick marks")
    require(strokes(scans[6], (408, 606, 1418, 624)) == panel["height_axis_0_100_200_270"], "Check depth scale")
    for key, area in zip(PANELS, panel["dot_windows"], strict=True):
        expected = [[float(r[key+"_x"]), float(r[key+"_y"])] for r in read("chart")]
        require(centres(scans[6], area, key == "apparent") == expected, f"Check Fig. 7 {key}")
    panel = meta["fig8"]
    for windows, values in [("tick_windows", "ticks_x"), ("height_windows", "height_axis_0_100_200_270")]:
        for area, ticks in zip(panel[windows], panel[values], strict=True):
            require(strokes(scans[9], area) == ticks, f"Check Fig. 8 {values}")


def build(article=None):
    for p, h in HASHES.items():
        require(sha256(p.read_bytes()).hexdigest() == h, f"Source changed at {p}")
    meta = sources()
    if article:
        verify_native(article, meta)
    layers = list(profile(meta))
    tables = {"individual.csv": layers, "groups.csv": list(grouped(meta, layers)),
              "physical.csv": list(physical(meta)), "chemistry.csv": list(chemistry())}
    files = {OUTPUT/name: as_csv(rows) for name, rows in tables.items()}
    receipt = dict(sources_sha256={p.name: h for p, h in HASHES.items()}, paper=meta["paper"],
                   text_locator=meta["description"], publication_cm=meta["whole_cm"],
                   Fe2O3_to_FeO=FE_TO_FEO, major_wt_pct=MAJOR, minor_ppm=TRACE,
                   tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"section-provenance.json"] = json_bytes(receipt)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path)
    args = parser.parse_args()
    for path, b in build(args.article).items():
        if args.verify:
            require(path.read_bytes() == b, f"Check Midono file {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b)


if __name__ == "__main__":
    main()
