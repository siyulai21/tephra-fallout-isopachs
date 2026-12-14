"""Check the stratigraphy, chemistry and dating behind the proposed Hōei revision.

These tables are evidence for unit attribution. They do not promote grain data,
recycled clasts, a surge or an unexposed contact to a measured thickness of A.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_baba_map import OUTPUT, PAPER, SOURCE, distance, rounded
from benchmarks.pacific_hoei_miyaji import BASE, as_csv, kml_ll, require

SYMBOLS = OUTPUT/"symbols.csv"
NIHON = BASE/"nihon-2011/panels.json"
SHA = {
    SYMBOLS: "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780",
    NIHON: "6b1617d1d8412914fe8f879bdc883fa5ecc9edfb4fefd070cd82be6d10e327cb",
    SOURCE/"xrf.csv": "4a2bf35dbb8760082f899c82780359d7d4abe9a8b21e923c8865c85ddaf62d61",
    SOURCE/"charcoal.csv": "7e5994cb279291fdc6247caadecd6064fee644d7c7031363e7b0a2a034eef1ea",
    SOURCE/"calendar.csv": "0475cf2c883570235a7032d8a9ed1b356fc02207b63e9d710e6a69e6696b6e7d",
    SOURCE/"curves.json": "6b7421bea07110f28743d88a6ae8f65a0980088e608b04266ed0ed3152d987f3",
    SOURCE/"sections.csv": "71bf98c076b21b696a8d0e72ca621e57d403ce3e04caf94ac15918d0f8a2a8b2",
    SOURCE/"controls.json": "65d7f5e90ed29a2cdee6eae347cfd69c5cc605173bc59a594787e7853dadc216",
}
# 8-bit monochrome image rows from pdfimages. Tables are inverse stencils.
BABA = {
    6: ((1929, 1305), "b36f65eb69fc537a711a769ee6b5c06328bc35d87d1b33466e074b20de76dfba"),
    12: ((3307, 876), "c70a302135b975329d2b7952a43447cb01c468b4b630dfdb50fbd05bf38f9ba0"),
    13: ((3449, 2530), "5c28f8fdee032e49f21e44c7cef0aa68a885cad579c353e8af24e8f3b5c838e7"),
    21: ((1791, 1853), "c5b22c3bce4d6e1a3ee71f581e13f1c83bb4b9e69d09d7b1f4d8c73794caf638"),
}
DND = {2: ((630, 627), "9c2ec16088a3a96d97237315df232806db84f543a5ba41fa1ea565d2be56c870")}
NI = {
    15: ((2067, 2923), "14ec34cd2545877118749fcb5142e320c3c6022b8715b11af76f3dd7383cc75e"),
    16: ((2067, 2923), "9ae79fb76c6855817195234758d0b543f73e985a1b3ba0d1f51456ba493d87d0"),
}
MAJOR = "SiO2 TiO2 Al2O3 FeO_star MnO MgO CaO Na2O K2O P2O5".split()
TRACE = "Sc V Cr Co Ni Cu Zn Ga Rb Y Sr Zr Nb Ba Pb La Ce".split()
UNITS = {
    "1": ("A precursor or contemporary", "probable surge"),
    "2": ("B", "proximal pumice and blocks"),
    "3": ("C D", "hot blocks and recycled pumice"),
    "4": ("E F", "hot blocks"),
    "5": ("G H", "scoria with earlier clasts"),
    "6": ("I J", "scoria and recycled clasts"),
    "7": ("K L M", "lithics and scoria"),
    "8": ("N O P Q", "upper scoria"),
    "9": ("later than Q", "vent spatter"),
}


def sections(symbols):
    for row in read_csv(SOURCE/"sections.csv"):
        site = symbols[row["loc"]]
        group, character = UNITS[row["unit"]]
        lower = upper = ""
        if row["thickness"]:
            factor = {"cm": 1, "m": 100}[row["unit_of_length"]]
            n = [float(num)*factor for num in row["thickness"].split("–")]
            lower, upper = n[0], n[-1] if row["kind"] != "lower" else ""
        yield dict(loc=row["loc"], longitude=site["longitude"], latitude=site["latitude"],
                   unit=row["unit"], distal_comparison=group, material=character, relation=row["kind"],
                   from_cm=lower, to_cm=upper, use_as_fall_A=False, locator=row["locator"], comment=row["comment"])


def xrf(symbols):
    seen = set()
    for r in read_csv(SOURCE/"xrf.csv"):
        require(r["sample"] not in seen, "Repeated chemical sample")
        seen.add(r["sample"])
        total = float(r["total"])
        computed = sum(float(r[element]) for element in MAJOR)
        delta = rounded(computed-total, 3)
        require(abs(delta) <= .055 and all(int(r[element]) > 0 for element in TRACE),
                f"Check chemical transcription {r['sample']}")
        normalized = {element: rounded(100*float(r[element])/computed, 4) for element in MAJOR}
        target = r["loc"].replace("-", "").replace(".", "")
        ds = dz = d_ho05 = ""
        if target in symbols:
            nearest = symbols[target]
            ds = rounded(distance(kml_ll(r), kml_ll(nearest)), 2)
            dz = rounded(float(r["altitude_m"])-float(nearest["elevation_m"]), 2)
            if target == "Loc3":
                d_ho05 = rounded(distance(kml_ll(r), kml_ll(symbols["Ho05"])), 2)
        else:
            require(target == "", f"No registered symbol for {target}")
        yield dict(sample=r["sample"], unit=r["unit"], chart_symbol=target, to_symbol_m=ds,
                   height_minus_registered_m=dz, to_Ho05_m=d_ho05, facies=r["facies"],
                   ten_oxide_sum=rounded(computed, 2), sum_minus_total=delta,
                   silica_from_printed_total=rounded(100*float(r["SiO2"])/total, 4), **normalized)


def delta_correction(delta):
    """Conventional 8033-year radiocarbon mean life, normalizing to −25 per mil."""
    return -8033*math.log((.975/(1+delta/1000))**2)


def ages(charcoal):
    intervals = read_csv(SOURCE/"calendar.csv")
    for row in charcoal:
        age, printed = (int(row[k]) for k in ("age_ybp", "corrected_ybp"))
        delta = float(row["delta13C_printed"])
        sample = row["sample"]
        possibilities = [r for r in intervals if r["sample"] == sample]
        retained = sum(float(r["percent"]) for r in possibilities)
        require(abs(retained-95.4) <= .16, f"Check chronology fractions {sample}")
        earlier = sum(float(r["percent"]) for r in possibilities if int(r["cal_ad_end"]) < 1707)
        exact = any(int(r["cal_ad_start"]) <= 1707 <= int(r["cal_ad_end"]) for r in possibilities)
        yield dict(sample=sample, unit=row["unit"], published_correction_y=printed-age,
                   signed_as_printed_y=rounded(delta_correction(delta), 2),
                   omitted_minus_y=rounded(delta_correction(-delta), 2),
                   conditional_result_ybp=rounded(age+delta_correction(-delta), 2),
                   includes_1707=exact, listed_mass_pct=rounded(retained, 1),
                   listed_pre_1707_mass_pct=rounded(earlier, 1))


def calibration_check(charcoal, curves):
    """Evaluate fixed growth dates. This is neither OxCal nor a posterior over eruptions."""
    for tag in ("IntCal13", "IntCal20"):
        values = curves[tag]["readings"]
        years = np.array(list(values), dtype=int)
        require((np.diff(years) > 0).all(), f"Curve order {tag}")
        mean, sigma = np.array(list(values.values())).T
        for row in charcoal:
            for age in curves["wood_age_years"]:
                when = 1950-1707+age
                require(years[0] <= when <= years[-1], f"Missing IntCal value {when}")
                a = np.interp(when, years, mean)
                uncertainty = np.interp(when, years, sigma)
                z = (int(row["corrected_ybp"])-a)/math.hypot(int(row["corrected_error"]), uncertainty)
                yield dict(sample=row["sample"], curve=tag, ring_age_at_1707_y=age,
                           growth_AD=1950-when, expected_radiocarbon_ybp=rounded(a, 1),
                           curve_sd_y=rounded(uncertainty, 1), measured_minus_expected_sd=rounded(z, 3))


def linear(x, span, a, b):
    return a+(x-span[0])*(b-a)/(span[1]-span[0])


def comparisons(q):
    ni = q["nihon"]
    chemistry = q["baba"]
    strat = q["yoshimoto"]["figure1"]
    for bed, phase in (("A", "Ho-Ia"), ("B", "Ho-Ib")):
        composition, density = ni["figure8"], ni["figure9"]
        white = linear(composition[bed]["white_to"], composition["axis_pct_0_100"], 0, 100)
        brown = linear(composition[bed]["brown_to"], composition["axis_pct_0_100"], 0, 100)-white
        components = density["components_axis_0_2"]
        p = density[bed]
        plotted = linear(chemistry["cross_"+bed][0], chemistry["axis_wt_50_70"], 50, 70)
        first, last = strat[bed]["ink_x"]
        radius = strat["reference_radius_px"]
        yield dict(bed=bed, phase=phase, white_pct=rounded(white, 1), brown_pct=rounded(brown, 1),
                   other_pct=rounded(100-white-brown, 1),
                   combined_grain_density=rounded(linear(p["unit"], density["unit_axis_1_2"], 1, 2), 2),
                   white_density=rounded(linear(p["white"], components, 0, 2), 2),
                   brown_density=rounded(linear(p["brown"], components, 0, 2), 2),
                   Fig12_plus_SiO2=rounded(plotted, 1),
                   Fig1_low_SiO2=rounded(linear(first+radius, strat["axis_wt_50_70"], 50, 70), 1),
                   Fig1_high_SiO2=rounded(linear(last-radius, strat["axis_wt_50_70"], 50, 70), 1))


def column(q):
    fig = q["yoshimoto"]["figure1"]
    ticks = fig["axis_cm_0_100_200_300_400"]
    contacts = fig["contacts_from_soil_up"]
    px_per_cm = (ticks[0]-ticks[-1])/400
    require(max(abs(t-(ticks[0]-i*px_per_cm*100)) for i, t in enumerate(ticks)) < 1,
            "Check Dainichido ruler")
    for label, a, b in [("Ho-Ia", 0, 1), ("Ho-Ib", 1, 2), ("Ho-I", 0, 2), ("Ho-II", 2, 3),
                        ("Ho-III", 3, 4), ("Ho-IV", 4, 5), ("All", 0, 5)]:
        span = contacts[a]-contacts[b]
        yield dict(bed=label, bottom_px=contacts[a], top_px=contacts[b],
                   chart_cm=rounded(span/px_per_cm, 2),
                   min_graphic_cm=math.floor((span-2)*400/(ticks[0]-ticks[-1]+2)),
                   max_graphic_cm=math.ceil((span+2)*400/(ticks[0]-ticks[-1]-2)))


def verify_curves(folder, curves):
    for k in ("IntCal13", "IntCal20"):
        path = folder/(k.lower()+".14c")
        check = curves[k]
        require(sha256(path.read_bytes()).hexdigest() == check["sha256"], f"Check {path}")
        want = check["readings"]
        found = {}
        for line in path.read_text(encoding="latin1").splitlines():
            fields = line.split(",")
            if fields[0] in want:
                found[fields[0]] = list(map(int, fields[1:3]))
        require(found == want, f"Curve transcription {k}")


def verify_images(controls, baba, nihon, yoshimoto):
    from benchmarks.pacific_hoei_visual import pages
    if baba:
        scans = dict(pages(baba, PAPER["sha256"], BABA))
        data = np.array(scans[21])
        for bed in "AB":
            x, y = controls["baba"]["cross_"+bed]
            require(np.all(data[y-12:y+13, x] < 100), f"Check the distal cross for {bed}")
    if nihon:
        source = json.loads(NIHON.read_bytes())
        scans = dict(pages(nihon, source["sha256"], NI))
        f8, f9 = (np.asarray(scans[page]) for page in (15, 16))
        for bed in "AB":
            limits = controls["nihon"]["figure8"][bed]
            for k in ("white_to", "brown_to"):
                x, y = round(limits[k]), limits["y"]
                require((f8[y-4:y+5, x-1:x+2] < 130).sum() >= 9, f"Check Fig. 8 {bed}")
            pts = controls["nihon"]["figure9"][bed]
            for name in ("unit", "white", "brown"):
                y = pts["unit_y"] if name == "unit" else pts["y"]
                require(f9[y, round(pts[name])] < 125, f"Check Fig. 9 {bed} {name}")
    if yoshimoto:
        source = controls["yoshimoto"]
        scan = np.asarray(dict(pages(yoshimoto, source["sha256"], DND))[2])
        for bed in "AB":
            row = source["figure1"][bed]
            first, last = row["rows"]
            block = scan[first:last+1, 550:] < 120
            # Three-pixel vertical run suppresses the thin horizontal datum.
            mask = block[:-2] & block[1:-1] & block[2:]
            keep = mask.any(axis=0)
            if bed == "A":
                keep[610-550:] = False
            cols = np.flatnonzero(keep)+550
            require([cols[0], cols[-1]] == row["ink_x"], f"Check Fig. 1 Ho-I{bed.lower()}")


def build(*, baba=None, nihon=None, yoshimoto=None, curves_folder=None):
    for path, digest in SHA.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Re-examine {path}")
    controls = json.loads((SOURCE/"controls.json").read_bytes())
    curves = json.loads((SOURCE/"curves.json").read_bytes())
    symbols = {r["symbol"]: r for r in read_csv(SYMBOLS)}
    charcoal = read_csv(SOURCE/"charcoal.csv")
    if baba or nihon or yoshimoto:
        verify_images(controls, baba, nihon, yoshimoto)
    if curves_folder:
        verify_curves(curves_folder, curves)
    data = {
        "field.csv": list(sections(symbols)),
        "normalized.csv": list(xrf(symbols)),
        "chronology.csv": list(ages(charcoal)),
        "growth-year-check.csv": list(calibration_check(charcoal, curves)),
        "comparison.csv": list(comparisons(controls)),
        "dainichido-2004.csv": list(column(controls)),
    }
    files = {OUTPUT/key: as_csv(rows) for key, rows in data.items()}
    meta = dict(sources_sha256={p.name: h for p, h in SHA.items()},
                proximal=PAPER, pages={"2022": BABA, "2011": NI, "2004": DND},
                unit_comparison=UNITS, normalized="ten reported major oxides, weight percent",
                source_tables="Baba et al. 2022 Tables 2 and 3, 15 representative XRF samples",
                tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"unit-provenance.json"] = json_bytes(meta)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baba", type=Path)
    parser.add_argument("--nihon", type=Path)
    parser.add_argument("--yoshimoto", type=Path)
    parser.add_argument("--curves-folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build(baba=args.baba, nihon=args.nihon, yoshimoto=args.yoshimoto,
                            curves_folder=args.curves_folder).items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
