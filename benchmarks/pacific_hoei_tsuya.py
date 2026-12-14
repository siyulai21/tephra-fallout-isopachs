"""Replay Tsuya's 1955 Hōei observations, conflicts and station comparisons."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_baba_map import altitude, distance, rounded
from benchmarks.pacific_hoei_midono import FE_TO_FEO
from benchmarks.pacific_hoei_miyaji import REVIEW, as_csv, kml_ll, require
from benchmarks.pacific_hoei_regional import GEOCODE
from benchmarks.pacific_hoei_tsuya_terrain import (
    DIGESTS, FIG4, MODES, OUTPUT, SOURCE, TERRAIN, check, controls, lonlat,
    matrix, page, positions, samples, scales, seed, stations, verify_native,
)

SITES = SOURCE/"table-ii.csv"
DIARY = SOURCE/"chronology.csv"
CHEMISTRY = SOURCE/"juvenile.csv"
MINERALS = SOURCE/"minerals.csv"
SUBTRACTION = SOURCE/"table-viii.csv"
GEOCODES = SOURCE/"geocoder.csv"
SURVEY = REVIEW/"station-registration/positions.csv"
KML = REVIEW.parent/"fuji-1707/layer-table.csv"
SYMBOLS = REVIEW/"baba-2022/symbols.csv"
MIDONO = REVIEW/"midono-1986/registration.csv"
FILES = DIGESTS | {
    SITES: "481b0445c600b57674f8dcd707af84b088448741857e3cac9baabb32e39cccc7",
    DIARY: "7994365479bc744b809f7f9b93b35721d54d1c8edb46dd42c5332e6abe2bfca2",
    CHEMISTRY: "365f6b3ef42d67eca4cdc7ea3f43d76dffbd810632315a3c59cb5a1813d50fa9",
    MINERALS: "e07429dcb04a2dd8bb9abba7c83ab6f3d756d013f4d11d4de1073acf2ef91d7f",
    SUBTRACTION: "2f75c7586c82afcff49689b9a07bb39889057da6bd2597fea3bd16610fecf8bd",
    GEOCODES: "7d48eacdcabf687ad971f35d1b416f0a069f689d0369a08e012335c42eb1cc0e",
    SURVEY: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    SYMBOLS: "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780",
    KML: "ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c",
    MIDONO: "8588fcf15754cfa32ba8f4f27af4b03e04e9ca587b4f962cc6939074018d5063",
}
OXIDES = "SiO2 Al2O3 Fe2O3 FeO MgO CaO Na2O K2O TiO2 P2O5 MnO".split()


def numeric(s):
    return int(s) if s.isdecimal() else ""


def status(s):
    if s.isdecimal():
        return "reported"
    return {"": "unlisted", "x": "unmeasured", "y": "unmeasured", "x?": "uncertain"}[s]


def ledger(registration):
    printed = read_csv(SITES)
    mapped = {r["number"]: r for r in read_csv(FIG4)}
    require([int(r["number"]) for r in printed] == list(range(1, 34)), "Lost Table II locality")
    require(set(mapped) == set(registration), "Check coverage in Figure 4")
    for r in printed:
        key = r["number"]
        mark = mapped.get(key)
        b, a, h = (r[k+"_cm"] for k in ("basaltic", "acidic", "historical"))
        require(b != "x" and a != "y", f"Wrong unmeasured notation at {key}")
        if mark:
            require(mark["basaltic_cm"] == b and mark["historical_cm"] == ("" if b or a else h)
                    and mark["acidic_cm"] == ("20" if key == "13" else a), f"Check mark at {key}")
        loc = registration.get(key, {})
        full = int(b)+int(a) if b.isdecimal() and a.isdecimal() else ""
        part = sum(int(t) for t in (a, b) if t.isdecimal()) if a.isdecimal() or b.isdecimal() else ""
        history = [int(v) for v in h.rstrip("?").split("–")] if h else []
        yield dict(id=f"TS55-{int(key):02}", number=key, locality=r["locality"],
                   longitude=loc.get("longitude", ""), latitude=loc.get("latitude", ""),
                   locator=f"Table II p. {362 if int(key) <= 24 else 363}",
                   basaltic_cm=numeric(b), basaltic_status=status(b), acidic_cm=numeric(a), acidic_status=status(a),
                   fig4_acidic_cm=numeric(mark["acidic_cm"]) if mark else "",
                   measured_components_sum_cm=part, both_components_cm=full, both_fig4_cm=20 if key == "13" else full,
                   historical_from_cm=history[0] if history else "", historical_to_cm=history[-1] if history else "",
                   historical_uncertain=h.endswith("?"), large_ejectum=r["large_ejectum_cm_or_class"],
                   field_location="fraction" if a or b else "historical_only" if mark else "regional_only",
                   conflict="map_20_table_2" if key == "13" else "",
                   Ho_Ia_cm="", inclusion="unseparated_acidic" if a else "no_acidic_measurement")


def accounts(catalogue):
    """Compare times and units. A place name cannot resolve individual accounts."""
    records = {r["number"]: r for r in catalogue}
    for i, row in enumerate(read_csv(DIARY), 1):
        low, high = row["minimum"], row["maximum"]
        require(bool(low) == bool(high) == (row["status"] in ("five_days", "drifted")), "Check dated depth")
        scale = {"m": 100., "cm": 1., "mm": .1, "": None}[row["unit"]]
        for key in row["comparison_no"].split():
            comparison = records[key]
            require(comparison["historical_from_cm"] == comparison["historical_to_cm"] != "",
                    "Check unnamed diary comparison")
            yield dict(entry=i, date_1707=row["date_1707"], page=row["page"],
                       locality=row["locality"], status=row["status"], event=row["event"],
                       minimum_cm=float(low)*scale if low else "", maximum_cm=float(high)*scale if high else "",
                       table_II_id=comparison["id"], table_II_historic_cm=comparison["historical_from_cm"],
                       table_II_uncertain=comparison["historical_uncertain"], matched_site="", Ho_Ia_cm="")


def juvenile():
    for row in read_csv(CHEMISTRY):
        dry = sum(float(row[k]) for k in OXIDES)
        water = sum(float(row[k]) for k in ("H2O_plus", "H2O_minus") if row[k] != "–")
        require(abs(dry+water-float(row["total"])) < 1.e-8, "Unclosed juvenile analysis")
        feo = float(row["FeO"])+FE_TO_FEO*float(row["Fe2O3"])
        den = dry-float(row["Fe2O3"])*(1-FE_TO_FEO)
        masses = {k: feo if k == "FeO" else float(row[k]) for k in OXIDES if k != "Fe2O3"}
        require(abs(sum(masses.values())-den) < 1.e-8, "Check Fe basis")
        yield dict(table=row["table"], column=row["column"], material=row["material"],
                   printed_total=row["total"], listed_water=rounded(water, 2),
                   dry_sum=rounded(dry, 2), dry_sum_all_FeO=rounded(den, 5),
                   **{k: rounded(m*100/den, 4) for k, m in masses.items()})


def crystals(meta):
    """Simple cation ratios. The crystal analyses cannot stand in for the host."""
    for r in read_csv(MINERALS):
        report = meta["crystals"][r["table"]]
        total = sum(float(r[k]) for k in OXIDES+["H2O_plus", "H2O_minus"] if r[k] not in ("", "tr."))
        require(abs(total-float(r["total"])) < 1.e-8, "Check separate mineral analysis")
        if r["table"] == "V":
            major = float(r["CaO"])/56.077
            other = 2*float(r["Na2O"])/61.979
            extra = 2*float(r["K2O"])/94.196
        else:
            major = float(r["MgO"])/40.304
            other = float(r["FeO"])/71.844
            extra = 2*float(r["Fe2O3"])/159.687
        yield dict(table=r["table"], mineral=r["crystal"], numeric_sum=rounded(total, 2),
                   index=report["index"], author_approx_percent=report["percent_approx"],
                   binary_percent=rounded(100*major/(major+other), 3),
                   added_element="K" if r["table"] == "V" else "Fe(III)",
                   inclusive_percent=rounded(100*major/(major+other+extra), 3))


def subtraction(meta):
    """Test only the oxide arithmetic of the graphical 57% subtraction."""
    fraction = meta["trial_subtraction"]["removed_percent"]/100
    obsidian = next(r for r in read_csv(CHEMISTRY) if (r["table"], r["column"]) == ("VII", "1"))
    rows = read_csv(SUBTRACTION)
    require([r["oxide"] for r in rows] == OXIDES[:8], "Check Table VIII major oxides")
    require(all(abs(sum(float(r[c]) for r in rows)-100.) < 1.e-8 for c in "ABC"), "Check Table VIII totals")
    total = sum(float(obsidian[r["oxide"]]) for r in rows)
    for row in rows:
        a, b, c = (float(row[k]) for k in "ABC")
        oxide = row["oxide"]
        reduced = float(obsidian[oxide])*100/total
        predicted = (1-fraction)*a+fraction*c
        yield dict(oxide=oxide, A=a, A_from_VII=rounded(reduced, 5),
                   A_difference=rounded(a-reduced, 5), B=b, C=c,
                   B_from_A_and_C=rounded(predicted, 4), B_difference=rounded(b-predicted, 4))


def station_solutions(info, fits):
    return {key: np.array([lonlat(p) for p in positions(row["beta"], info, stations())])
            for key, row in fits.items()}


def diagnostics(fig, info, data, symbols, variants):
    require(tuple(data["fits"]) == MODES, "Check alignment order")
    require(np.allclose(info["summit"], data["summit_xy"], atol=1.e-8, rtol=0.) and
            np.allclose(info["factor"], data["factor"], atol=1.e-8, rtol=0.), "Check seed controls")
    _, _, masks = samples()
    for key, fit in data["fits"].items():
        beta = fit["beta"]
        require(abs(np.linalg.det(matrix(beta))-fit["det"]) < 1.e-6, "Check map determinant")
        bank = positions(beta, info, info["lake"])
        distances = [altitude(data["shore_distance_cells"], p)*np.mean(scales(info["summit"])) for p in bank]
        require(abs(np.mean(distances)-fit["shore"]) < .06, "Check shoreline controls")
        summ = distance(lonlat(info["summit"]), lonlat(beta[:2]))
        p, q = positions(beta, info, [[x, fig["bar_y"]] for x in fig["bar_4000m_x"]])
        crater = {f"crater_{name}_m": rounded(distance(lonlat(positions(beta, info, pixel)), symbols[name]), 1)
                  for name, pixel in fig["crater_symbols"].items()}
        changes = [distance(a, b) for a, b in zip(variants[key], variants["affine"], strict=True)]
        use = masks.get(key, masks["all"])
        yield dict(mode=key, fitted_ink=0 if key in ("frame", "shore") else int(use.sum()),
                   omitted_ink=int((~use).sum()), train_score=fit["train"], omitted_score=fit["hold"],
                   all_score=fit["score"], determinant=fit["det"],
                   shore_mean_m=fit["shore"], shore_max_m=rounded(max(distances), 1),
                   summit_m=rounded(summ, 1), scale_4000m=rounded(distance(lonlat(p), lonlat(q)), 1), **crater,
                   station_median_shift_m=rounded(np.median(changes), 1), station_max_shift_m=rounded(max(changes), 1))


def registered(info, data, symbols, variants, folder):
    estimates = positions(data["fits"]["affine"]["beta"], info, stations())
    codes = read_csv(GEOCODES)
    for i, (pos, reply) in enumerate(zip(estimates, codes, strict=True), 1):
        ll = tuple(rounded(v, 7) for v in lonlat(pos))
        require(str(i) == reply["number"] and kml_ll(reply) == ll, f"Geocoder input changed at {i}")
        if folder:
            p = folder/f"{i}.json"
            check({p: reply["sha256"]})
            result = json.loads(p.read_bytes()).get("results", {})
            require(result.get("muniCd", "") == reply["municipality"]
                    and result.get("lv01Nm", "") == reply["area"], f"Check GSI address {i}")
        az, _, length = GEOD.inv(*symbols["II"], *ll)
        deltas = {f"{mode}_m": rounded(distance(point[i-1], ll), 1)
                  for mode, point in variants.items() if mode != "affine"}
        yield dict(number=str(i), longitude=ll[0], latitude=ll[1], area=reply["area"],
                   elevation_m=rounded(altitude(data["cells_m"], pos), 1),
                   from_II_km=rounded(length/1000, 3), azimuth_II_deg=rounded(az % 360, 2),
                   opening_km=rounded(distance(symbols["opening"], ll)/1000, 3), **deltas,
                   url=GEOCODE.format(lon=ll[0], lat=ll[1]))


def nearby(rows):
    """List the closest in each survey, all within 800 m, and one name test."""
    kml = {r["loc_id"]: r for r in read_csv(KML)}
    earlier = {r["mark"]: r for r in read_csv(SURVEY)}
    books = {"KML": kml, **{k: {n: v for n, v in earlier.items() if n.startswith(k)} for k in ("A", "B")},
             "Midono": {"NK86": next(r for r in read_csv(MIDONO) if r["mode"] == "similarity")}}
    for row in rows:
        origin = kml_ll(row)
        for survey, candidates in books.items():
            ranked = sorted((distance(origin, kml_ll(r)), key) for key, r in candidates.items())
            for rank, (length, key) in enumerate(ranked, 1):
                named = (row["number"], survey, key) == ("9", "KML", "6")
                if rank > 1 and length > 800 and not named:
                    continue
                r = candidates[key]
                reading = {"KML": "as printed in KML", "A": "1984 whole cm", "B": "1984 Ho-Ia cm",
                           "Midono": "1986 whole cm"}[survey]
                yield dict(number=row["number"], survey=survey, identifier=key, rank=rank,
                           separation_m=rounded(length, 1), within_800m=length <= 800, dainichido_check=named,
                           place=r.get("site", ""), convention=reading,
                           whole_cm=r.get("reading", "") if survey == "A" else "270" if key == "NK86" else "",
                           opening=r.get("A", r["reading"] if survey == "B" else ""), following=r.get("B", ""))


def build(article=None, tiles=None, geocoder=None):
    check(FILES)
    meta = controls()
    info = seed(meta["fig4"])
    data = json.loads(TERRAIN.read_bytes())
    if article or tiles:
        require(article and tiles, "Supply both --article and --tiles for the terrain replay")
        for n in (20, 22, 23, 26, 29, 31, 32, 36, 38):
            page(article, n)
        verify_native(article, tiles, info, data)
    symbols = {r["symbol"]: kml_ll(r) for r in read_csv(SYMBOLS)}
    variants = station_solutions(info, data["fits"])
    observations = list(registered(info, data, symbols, variants, geocoder))
    catalogue = list(ledger({r["number"]: r for r in observations}))
    outputs = {
        "stations.csv": observations, "survey.csv": catalogue, "chemistry.csv": list(juvenile()),
        "accounts.csv": list(accounts(catalogue)),
        "crystals.csv": list(crystals(meta)), "subtraction.csv": list(subtraction(meta)),
        "neighbours.csv": list(nearby(observations)),
        "alignments.csv": list(diagnostics(meta["fig4"], info, data, symbols, variants)),
    }
    files = {OUTPUT/name: as_csv(rows) for name, rows in outputs.items()}
    provenance = dict(paper=meta["paper"], sources_sha256={p.name: h for p, h in FILES.items()},
                      geographic_choice="affine", geocoder=GEOCODE, Fe2O3_to_FeO=FE_TO_FEO,
                      outputs_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"survey-provenance.json"] = json_bytes(provenance)
    return files


def save(outputs, verify):
    for path, raw in outputs.items():
        if verify:
            require(path.read_bytes() == raw, f"Recheck {path}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--geocoder", type=Path)
    args = parser.parse_args()
    save(build(args.article, args.tiles, args.geocoder), args.verify)


if __name__ == "__main__":
    main()
