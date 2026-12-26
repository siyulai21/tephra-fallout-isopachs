"""Assess alternative field readings and coverage of the registered airfall surveys."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.wrapped_angular.toya_caulle_sensitivity import run_scenarios
from src.empirical_isopach.core.audit import audited_data
from benchmarks.wrapped_angular import wrapped_input
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol
from src.empirical_isopach.visualization.deposit_field import open_field


def signed_principal(slug, folder):
    """Use the original conditioning and quadrature for an already completed reference run."""
    data, meta = audited_data(wrapped_input(slug))
    view, _ = open_field(folder, meta)
    report = json.loads((folder / "report.json").read_text())
    integral = (folder / "earth-integrals.json").read_bytes()
    if sha256(integral).hexdigest() != report["artifacts_sha256"]["earth-integrals.json"]:
        raise ValueError(f"Earth integration differs from the original fit for {slug}")
    mode = effective_mode(data.xy, meta["vent_lonlat"][1])
    if report.get("observation_model") != "all-site" or report["protocol"] != protocol(mode):
        raise ValueError(f"Reference packet has a different survey model for {slug}")
    return view.deposit, report["fit"], json.loads(integral)


def select(slug, field, value):
    rows = read_csv(ROOT / "data/audits" / slug / "localities.csv")
    selected = [r["id"] for r in rows if r["kind"] and r[field] == value]
    if not selected:
        raise ValueError(f"No {field}={value} at {slug}")
    return selected


def review(slug):
    if slug == "mount-st-helens-1980" and wrapped_input(slug).name.endswith("reinspection-fitting.csv"):
        from benchmarks.helens_reinspection import sensitivity

        return sensitivity()
    if slug == "vesuvius-1631":
        from benchmarks.mediterranean_airfall import centimetres

        rows = read_csv(ROOT / "data/audits" / slug / "localities.csv")
        floor = {r["id"]: ("lower_limit", max(centimetres(r["main_m"]), centimetres(r["ash_m"])), "")
                 for r in rows if r["main_m"] and r["ash_m"]}
        points = ["DV1631-494", "SV-G3C", "DV1631-020", "DV1631-299", "DV1631-231", "TM23-1"]
        return 1, points, {
            "without-Monticchio": (["TM23-1"], {}),
            "older-lake-thickness": ([], {"TM23-1": ("measurement", 0.9, "")}),
            "without-villa": (["SV-G3C"], {}),
            "without-Pila13": (["DV1631-494"], {}),
            "without-lake-and-Pila13": (["TM23-1", "DV1631-494"], {}),
            "without-T11bis": (["DV1631-020"], {}),
            "without-Nola-Croce-S6": (["DV1631-231", "DV1631-232", "DV1631-233"], {}),
            "without-ash-only": (select(slug, "source_class", "Late ash only"), {}),
            "larger-component-floor": ([], floor),
            "measured-beds-only": (select(slug, "kind", "lower_limit"), {}),
            "Di-Vito-only": (["SV-G3C", "TM23-1"], {}),
        }
    if slug == "vesuvius-pollena-472":
        return 4, ["DV472-028", "DV472-120", "DV472-387", "DV472-307"], {
            "measured-beds-only": (select(slug, "kind", "lower_limit"), {}),
            "without-Ariano-Irpino": (["DV472-307"], {}),
            "Ariano-main-only": ([], {"DV472-307": ("lower_limit", 5, "")}),
            "without-thick-ash-only": (["DV472-028", "DV472-120", "DV472-387"], {}),
        }
    if slug == "fuji-1707":
        return 1, ["HO-A-040", "HO-A-028", "HO-A-072", "HO-A-076"], {
            "without-Hongo": (["HO-A-072"], {}),
            "without-Ichihara": (["HO-A-076"], {}),
            "without-proximal-maximum": (["HO-A-040"], {}),
            "without-SPEED": (["HO-A-028"], {}),
            "SPEED-map-label": ([], {"HO-A-028": ("measurement", 4, "")}),
        }
    ledger = ROOT / "data/audits" / slug / "localities.csv"
    if slug == "mocho-pirehueico":
        ledger = ROOT / "data/replay/mocho-pirehueico-pre-column-f/localities.csv"
    records = [r for r in read_csv(ledger) if r["kind"]]

    def group(*prefixes):
        return [r["id"] for r in records if r["id"].startswith(prefixes)]

    if slug == "askja-1875":
        positions = {r["id"]: ("position", r["scale_lon"], r["scale_lat"])
                     for r in records if r["panel"] == "regional"}
        sections = ("ASK-X1", "ASK-0761")
        alternative = {r["id"]: ("position", r["scale_lon"], r["scale_lat"])
                       for r in records if r["id"] in sections}
        return 1, ["ASK-D-017", "ASK-D-026", "ASK-D-069", *sections, "ASK-D-093"], {
            "without-new-sections": (list(sections), {}),
            "without-X1": (["ASK-X1"], {}),
            "without-0761": (["ASK-0761"], {}),
            "without-nearby-Sparks": (["ASK-D-011", "ASK-D-016"], {}),
            "alternate-rim-registration": ([], alternative),
            "without-proximal-inset": ([r["id"] for r in records if r["panel"] == "proximal"], {}),
            "without-distal-2mm": (["ASK-D-069", "ASK-D-070"], {}),
            "without-coastal-sites": (["ASK-D-080", "ASK-D-093", "ASK-D-111"], {}),
            "without-216cm-minimum": (["ASK-D-008"], {}),
            "ambiguous-009-thicker": ([], {"ASK-D-009": ("measurement", 180, ""),
                                           "ASK-D-010": ("measurement", 35, "")}),
            "ambiguous-010-thicker": ([], {"ASK-D-009": ("measurement", 35, ""),
                                           "ASK-D-010": ("measurement", 180, "")}),
            "alternate-regional-registration": ([], positions),
        }
    if slug == "el-chichon-1982":
        return 1, ["ECB-049", "ECB-050", "ECB-048", "ECB-074"], {
            "without-western-site": (["ECB-074"], {}),
            "without-coordinate-conflict": (["ECB-048"], {}),
            "projected-position": ([], {"ECB-048": ("position", "-93.170833333", "17.362499996")}),
            "without-proximal-maxima": (["ECB-049", "ECB-050"], {}),
        }
    if slug == "mount-st-helens-1980":
        return 1, ["MSH-CAREY1", "MSH-JD1", "MSH-MORTON", "MSH-TBUNKNOWN"], {
            "without-Missoula-loading-equivalents": (group("MSH-TB"), {}),
            "without-contested-JD-readings": (["MSH-JD1", "MSH-JD21"], {}),
            "without-western-towns": (["MSH-MORTON", "MSH-MOSSYROCK"], {}),
            "without-June-ASW-transect": (group("MSH-ASW6_"), {}),
        }
    if slug == "taupo-232":
        return 1, ["RNC-007", "RNC-080", "RNC-165", "RNC-073"], {
            "without-map-and-zero-based-ranges": (["RNC-165", "RNC-005", "RNC-014", "RNC-082", "RNC-123"], {}),
            "Waiwhiowhio-ceiling-only": ([], {"RNC-165": ("upper_limit", 2, "")}),
            "alternate-figure-ranges": ([], {"RNC-075": ("interval", .2, .4), "RNC-077": ("interval", 4, 5),
                                              "RNC-092": ("interval", .2, 1), "RNC-110": ("interval", .2, .3)}),
        }
    if slug == "kikai-akahoya":
        return 4, ["KA-2023020516", "KA-2022102602", "KA-MIY88", "KA-2023051116"], {
            "without-A2-mixtures": (select(slug, "kind", "interval"), {}),
            "without-Iwojima-minima": (["KA-2023020501", "KA-2023020510", "KA-2023020516"], {}),
            "without-recovered-components": (["KA-2022050304", "KA-2022102301", "KA-2022102602"], {}),
            "single-component-minima": ([], {"KA-2022102602": ("lower_limit", 10, ""),
                                              "KA-2022050404": ("lower_limit", 38, ""),
                                              "KA-2022050409": ("lower_limit", 38, ""),
                                              "KA-2023010711": ("lower_limit", 24, "")}),
            "without-excavation": (["KA-MIY88"], {}),
        }
    if slug == "hudson-1991":
        alternate = read_csv(ROOT / "data/audits" / slug / "map-alternative.csv")
        positions = {r["id"]: ("position", r["Lon"], r["Lat"]) for r in alternate}
        return 1, ["H91-K27", "H91-B09", "H91-LJe14B-E1", "H91-LA91", "H91-N02", "H91-PM"], {
            "without-argentine-towns": (["H91-LA91", "H91-PM"], {}),
            "without-perito-moreno": (["H91-PM"], {}),
            "perito-cleanup": ([], {"H91-PM": ("measurement", 2, "")}),
            "perito-electricity": ([], {"H91-PM": ("measurement", 6, "")}),
            "without-los-antiguos": (["H91-LA91"], {}),
            "los-antiguos-village-report": ([], {"H91-LA91": ("measurement", 20, "")}),
            "without-lake-cores": (group("H91-C-", "H91-LJe14B-E1"), {}),
            "without-2020-survey": (group("H91-C-", "H91-T-"), {}),
            "without-map": (group("H91-B"), {}),
            "town-anchor-registration": ([], positions),
            "without-town-reports": (group("H91-N"), {}),
            "without-sections": (group("H91-K"), {}),
        }
    if slug == "mocho-neltume":
        return 4, ["SD6-092", "MC4-CT1", "MC4-PAL", "MC4-CUR"], {
            "without-thickest-outcrop": (["SD6-092"], {}),
            "without-minima": (select(slug, "kind", "lower_limit"), {}),
            "without-cross-border-section-and-core": (["MC4-CT1", "MC4-CU1"], {}),
            "without-Palguin-log": (["MC4-PAL"], {}),
            "zoned-basal-portion-only": ([], {"SD6-036": ("lower_limit", 7, "")}),
        }
    if slug == "mocho-pirehueico":
        return 4, ["SD6-109", "SD6-107", "MC5-LT", "MC5-JUN"], {
            "without-column-E": (["SD6-109"], {}),
            "column-E-workbook": ([], {"SD6-109": ("measurement", 145, "")}),
            "column-E-pumice-only": ([], {"SD6-109": ("lower_limit", 220, "")}),
            "without-resolved-coordinates": (["SD6-110", "SD6-121"], {}),
            "without-Cottet": (group("MC5-C", "MC5-LT"), {}),
            "without-Tromen": (["MC5-LT"], {}),
            "Tromen-ceiling-only": ([], {"MC5-LT": ("upper_limit", 1.5, "")}),
            "disputed-14m-at-thesis-position": ([], {"SD6-107": ("measurement", 1400, "")}),
        }
    if slug == "mocho-huilo":
        return 4, ["SD6-140", "MC9-T2", "MC9-CT17", "SD6-166"], {
            "without-high-flank-outcrops": (["SD6-140", "SD6-141"], {}),
            "without-column-E": (["SD6-138"], {}),
            "without-Liquine": (["MC9-T2"], {}),
            "without-western-ceiling": (["SD6-174"], {}),
            "mixed-core-complete-host-assumption": ([], {"MC9-CT17": ("upper_limit", 3.1, "")}),
        }
    if slug == "mocho-enco":
        return 4, ["SD6-215", "SD6-228", "MC15-CT53", "SD6-186"], {
            "without-photo-O-position": (["SD6-228"], {}),
            "without-maximum": (["SD6-215"], {}),
            "chemistry-supported": (select(slug, "chemistry", "n"), {}),
            "mixed-core-complete-host-assumption": ([], {"MC15-CT53": ("upper_limit", 19.5, "")}),
        }
    raise ValueError(f"No survey scenarios for {slug}")


CASES = (
    "askja-1875", "el-chichon-1982", "vesuvius-pollena-472", "vesuvius-1631", "fuji-1707", "mount-st-helens-1980", "taupo-232",
    "kikai-akahoya", "hudson-1991", "mocho-neltume", "mocho-pirehueico", "mocho-huilo", "mocho-enco",
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="SLUG")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--principal", type=Path, help="Read the reference fit from this signed results directory")
    parser.add_argument("--checkpoints", type=Path, help="Resume individual scenarios from a scratch folder")
    args = parser.parse_args()
    if args.principal and (args.verify or len(args.cases) != 1):
        parser.error("--principal requires one case and a fresh sensitivity run")
    if args.checkpoints and args.verify:
        parser.error("--verify reads the published table only")
    for case in args.cases or CASES:
        threshold, stations, variants = review(case)
        original = signed_principal(case, args.principal) if args.principal else None
        run_scenarios(case, args.verify, {"principal": ([], {}), **variants}, stations, threshold,
                      principal=original, checkpoints=args.checkpoints)
