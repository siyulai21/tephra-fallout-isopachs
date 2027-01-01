import json
from hashlib import sha256

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from benchmarks.phase_sources import baseline
from benchmarks.japanese_caldera_airfall import ROOT, SOURCE, build, read_csv
from benchmarks.wrapped_angular import wrapped_records
from src.empirical_isopach.core.catalog import datasets, resolve_dataset


def test_caldera_inputs_replay_and_spatial_coverage():
    for slug, (reviewed, accepted, probes) in {
        "aira-osumi": (500, 178, 5), "shikotsu-1": (398, 292, 13)
    }.items():
        for path, content in build(slug).items():
            assert path.read_bytes() == content
        audit = ROOT / "data/audits" / slug
        evidence = read_csv(audit / "localities.csv")
        fitted = [r for r in evidence if r["kind"]]
        assert len(evidence) == reviewed
        assert len(fitted) == len({(r["longitude"], r["latitude"]) for r in fitted}) == accepted
        cells = read_csv(audit / "coverage.csv")
        assert len({(cell["sector"], cell["from_km"]) for cell in cells}) == 48
        for kind in ("measurement", "lower_limit", "upper_limit", "interval"):
            assert sum(int(c[kind]) for c in cells) == sum(r["kind"] == kind for r in fitted)
        assert sum(int(c["archive_probe"]) for c in cells) == probes
        originals = {"aira-osumi": ("kobayashi1983.pdf", "5576df3d0db7890a5895e2f6fae9f43cf7f85613d43d212908f1aa360f63f90f"),
                     "shikotsu-1": ("kakuwa2013.pdf", "6a09f361a1ec0b9e69ffa40b3d891aa46b1541dedb984b07126f114cd7d16558")}
        filename, expected = originals[slug]
        original = SOURCE / slug / "figures" / filename
        guide = (SOURCE / slug / "README.md").read_text(encoding="utf-8")
        assert filename in guide and expected in guide
        if original.exists():
            assert sha256(original.read_bytes()).hexdigest() == expected
        # The exact field map or panel remains a compulsory cross-check.
        panel, digest = {
            "aira-osumi": ("kobayashi-fig3.png", "c0a2f489cd59c15378da2d3f918c91bcbbef13de9e1519417e00fc1796f1e609"),
            "shikotsu-1": ("kakuwa-fig1b.png", "66afa5e15aa93388245cdd4cb0d7421f5f91c57e0e5e748dd6739833cad37a79"),
        }[slug]
        assert sha256((SOURCE / slug / panel).read_bytes()).hexdigest() == digest


def source_sites(slug):
    source = baseline(next(r for r in datasets() if r["slug"] == slug))
    return {r["EvidenceID"]: r for r in read_csv(source["path"])}


def accepted(slug):
    return {r["EvidenceID"]: r for r in read_csv(resolve_dataset(slug))}


def test_shikotsu_core_constraints_and_archived_station_order():
    case = next(r for r in datasets() if r["slug"] == "shikotsu-1")
    original, = wrapped_records([case])
    old = {r["EvidenceID"]: r for r in read_csv(original["path"])}
    current = accepted(case["slug"])
    chitose = [f"C80-{i}" for i in (199, 170, 233, 171, 188, 312, 299, 298, 229)]
    logs = read_csv(ROOT / "data/audits/shikotsu-1/taisho.csv")
    taisho = {r["Candidate"]: r for r in logs if r["Decision"] == "accept"}
    assert len(logs) == 36 and len(taisho) == 27
    obihiro_logs = read_csv(ROOT / "data/audits/shikotsu-1/obihiro.csv")
    obihiro = {r["Candidate"]: r for r in obihiro_logs if r["Decision"] == "accept"}
    assert len(obihiro_logs) == 36 and len(obihiro) == 22
    churui_logs = read_csv(ROOT / "data/audits/shikotsu-1/churui.csv")
    churui = {r["Candidate"]: r for r in churui_logs if r["Decision"] == "accept"}
    assert len(churui_logs) == 42 and len(churui) == 27
    tokachi_logs = read_csv(ROOT / "data/audits/shikotsu-1/tokachi.csv")
    tokachi = {r["Candidate"]: r for r in tokachi_logs if r["Decision"] == "accept"}
    assert len(tokachi_logs) == 46 and len(tokachi) == 17
    columns = read_csv(ROOT / "data/audits/shikotsu-1/kamisatsunai.csv")
    kamisatsunai = {r["Candidate"]: r for r in columns if r["Decision"] == "accept"}
    assert len(columns) == 36 and len(kamisatsunai) == 17
    assert {"KS79-20", "KS79-32", "KS79-28"}.isdisjoint(current)
    for key, field in kamisatsunai.items():
        if key == "KS79-19":
            continue
        span = int(field["BaseY"]) - int(field["TopY"])
        scale = float(field["ScalePxPerMetre"])
        assert int(field["Lower_cm"]) == 100 * (span - 6) // (scale + 4)
        assert int(field["Upper_cm"]) == -(-100 * (span + 6) // (scale - 4))
    candidates = read_csv(ROOT / "data/audits/shikotsu-1/taiki.csv")
    taiki = {r["Candidate"]: r for r in candidates if r["Decision"] == "accept"}
    assert len(candidates) == 66 and len(taiki) == 17
    assert current.keys().isdisjoint(r["Candidate"] for r in candidates if r["Decision"] == "hold")
    printed = {"TK74-71B80802": "85", "TK74-71B80902": "38", "TK74-71B81201": "16", "K72-Me-01": "80"}
    for key, field in taiki.items():
        assert int(field["Separation_m"]) > 600
        if key in printed:
            continue
        span = int(field["BaseY"]) - int(field["TopY"])
        scale = float(field["ScalePxPerMetre"])
        assert int(field["Lower_cm"]) == 100 * (span - 6) // (scale + 4)
        assert int(field["Upper_cm"]) == -(-100 * (span + 6) // (scale - 4))
    assert {"NU89-02", "NU89-15"}.isdisjoint(tokachi)
    assert {"CH03-12", "CH03-15", "CH03-17"}.isdisjoint(churui)
    # Check the archived sequence independently of subsequent survey additions.
    archive = [*old, "IRG-2020", "K83-SZ", "K83-KR", "H01-GZ", "N00-02",
               *chitose, *taisho, *obihiro, *churui, *tokachi, *kamisatsunai, *taiki]
    archived_ids = set(archive)
    assert "S139" in archived_ids and "S139" not in current
    assert [k for k in current if k in archived_ids] == [k for k in archive if k != "S139"]
    reported = read_csv(ROOT / "data" / case["reported_file"])
    assert list(current) == [r["EvidenceID"] for r in reported]
    for field in read_csv(ROOT / "data/audits/shikotsu-1/konsen.csv"):
        key = field["EvidenceID"]
        if field["SectionCompleteness"] == "partial" and field["Kind"] == "upper_limit":
            assert key not in current  # A lens alone cannot cap the whole local fall.
            continue
        assert (key in archived_ids) == (field["Decision"] == "update")
        for column in ("Lon", "Lat", "Kind", "Limit_cm", "Lower_cm", "Upper_cm"):
            assert current[key][column] == field[column]
    for key, log in (taisho | obihiro | churui | tokachi | kamisatsunai | taiki).items():
        row = current[key]
        assert (row["Lon"], row["Lat"]) == (log["Lon"], log["Lat"])
        if key in printed:
            assert row["Kind"] == "measurement" and row["Thickness"] == log["Thickness"] == printed[key]
        elif key == "CH03-01":
            assert row["Kind"] == "measurement" and row["Thickness"] == log["Thickness"] == "15"
        elif key == "KS79-19":
            assert row["Kind"] == "measurement" and row["Thickness"] == log["Thickness"] == "65"
        elif key == "NU89-19":
            assert row["Kind"] == "measurement" and row["Thickness"] == log["Thickness"] == "45"
        elif log["Kind"] == "lower_limit":
            assert row["Kind"] == "measurement"
            assert row["Thickness"] == row["Reported_lower_limit_cm"] == log["Limit_cm"]
        else:
            assert row["Kind"] == log["Kind"] == "interval"
            assert (row["Lower_cm"], row["Upper_cm"]) == (log["Lower_cm"], log["Upper_cm"])
    assert current["C80-312"]["Thickness"] == current["C80-312"]["Reported_lower_limit_cm"] == "150"
    assert current["H01-GZ"]["Thickness"] == current["H01-GZ"]["Reported_lower_limit_cm"] == "490"
    assert current["K83-KR"]["Kind"] == "interval"
    fumonke = current["IRG-2020"]
    assert fumonke["Thickness"] == fumonke["Reported_lower_limit_cm"] == "140"
    assert [old[k]["Thickness"] for k in ("S189", "S191", "S192")] == ["28", "15", "10"]
    assert current["S191"]["Thickness"] == current["S191"]["Reported_lower_limit_cm"] == "8"
    for source in (case["reported_file"], baseline(case)["reported_file"], case["phases_file"]):
        rows = {r["EvidenceID"]: r for r in read_csv(ROOT / "data" / source)}
        assert (rows["S189"]["Lower_cm"], rows["S189"]["Upper_cm"]) == ("23", "28")
        assert abs(float(rows["S190"]["Lon"]) - (152 + 29.43 / 60)) < 1e-9
        assert (rows["S191"]["Kind"], rows["S191"]["Limit_cm"]) == ("lower_limit", "8")
        assert (rows["S192"]["Kind"], rows["S192"]["Limit_cm"]) == ("upper_limit", "10")
        assert (rows["S201"]["Lower_cm"], rows["S201"]["Upper_cm"]) == ("4", "24")
        assert {"S193", "S194"}.isdisjoint(rows)
    phases = {r["SectionID"]: r for r in read_csv(ROOT / "data" / case["phases_file"])}
    for key in ("S188", "S189", "S190", "S191", "S192", "S195", "S196", "S197", "S201"):
        coverage = "complete" if key in {"S188", "S195", "S196", "S197"} else "partial"
        assert (phases[key]["SectionCompleteness"], phases[key]["PhaseAttribution"]) == (coverage, "ambiguous")
        assert phases[key]["Phases"] == "pumice_fall|coignimbrite_ash|pumice_fall+coignimbrite_ash"
    mapped = [v for k, v in phases.items() if k.startswith("Y00-")]
    assert len(mapped) == 59
    assert {(v["Phases"], v["PhaseAttribution"]) for v in mapped} == {("Spfa1_package", "certain")}
    assert {v["SectionID"] for v in mapped if v["SectionCompleteness"] == "partial"} == {"Y00-005", "Y00-009"}
    for key in ("S199", "S200"):
        assert (phases[key]["SectionCompleteness"], phases[key]["PhaseAttribution"]) == ("complete", "unknown")
    for key, cm in (("KIM-MINA", "41"), ("CHI-SY", "35")):
        bed = phases[key]
        assert (bed["Phases"], bed["PhaseAttribution"]) == ("Spfa1_package", "certain")
        assert (bed["SectionCompleteness"], bed["Thickness"]) == ("complete", cm)
    exposure = phases["IRG-2020"]
    assert (exposure["Phases"], exposure["Kind"], exposure["Limit_cm"]) == (
        "Spfa1_package", "lower_limit", "140")
    assert (exposure["ThicknessCompleteness"], exposure["SectionCompleteness"]) == ("minimum", "partial")


def test_osumi_minima_duplicates_and_map_readings():
    rows = accepted("aira-osumi")
    assert {k: rows[k]["Reported_lower_limit_cm"] for k in ("G013", "G016", "G017")} == {
        "G013": "300", "G016": "4000", "G017": "4000"
    }
    assert rows["R007"]["Thickness"] == "17" and rows["R008"]["Thickness"] == "15"
    assert rows["K83-69"]["Thickness"] == "1000" and rows["G025"]["Thickness"] == "2"
    assert not {"G026", "R041", "K83-42", "K83-63", "HANAOKA"} & rows.keys()
    np.testing.assert_allclose([float(rows["K83-69"][k]) for k in ("Lon", "Lat")], [130.9163, 31.4425], atol=0.0001, rtol=0)
    reg = read_csv(ROOT / "data/audits/aira-osumi/map-registration.csv")
    checks = [float(r["native_offset_km"]) for r in reg if r["role"] == "check"]
    assert len(checks) == 8 and max(checks) < 0.43


def test_shikotsu_holes_and_preserved_minima():
    rows = accepted("shikotsu-1")
    for key, minutes, seconds, thickness in [
        ("S199", 10, 35.90, 16), ("S200", 11, 1.20, 15), ("S201", 10, 38.28, None)
    ]:
        if thickness is None:
            assert rows[key]["Kind"] == "interval" and not rows[key]["Thickness"]
        else:
            assert int(rows[key]["Thickness"]) == thickness
        assert abs(float(rows[key]["Lat"]) - (41 + minutes / 60 + seconds / 3600)) < 1e-8
    assert rows["S190"]["Thickness"] == rows["S190"]["Reported_lower_limit_cm"] == "11.5"
    assert rows["S031"]["Kind"] == "upper_limit" and rows["S031"]["Limit_cm"] == "10"
    assert rows["S195"]["Thickness"] == "0.2" and rows["MD179-3299-14-135"]["Thickness"] == "0.5"
    assert len([k for k in rows if k.startswith("MD179-")]) == 3
    assert not {"S009", "S062", "S193", "S194", "S207", "S211", "150513-3", "GUIDE-2"} & rows.keys()
    archive = json.loads((ROOT / "data/audits/shikotsu-1/archive-sites.json").read_text())
    patches = [site for site in archive["sites"] if site["id"].startswith("MD179-3301")]
    assert len(patches) == 1 and patches[0]["reading"] == "unclear_thickness"


def test_second_review_field_semantics_and_station_identity():
    rows = accepted("shikotsu-1")
    assert (rows["NP02"]["Thickness"], rows["NP02"]["Lon"], rows["NP02"]["Lat"]) == ("7", "150.10", "40.48")
    for key, ceiling in (("ODP1150A", "7"), ("HEPCO-3", "2")):
        assert rows[key]["Kind"] == "upper_limit" and rows[key]["Limit_cm"] == ceiling
        assert not rows[key]["Thickness"]
    for key, cm in (("KIM-MINA", "41"), ("OKA-KHD1", "110"), ("OKA-NGA2", "30"), ("OKA-L1", "30")):
        assert rows[key]["Thickness"] == cm
    assert abs(float(rows["KIM-MINA"]["Lat"]) - 42.95884) < 0.00002
    assert rows["S190"]["Site"] == "MR98-03 PC1"
    register = read_csv(ROOT / "data/audits/shikotsu-1/map-registration.csv")
    assert len(register) == len({r["id"] for r in register}) == 129
    assert "Y00-045" not in rows and rows["S060"]["Thickness"] == "600"
    selected = [r for r in register if r["id"] in rows]
    assert len(selected) == 59
    assert all(r["raw_cm"] == rows[r["id"]]["Thickness"] and float(r["nearest_km"]) >= 3.5 for r in selected)
    osumi = accepted("aira-osumi")
    for key, cm in (("KPM-V2-19", "1000"), ("KPM-V2-32", "120"), ("SH65-MIN", "200")):
        assert osumi[key]["Reported_lower_limit_cm"] == osumi[key]["Thickness"] == cm
    assert "KPM-V1-USH" not in osumi and osumi["SH65-KIT"]["Thickness"] == "300"
    assert len([k for k in osumi if k.startswith("FK00-")]) == 12
    assert osumi["FK00-06"]["Thickness"] == "75" and osumi["FK00-08"]["Reported_lower_limit_cm"] == "200"


def test_osumi_basal_phases_and_independent_subsurface_contacts():
    sites = source_sites("aira-osumi")
    assert sites["UWA-UT"]["Thickness"] == "2"
    assert sites["K05-2001"]["Thickness"] == "1025"
    np.testing.assert_allclose([float(sites["SG06-AOS"][k]) for k in ("Lon", "Lat")],
                               [135 + 52/60 + 57/3600, 35 + 35/60 + 8/3600], atol=1e-7, rtol=0)
    probes = json.loads((ROOT / "data/audits/aira-osumi/archive-sites.json").read_text())["sites"]
    sg93 = next(site for site in probes if site["id"] == "SG93-AOS")
    np.testing.assert_allclose([sg93["longitude"], sg93["latitude"]],
                               [135 + 53/60 + 7.5/3600, 35 + 34/60 + 51/3600], atol=1e-7, rtol=0)
    for key, value in (("WAK-WB3", "0.5"), ("SG06-AOS", "27.2"), ("K05-1011", "6500"),
                       ("K05-3009", "1000"), ("K05-3012", "9200")):
        assert (sites[key]["Kind"], sites[key]["Limit_cm"], sites[key]["Thickness"]) == ("upper_limit", value, "")
    for key, low, high in (("SER-HOSB", "0.3", "0.5"), ("MIZ-I", "10", "19")):
        assert (sites[key]["Kind"], sites[key]["Lower_cm"], sites[key]["Upper_cm"]) == ("interval", low, high)
    assert {k: r["Limit_cm"] for k, r in sites.items() if k.startswith("KM99-") and r["Kind"] == "upper_limit"} == {
        "KM99-08": "5", "KM99-13": "2", "KM99-14": "1", "KM99-16": "1", "KM99-17": "1", "KM99-18": "2",
    }
    assert sites["KM99-09"]["Thickness"] == "5"
    assert len([k for k in sites if k.startswith("K05-")]) == 16
    assert len(read_csv(SOURCE / "aira-osumi/kubota-appendix3.csv")) == 225
    assert {k: r["Thickness"] for k, r in sites.items() if k.startswith("N88-")} == {
        "N88-01": "1.5", "N88-02": "4", "N88-03": "4", "N88-04": "1",
    }
    assert {k: sites[k]["Reported_lower_limit_cm"] for k in ("UC67-NAG", "UC67-EBI")} == {
        "UC67-NAG": "300", "UC67-EBI": "100",
    }
    assert not {"K05-5204", "K05-5217", "K05-3301", "R021", "SG93-AOS", "KM99-07", "KM99-20"} & sites.keys()


def test_shikotsu_excavation_ranges_and_exposed_packages():
    sites = source_sites("shikotsu-1")
    assert (sites["S129"]["Kind"], sites["S129"]["Lower_cm"], sites["S129"]["Upper_cm"]) == ("interval", "10", "40")
    for key, cm in (("150513-1", "450"), ("HAM-3", "200"), ("OPP-B1", "300")):
        assert sites[key]["Reported_lower_limit_cm"] == sites[key]["Thickness"] == cm
    for key, cap in (("GUIDE-4", "320"), ("GUIDE-5", "250")):
        assert (sites[key]["Kind"], sites[key]["Limit_cm"]) == ("upper_limit", cap)
    assert sites["CHI-SY"]["Thickness"] == "35"
    assert not {"KOI-2", "CHI-SHI", "GUIDE-3", "S014", "OBI-04", "NUK-DUN"} & sites.keys()


def test_yamagata_reviewed_readings_and_overlooked_marker():
    folder = SOURCE / "shikotsu-1"
    receipt = json.loads((folder / "yamagata-review/registration.json").read_text())
    for filename, expected in receipt["sha256"].items():
        assert sha256((folder / filename).read_bytes()).hexdigest() == expected
    register = {r["id"]: r for r in read_csv(ROOT / "data/audits/shikotsu-1/map-registration.csv")}
    assert [register[k]["raw_cm"] for k in receipt["reviewed_ids"]] == ["50", "300", "80", "10", "53", "45", "35"]
    sites = source_sites("shikotsu-1")
    for key in ("Y00-068", "Y00-100", "Y00-119"):
        assert sites[key]["Thickness"] == register[key]["raw_cm"]
    for key, nearby in [("Y00-024", "S145"), ("Y00-047", "S079"), ("Y00-118", "S092"), ("Y00-129", "S077")]:
        assert key not in sites and nearby in sites and register[key]["nearest_record"] == nearby

    with Image.open(folder / "yamagata-review/reviewer-crop.png") as image:
        pix = np.asarray(image.convert("RGB"), dtype=float)
        grey = np.asarray(image.convert("L"), dtype=float) / 255
    x0, y0, x1, y1 = receipt["green_dot_box"]
    box = pix[y0:y1, x0:x1]
    y, x = np.where(box[:, :, 1] - np.maximum(box[:, :, 0], box[:, :, 2]) > 80)
    centre = np.array([x.mean() + x0, y.mean() + y0])
    np.testing.assert_allclose(centre, receipt["green_dot_centroid"])
    scale = np.array(receipt["screenshot_to_map"]["scale_xy"])
    offset = np.array(receipt["screenshot_to_map"]["offset_xy"])
    new = register[receipt["new_id"]]
    np.testing.assert_allclose(centre * scale + offset, [float(new["x_px"]), float(new["y_px"])], atol=0.05)
    # Independently align the printed lines in each withheld window of the submitted crop.
    with Image.open(folder / "yamagata-fig4.png") as image:
        source = image.convert("RGB").resize((image.width*2, image.height*2)).convert("L")
        ink = np.asarray(source, dtype=float) / 255
    for x0, y0, x1, y1 in receipt["check_boxes"]:
        y, x = np.mgrid[y0:y1, x0:x1]
        sx = 2 * (offset[0] + x * scale[0]) + 0.5
        sy = 2 * (offset[1] + y * scale[1]) + 0.5

        def residual(shift):
            sampled = map_coordinates(ink, [sy + 2*shift[1], sx + 2*shift[0]], order=1)
            return (sampled - grey[y, x]).ravel()

        shift = least_squares(residual, [0., 0.], loss="soft_l1", f_scale=0.1).x
        assert np.linalg.norm(shift) < 0.05
