"""Review map recovery independently of the frozen S-18 and S-22 surveys."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json

import pytest

from benchmarks.pacific_fuji import ROOT, registry
from benchmarks.pacific_fuji_east import AUDIT, BASE, SLUG, build


@pytest.fixture(scope="module")
def supplement(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("kofuji")
    files = build(proposal_dir=scratch)
    for name, content in files.items():
        if name.parent == AUDIT:
            assert name.read_bytes() == content
    return scratch, files


def csv_rows(blob):
    return list(csv.DictReader(StringIO(blob.decode("utf-8-sig"))))


def test_kofuji_map_ties_and_chemistry(supplement):
    _, files = supplement
    details = json.loads(files[AUDIT/"provenance.json"])
    checked = csv_rows(files[AUDIT/"map-checks.csv"])
    assert Counter(r["status"] for r in checked) == {
        "agreement": 199, "rounded": 2, "ambiguous": 2, "shifted": 2, "hold": 10, "zero": 2,
        "reassigned": 1, "recover": 1, "profile": 1,
    }
    assert len(checked) == len({r["id"] for r in checked}) == 220
    assert sum(r["pick"] == "centroid" for r in checked) == 193
    controls = csv_rows(files[AUDIT/"map-registration.csv"])
    assert {r["panel"]: (int(r["marks"]), int(r["controls"])) for r in controls} == {
        "F11": (45, 33), "F31": (64, 56), "F32": (14, 11), "F38": (97, 81),
    }
    assert all(1950 <= float(r["graphic_2km_m"]) <= 2100 for r in controls)
    early = next(r for r in controls if r["panel"] == "F11")
    assert float(early["tokyo_error_m"]) < 100 < 500 < float(early["modern_error_m"])
    joint = [r for r in checked if r["loc_702"] == "173"]
    assert [(r["id"], r["label_cm"], r["paired_702_cm"]) for r in joint] == [
        ("YA20-F31-009", ">80", ""), ("YA20-F32-003", "39", "39"), ("YA20-F38-024", "200", "200")]
    assert all(r["control"] == "0" and r["nearest_702"] == "173" for r in joint)
    assert [round(float(r["paired_distance_m"])) for r in joint] == [150, 313, 160]
    for ref, expected in zip(details["cross_checks"], [8, 45], strict=True):
        assert len(ref["ties"]) == expected and "173" not in ref["ties"]
        assert ref["displacement_px"] < 2 and ref["maximum_displacement_omit_one_px"] < 2.5
    chem = {r["sample"]: r for r in csv_rows(files[AUDIT/"chemistry.csv"])}
    assert [(chem[k]["unit"], chem[k]["loc"]) for k in ("KF08", "KF09", "KF10")] == [
        ("S-22", "173"), ("S-19", "173"), ("S-18", "173")]
    others = [chem[k] for k in ("TRB13", "KT01", "SB04")]
    assert float(chem["KF10"]["Y_ppm"]) > max(float(r["Y_ppm"]) for r in others)
    assert float(chem["KF10"]["MgO_dry_pct"]) < min(float(r["MgO_dry_pct"]) for r in others)
    assert float(chem["KF10"]["Zr_ppm"]) == min(float(r["Zr_ppm"]) for r in others)


def test_kofuji_recovers_only_one_thickness(supplement):
    folder, files = supplement
    receipt = json.loads(files[AUDIT/"provenance.json"])
    old = receipt["previous_s18_sha256"]
    assert old["fitting.csv"] == BASE[SLUG]
    assert receipt["fitting_sha256"]["fuji-s22"] == BASE["fuji-s22"]
    assert all(sha256(files[folder/name]).hexdigest() == value for name, value in old.items())
    plan = json.loads((AUDIT.parent/"sensitivity-plan.json").read_bytes())
    assert plan["without-kofuji"]["fitting_sha256"] == old["fitting.csv"]
    assert plan["without-kofuji"]["reported_sha256"] == old["reported.csv"]
    assert plan["with-inno"]["changes"] == {"FJ702-143": ["measurement", 8]}
    assert "FJ702-173" in plan["without-northeast"]["omitted"]
    for stage, field in [("reported", "reported_file"), ("fitting", "file")]:
        data = (ROOT/"data"/registry(SLUG)[field]).read_bytes()
        original = csv_rows(files[folder/(stage+".csv")])
        rows = csv_rows(data)
        assert len(rows) == 86 and len(original) == 85
        assert [r for r in rows if r["EvidenceID"] != "FJ702-173"] == original
        k = next(r for r in rows if r["EvidenceID"] == "FJ702-173")
        assert (k["Lon"], k["Lat"]) == ("138.7728", "35.38155")
        assert "YA20-F31-009" in k["Reference"]
        if stage == "reported":
            assert (k["Kind"], k["Thickness"], k["Limit_cm"]) == ("lower_limit", "", "80")
        else:
            assert (k["Kind"], k["Thickness"], k["Reported_lower_limit_cm"]) == ("measurement", "80", "80")
    archive = json.loads(files[folder/"archive-sites.json"])
    before = {s["id"] for s in archive["sites"]}
    current = json.loads((AUDIT.parent/"archive-sites.json").read_bytes())
    after = {s["id"] for s in current["sites"]}
    assert after-before == {"FJ702-143", "YA20-F31-022"} and before-after == {"FJ702-173"}
