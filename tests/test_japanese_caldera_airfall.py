import json
from hashlib import sha256

import numpy as np

from benchmarks.japanese_caldera_airfall import CASES, ROOT, SOURCE, build, read_csv


def test_caldera_inputs_replay_and_spatial_coverage():
    for slug, (reviewed, accepted, probes) in {
        "aira-osumi": (159, 113, 3), "shikotsu-1": (246, 222, 15)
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
        assert sha256((SOURCE / slug / "figures" / filename).read_bytes()).hexdigest() == expected


def accepted(slug):
    return {r["EvidenceID"]: r for r in read_csv(ROOT / "data/eruptions" / f"{CASES[slug][0]}_fit.csv")}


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
        ("S199", 10, 35.90, 16), ("S200", 11, 1.20, 15), ("S201", 10, 38.28, 9)
    ]:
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
