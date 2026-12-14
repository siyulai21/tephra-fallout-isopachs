"""Challenge the decimal reanalysis independently of the fitting software."""

import csv
from decimal import Decimal as D
from io import StringIO
import math
from xml.etree import ElementTree

import pytest

from benchmarks import calbuco_signed_results as c


def test_all_stored_bytes_rebuild():
    results = c.reproduce()
    assert len(results) == 7
    for name, payload in results.items():
        assert (c.STUDY / name).read_bytes() == payload
    assert len(ElementTree.fromstring(results["limits.svg"]).findall(".//{*}circle")) == 11  # Ten sites and the key


def test_directional_readings_vs_smoothed_profiles():
    rows = list(csv.DictReader(StringIO(c.reproduce()["probes.csv"].decode())))
    for name in c.CASES:
        subset = [r for r in rows if r["case"] == name]
        assert len(subset) == 10
        assert {r["site"] for r in subset if r["opposite_iqr"] == "0"} == {"V-Cz.17", "V-Cz.18", "V-CAL002"}
        for r in subset:
            bound = float(r["bound_cm"])
            if r["source"] == "upper":
                opposite = float(r["q25_cm"]) > bound
            else:
                opposite = float(r["q75_cm"]) < bound
            assert int(r["opposite_iqr"]) == opposite
        if name in ("extra", "extra-public"):
            assert sum(r["model"] == "upper" for r in subset) == 6
        else:
            assert sum(r["model"] == "absent" for r in subset) == 2
    assert sum(r["model"] == "lower" for r in rows) == 12
    assert not c.beyond({"candidate_kind": "lower", "lower_cm": "1"}, [D(".2"), D(".6"), D("1")])


def test_percentages_log_interaction_and_lower_reversal():
    cases = c.load_records()
    values = {k: float(d["maps"]["quartile_maps_km3"][1]) for k, d in cases.items()}
    delta, interaction = c.contrast(cases)
    assert len(delta) == 8
    for (a, b), d in delta.items():
        assert float(d) == pytest.approx(
            math.expm1(math.log(values[b]) - math.log(values[a])) * 100, abs=1e-10
        )
        assert abs(d) < 10
    assert float(delta["inherited", "signed"]) == pytest.approx(-1.159794708)
    assert delta["inherited", "lower"] < 0 < delta["upper", "signed"]
    assert delta["signed", "upper"] < 0 < delta["extra", "extra-public"]
    assert float(interaction) == pytest.approx(
        math.log(values["signed"] / values["upper"]) - math.log(values["lower"] / values["inherited"]),
        abs=1e-14,
    )


@pytest.mark.parametrize(
    "issue",
    [
        "count",
        "annulus",
        "completion",
        "draws",
        "scramble",
        "historical",
        "refinement",
        "flag",
        "probe",
        "status",
    ],
)
def test_success_flag_alone_is_insufficient(issue):
    name = "inherited" if issue == "historical" else "signed"
    r = c.load_records()[name]
    if issue == "count":
        r["identity"]["events"][1] = 3
    if issue == "annulus":
        r["maps"]["annulus_maps_km3"][-1][1] += D(".01")
    if issue == "completion":
        r["completion"]["minimum_margin_log_cm"]["lower"] = D("-2e-10")
    if issue == "draws":
        r["completion"]["population"] = 4096
    if issue == "scramble":
        r["corrections"][1]["log_evidence_correction"] = 1
    if issue == "historical":
        r["profiles"]["legacy"]["junin_1cm_last_km"] = 70
    if issue == "refinement":
        r["maps"]["relative_refinement"][2] = D(".01")
    if issue == "flag":
        r["numerics"]["passed"] = False
    if issue == "probe":
        r["profiles"]["signed_sites_cm"]["V-Cz.9"][2] = 0
    if issue == "status":
        r["profiles"]["ray_status"]["junin_1cm_last_km"] = "at search limit"
    with pytest.raises(ValueError):
        c.verify(name, r)
