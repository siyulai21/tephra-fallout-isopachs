"""Coverage and geometry tests for the T1 follow-up. No eruption fits."""
from collections import Counter
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import aniakchak_1931_ash as geo
from benchmarks import aniakchak_1931_ash_figure as plot
from benchmarks import aniakchak_1931_ash_sources as audit


def released(name):
    return audit.read(geo.DEST / (name+".csv"))


def field(name):
    return audit.read(audit.EVIDENCE / (name+".csv"))


def test_field_profiles_and_ambiguous_identity():
    audit.check()
    contacts = field("contacts")
    assert Counter(r["pumice_color"] for r in field("sections")) == {
        "white": 30, "gray": 1, "tan": 1, "unmentioned": 5}
    assert [(r["site"], r["thickness"], r["sample"]) for r in contacts if r["units"] == "mm"] == [
        ("AC-02", "2-3", ""), ("AC-03", "3", "AC-03D"), ("AC-05", "1-2", "")]
    cases = audit.keyed(field("samples"), "sample")
    assert (cases["ANI-66A"]["text_layer"], cases["ANI-66A"]["text_unit"]) == ("C", "T2")
    assert (cases["ANI-56B"]["text_unit"], cases["ANI-56B_dupsampnumb"]["text_unit"]) == ("T2", "T1")
    cases["AC-03D"]["text_layer"] = "B"
    with pytest.raises(ValueError, match="AVO assignment AC-03D"):
        audit.check_field(cases, audit.keyed(field("sections"), "site"), contacts,
                          audit.keyed(audit.read(audit.SOURCE/"checks/mp164-samples.csv"), "sampleid"))


def test_avo_sample_links_and_analytical_references_differ():
    records = field("coverage")
    assert sum(int(r["link_6132"]) for r in records) == 24
    assert sum(int(r["paper1"]) > 0 for r in records) == 41
    assert {r["sample"] for r in records if int(r["link_6132"]) and int(r["paper1"])} == {
        "ANI-35", "ANI-37B", "ANI-38N"}
    assert {r["sample"] for r in records if int(r["paper1"]) and not int(r["link_3658"])} == {
        "ANI-31M", "97ANB-33"}
    fetch = field("archives")
    assert len({r["file"] for r in fetch}) == len(fetch) == 75
    assert [(r["form"], r["status"]) for r in fetch if not r["file"]] == [
        ("material_id=1&named_tephra%5B%5D=Aniakchak+1931", "HTTP 502")]
    pages = {r["url"].split("/")[-1] for r in fetch if r["role"] == "sample"}
    assert pages == {r["id"] for r in field("samples")}
    assert all(len(r["sha256"]) == 64 and int(r["bytes"]) > 0 for r in fetch if r["file"])
    queries = audit.keyed(field("queries"), "query")
    assert (queries["edifice2"]["labels"], queries["edifice2"]["ids"]) == ("129", "142")
    assert (queries["paper1"]["rows"], queries["paper1"]["matches_majors_6132"]) == ("88", "81")
    assert all(queries[k]["rows"] == "0" for k in ("names1", "names2", "allbeds1", "allbeds2"))


def test_replay_survey_geometries_and_gaps():
    for name, encoded in geo.products().items():
        assert encoded == (geo.DEST/name).read_bytes()
    assert plot.figure() == (geo.DEST/"support.svg").read_bytes()
    assert len(ElementTree.fromstring(plot.figure()).findall(".//{*}g")) == 37
    masks = released("masks")
    assert len(masks) == 9 and all(int(r["train_Gardner"]) in (2, 3, 5) for r in masks)
    assert all(not r["excluded_ash"] for r in masks)
    widest = released("widest")
    assert widest[1]["omitted"] == "30"
    assert float(widest[3]["gap_deg"]) < 142.50 < float(widest[4]["gap_deg"])
    adverse = [r for r in released("matched") if r["gap_at_least"] == r["support_at_most"] == "1"]
    assert {r["omitted"].split()[0] for r in adverse} == {"46", "47", "62", "66"}
    assert all(r["omitted"].split()[1:] == list(geo.ASH[1:]) for r in adverse)


def test_occupancy_wrap_annulus_and_duplicate_location():
    assert geo.occupancy(np.array([0., 44.999, 45., 359.999]), 0) == 3
    assert geo.occupancy(np.array([0., 22.499, 22.5, 359.999]), 22.5) == 2
    probe = np.array([[0., 1.5], [2., 0.], [0., -10.], [-12., 0.], [2., 0.]])
    s = geo.geometry(probe)
    assert (s["n"], s["positions"], s["below_12_km"], s["annulus_n"], s["gap_deg"]) == (5, 4, 3, 2, 90)
    assert geo.geometry(np.array([[1., 0.], [0., -2.], [-1., 0.]]))["gap_deg"] == 180
    for dup, omit in (("66-at-63", "omit-66"), ("66-at-63-no-west-ash", "omit-ash")):
        cases = audit.keyed(released("geometry"), "case")
        assert int(cases[dup]["n"]) == int(cases[omit]["n"])+1
        ignored = {"case", "omitted", "site_66", "n"}
        assert all(value == cases[omit][k] for k, value in cases[dup].items() if k not in ignored)


def test_census_alignment_and_field_neighbors():
    data = geo.survey()
    idx = {k: j for j, k in enumerate(data.ids)}
    assert set(data.names(data.gardner)) == {"AC-01", *geo.ASH[1:]}
    assert data.minima[idx["66"]] and data.intervals[idx["AC-05"]]
    assert all(not data.intervals[idx[s]] and not data.minima[idx[s]] for s in geo.ASH[1:4])
    neighbors = released("neighbors")
    assert [r["neighbor"] for r in neighbors if r["comparison"] == "inspected_no_bed"] == [
        "40", "38", "38", "38", "38"]
    counters = released("deletions")
    assert [(r["deletions"], r["both"]) for r in counters if r["membership"] == "all"] == [
        ("435897", "64"), ("85008", "4"), ("24", "4"), ("12", "2")]
    assert all(r["gap_at_least"] == r["support_at_most"] == "0" for r in counters
               if r["membership"] == "disjoint")
