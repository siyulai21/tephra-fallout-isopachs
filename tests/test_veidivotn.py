"""Protect the V1477 field units, spatial contrasts and integration geometry."""
import json

import numpy as np
import pytest

from benchmarks import veidivotn as field
from benchmarks import veidivotn_sensitivity as study


def test_v1477_support_and_inventory():
    raw = field.read_csv(field.SOURCE)
    payload = field.build(raw)
    for path, contents in payload.items():
        assert contents == path.read_bytes()
    assert field.VENT == (-18.811, 64.118)
    report = json.loads(payload[field.AUDIT / "provenance.json"])
    assert report["distance_check"]["caption_offset_km"] == pytest.approx(.462, abs=.001)
    assert report["distance_check"]["proximal_shift_km"] == pytest.approx(.675, abs=.001)
    inventory = json.loads(payload[field.AUDIT / "archive-sites.json"])
    withheld = {s["id"]: s["reading"] for s in inventory["sites"]}
    assert withheld == {"V1477-06": "unclear_thickness", "H16-C135": "inspected_no_bed",
                        "H16-020808": "inspected_no_bed", "H16-160708": "attribution_uncertain",
                        "B21-KMK": "unclear_thickness"}
    reported = {r["EvidenceID"]: r for r in field.read_csv(field.REPORTED)}
    assert set(reported).isdisjoint(withheld)
    assert len(reported) == 43
    assert [r["Limit_cm"] for r in reported.values() if r["Kind"] == "lower_limit"] == [
        "192", "46", "56", "55", "17.50"]
    assert [r["Limit_cm"] for r in reported.values() if r["Kind"] == "upper_limit"] == ["0.7", "2"]
    assert (reported["B21-SD"]["Lower_cm"], reported["B21-SD"]["Upper_cm"]) == ("6", "7")
    assert float(reported["B21-RV"]["Lon"]) == pytest.approx(-16 - 3.245/60, abs=1e-8)
    raw[5]["thickness_cm"] = ">250"
    with pytest.raises(ValueError, match="edition"):
        field.build(raw)


def test_site_6_and_coverage_changes():
    data, meta = study.inputs("principal")
    assert meta["input_sha256"] == study.INPUT
    assert data.reported_minimum.sum() == 5
    for name, value in (("literal", 2.5), ("metres", 250.)):
        for prefix, size in (("", 44), ("survey-", 36)):
            sites, _ = study.inputs(prefix + name)
            assert len(sites.xy) == size
            # Canonical model order differs from field order. Section 6 is CSV line 7.
            (i,) = np.flatnonzero(sites.row_ids == 7)
            assert sites.reported_minimum[i]
            assert np.exp(sites.log_value[i]) == pytest.approx(value)
    assert not study.inputs("omit-tops")[0].reported_minimum.any()
    assert len(study.inputs("survey")[0].xy) == 35
    for name in ("northeast", "southwest"):
        shifted, info = study.inputs(name)
        assert field.GEOD.inv(*field.VENT, *info["vent_lonlat"])[2] == pytest.approx(7000.)
        np.testing.assert_array_equal(shifted.log_value[np.argsort(shifted.row_ids)],
                                      data.log_value[np.argsort(data.row_ids)])


def test_all_crossings_contribute_to_footprint():
    # A disk to r=1.5 on one ray, a detached annulus from r=1.5 to 2.5 on another.
    y = np.array([[1., -1.], [-1., 1.], [-1., -1.]])
    assert study.footprint([1., 2., 3.], y, 1.) == pytest.approx(np.pi*(1.5**2 + 2.5**2 - 1.5**2)/2)
    assert study.footprint([1., 2., 3.], y, 10.) == 0
    with pytest.raises(ValueError, match="outermost"):
        study.footprint([1., 2., 3.], -y, 1.)
