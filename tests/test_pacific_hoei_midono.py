"""Checks for the 1986 section, distinct from phase-specific observations."""
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import pacific_hoei_midono as section
from benchmarks import pacific_hoei_midono_map as georef
from benchmarks.european_airfall import read_csv


def rows(name):
    return read_csv(section.OUTPUT/(name+".csv"))


def test_offline_section_and_registration():
    for label, build in [("section", section.build), ("map", georef.build)]:
        outputs = build()
        for path, data in outputs.items():
            assert path.read_bytes() == data
        meta = json.loads(outputs[section.OUTPUT/(label+"-provenance.json")])
        assert meta["tables_sha256"] == {
            p.name: sha256(b).hexdigest() for p, b in outputs.items() if p.suffix == ".csv"
        }


def test_midono_group_sums_and_independent_span_checks():
    # Sum each archived binary64 number exactly before the final binary64 rounding.
    # A straight sequential float sum changes two ties on Python 3.11.
    from fractions import Fraction as F

    meta = section.sources()
    layers = list(section.profile(meta))
    chart = meta["fig7"]
    ticks = chart["ticks_x"] + meta["fig8"]["ticks_x"]
    axes = [chart["height_axis_0_100_200_270"]] * 3 + meta["fig8"]["height_axis_0_100_200_270"]
    labels = ["Fig7a", "Fig7b", "Fig7c", "Fig8a", "Fig8b"]
    contacts = [F(str(v)) for v in meta["fig2"]["contacts_y"]]
    bar0, bar1 = (F(str(v)) for v in meta["fig2"]["scale_10cm_y"])
    count = 0
    for row in section.grouped(meta, layers):
        i, j = row["first_unit"] - 1, row["last_unit"]
        independent = {
            "Fig2_bar_cm": 10 * (contacts[i] - contacts[j]) / (bar1 - bar0),
            "Fig2_overall_cm": 270 * (contacts[i] - contacts[j]) / (contacts[0] - contacts[-1]),
        }
        for label, t, a in zip(labels, ticks, axes, strict=True):
            span = 270 * (F(str(t[j])) - F(str(t[i])))
            independent[label + "_cm"] = span / (F(str(t[-1])) - F(str(t[0])))
            independent[label + "_bar_cm"] = span / (F(str(a[-1])) - F(str(a[0])))
        for name, direct in independent.items():
            expected = sum(F.from_float(r[name]) for r in layers[i:j])
            assert row[name] == round(float(expected), 2)
            # The direct span bypasses all intermediate unit and group rounding.
            assert abs(F(str(row[name])) - direct) <= F(j-i, 2000) + F(1, 200)
            count += 1
    assert count == 60


def test_midono_coarse_basal_layer_is_unsplit():
    units = rows("individual")
    assert [r["group"] for r in units] == ["Ho-I"]+["Ho-II"]*4+["Ho-III"]*9+["Ho-IV"]*3
    groups = rows("groups")
    assert all(not r["measured_cm"] for r in groups[:-1])
    assert groups[-1]["measured_cm"] == "270"
    assert float(groups[-1]["Fig2_bar_cm"]) == 265.56
    first = groups[0]
    assert float(first["Fig2_bar_cm"]) == 13.65
    assert [float(first[f"Fig7{s}_cm"]) for s in "abc"] == [12.82, 11.8, 12.14]
    assert all(abs(sum(float(row[key]) for row in groups[:-1])-270) < .03
               for key in ("Fig2_overall_cm", "Fig7a_cm", "Fig7b_cm", "Fig7c_cm", "Fig8a_cm", "Fig8b_cm"))
    chart_readings = [float(v) for k, v in first.items() if k.startswith("Fig")]
    assert (min(chart_readings), max(chart_readings)) == (11.71, 13.88)


def test_midono_density_disagreement_and_chemical_normalization():
    physical = rows("physical")
    assert len(physical) == 17
    grain = physical[0]
    assert (grain["true_table"], grain["apparent_table"]) == ("2.57", "0.67")
    assert (grain["true_plot"], grain["apparent_plot"]) == ("2.502", "0.512")
    assert abs(float(grain["porosity_plotted"])-float(grain["porosity_from_table"])) > 6
    assert max(abs(float(r["apparent_plot_minus_table"])) for r in physical[1:]) < .04
    data = rows("chemistry")
    assert len(data) == 18 and [r["unit"] for r in data[:3]] == ["1+", "1", "2"]
    assert all(not data[0][k] for k in section.TRACE) and data[1]["Li"] == "14.5"
    assert [float(r["silica_100_FeO"]) for r in data[:2]] == [67.34, 63.596]
    assert 0.899 < section.FE_TO_FEO < .901
    for r in data:
        assert float(r["silica_100_Fe2O3"]) == pytest.approx(
            100*float(r["silica_as_printed"])/float(r["sum"]), abs=.00051
        )
        assert float(r["silica_100_FeO"]) > float(r["silica_100_Fe2O3"])


def test_midono_topography_and_height_counterexample():
    source = json.loads(georef.TERRAIN.read_bytes())
    assert source["peak_xy"] == [209, 459] and len(source["tiles"]) == 35
    control = georef.landmarks(georef.sources()["fig1"], source)
    assert set(source["cells_m"]) == {f"{r},{c}" for r, c in georef.neighbours(control)}
    for pos in control.values():
        assert np.allclose(georef.grid(*georef.lonlat(pos)), pos, rtol=0, atol=1.e-8)
    fits = {r["mode"]: r for r in rows("registration")}
    assert set(fits) == set(georef.MODES)
    choice = fits["similarity"]
    assert (choice["longitude"], choice["latitude"]) == ("138.8979893", "35.3434238")
    assert 13.5 < float(choice["opening_km"]) < 13.6
    assert float(choice["median_cells"]) < 2
    assert float(fits["east_edge_only"]["to_selected_m"]) > 400
    assert max(float(fits[k]["to_selected_m"]) for k in ("west", "east", "north", "south", "affine")) < 45
    tests = rows("height-checks")
    assert len([r for r in tests if r["kind"] == "label"]) == 9
    assert all(90 < float(r["offset_m"]) < 130 for r in tests)
    assert all(float(r["scale_only_minus_label_m"]) > 100 for r in tests if r["kind"] == "label")
    for suffix in ("", "_refined"):
        literal, raised = (fits[k+suffix] for k in ("printed", "offset"))
        assert 4300 < float(literal["bar_4000m"]) and float(literal["median_cells"]) > 5
        assert 4000 < float(raised["bar_4000m"]) < 4100 and float(raised["median_cells"]) < 3.4


def test_midono_locality_and_names_do_not_coincide():
    evidence = {r["key"]: r for r in rows("identity")}
    assert evidence["NK86-fit"]["district"] == "上小林" and evidence["NK86-only"]["district"] == "水土野"
    assert 400 < float(evidence["Pond"]["to_selected_m"]) < 550
    assert float(evidence["MDN01"]["to_selected_m"]) > 1200
    assert {evidence[k]["district"] for k in ("MDN01", "A033", "B054")} == {"柴怒田"}
