"""Regress contact direction, calibration integration and signed alternatives."""
from math import erf, exp, sqrt

import numpy as np
import pytest

from benchmarks import andes_reclus_ages as ages


def test_year_grid_matches_known_gaussian_and_sign():
    # A synthetic 1:1 radiocarbon curve with independent uncertainties 30 and 40.
    c = ages.Curve(np.array([0., ages.LIMIT]), np.array([0., ages.LIMIT]), np.array([30., 30.]))
    sample = ages.Sample("known", 14500, 40, "younger", "test")
    p = ages.grid(c, 1.0)(sample)
    assert p.quantiles() == pytest.approx([14402.002, 14500, 14597.998], abs=.025)
    assert p.normalizer == pytest.approx(1., abs=1.e-12)
    higher = .5*(1+erf(1/sqrt(2)))
    assert p.allowed("younger", [14450])[0] == pytest.approx(higher, abs=1.e-5)
    assert p.allowed("older", [14450])[0] == pytest.approx(1-higher, abs=1.e-5)
    assert p.allowed("younger")+p.allowed("older") == pytest.approx(np.ones(len(ages.EVENTS)))
    with pytest.raises(ValueError):
        p.allowed("")
    with pytest.raises(ValueError):
        c.interpolate([-1])
    with pytest.raises(ValueError):
        ages.Sample("bad", 11010, 0, "younger", "test")


def test_posterior_edges_and_multimodal_hpd():
    t = np.arange(11)
    p = ages.profile(t, np.array([.5, .3, 0, 0, 0, 0, 0, 0, 0, .3, .5]))
    spans, mass = p.hpd(.4)
    # Boundary grid nodes have half weight. Include both tied peaks.
    assert spans == [(0, 0), (10, 10)]
    assert mass == pytest.approx(.5/1.1)
    assert p.cdf[[0, -1]] == pytest.approx([0, 1])
    assert p.survival[[0, -1]] == pytest.approx([1, 0])
    assert p.hpd()[0] == [(0, 1), (9, 10)]
    with pytest.raises(ValueError):
        ages.profile(t, np.zeros(len(t)))


def test_independent_piecewise_integration():
    # Two calendar years map to the same age. Preserve both peaks.
    t = np.arange(0., ages.LIMIT+5, 5)
    c = ages.Curve(t, np.abs(t-14603.), np.full_like(t, 12.))
    s = ages.Sample("synthetic", 260, 16, "younger", "test")
    p = ages.grid(c, .25)(s)
    z, direction = ages.quadrature(c, s, 12)
    assert z == pytest.approx(2., abs=1.e-10)
    assert p.allowed("younger") == pytest.approx(direction, abs=2.e-5)
    assert len(p.hpd()[0]) == 2


def test_mixture_direction_and_recovery():
    base = np.array([11800., 12100., 12600.])
    f = ages.blend(12100, base)
    assert f[0] < 0 and f[1] == pytest.approx(0.) and 0 < f[2] < 1
    assert (1-f)*np.exp(-base/8033.)+f == pytest.approx([exp(-12100/8033.)]*3)


def test_distinct_origins_and_roles():
    samples, _, _ = ages.load()
    s = {r.key: r for r in samples}
    assert {name for name, row in s.items() if row.role == "table"} == {
        "JA-60", "PD-above", "PD-below", "VB-25", "LA-below"}
    assert s["JA-100"].age == s["JA-60"].age
    assert s["VB-35"].sd == 35 and s["VB-25"].sd == 25
    assert s["RTB-2A"].direction == "younger"
    assert s["EO-2C"].direction == s["PD-above"].direction == "older"
    assert s["DH-within"].direction == ""
    assert s["QL-4294"].age == 12060 and s["QL-4294-alt"].age == 12600
    assert all(s[n].role == "extension" for n in ("90-1", "90-02-lower", "90-02-upper"))
    assert ages.arithmetic(samples)["new_arithmetic"] == pytest.approx((18*12685 + 63155)/23, abs=.001)


def test_complete_public_ledger_and_independent_checks():
    meta = ages.verify()
    assert meta["samples"] == 30
    assert meta["independent"]["max_annual_order_error"] < 6.e-6
    assert meta["checks"]["max_quantile_yr"][0] < .2
    assert meta["checks"]["max_ordering"][0] < 1.3e-5
    rows = ages.read_csv(ages.OUT/"directions.csv")
    assert all(r["key"] != "DH-within" for r in rows)
    for r in rows:
        values = np.array([float(r[f"at_{e}"]) for e in ages.EVENTS])
        assert min(values) >= 0 and max(values) <= 1
        assert np.all(np.diff(values) * (1 if r["event"] == "older" else -1) >= 0)
    main = {r["key"]: r for r in rows if r["curve"] == "SHCal20"}
    assert float(main["RTB-2A"]["at_14760"]) < .025 < float(main["RTB-2A"]["at_14580"])
    assert float(main["QL-4294"]["at_14100"]) < .025 < float(main["QL-4294-alt"]["at_14900"])
    assert float(main["VB-above"]["at_14300"]) < .025 < float(main["VB-above"]["at_14500"])
    assert "14739-14771" in next(r for r in ages.read_csv(ages.OUT/"ages.csv")
                                 if r["key"] == "RTB-2A" and r["curve"] == "SHCal20")["hpd954"]


def test_printed_range_discrepancy_and_control_plot():
    from benchmarks import andes_reclus_orders as graphic

    reported = ages.read_csv(ages.OUT/"reported.csv")
    assert [r["lab"] for r in reported if r["printed_median"] == "Modern"] == ["RC481"]
    assert [r["lab"] for r in reported if r["delta_hpd_first"] and
            abs(float(r["delta_hpd_first"])) > 1] == ["RC479"]
    assert {r["key"] for r in reported if r["delta_median"] and float(r["delta_median"]) > 0} == set()
    graphic.run()


def test_source_assay_checks():
    from benchmarks import andes_reclus_contacts as compare

    doc = compare.run()
    assert doc["Chorrillo_Rosario"]["contact_conflicts"] == ["QL-4294"]
    assert doc["Chorrillo_Rosario"]["code_and_age_matches"] == 2
    assert doc["S11_table2"]["trace_matches"] == 90
    assert doc["S11_table2"]["thickness_conflicts"] == ["PS0302AT9 907-912 cm"]
    assert doc["S11_table2"]["position_flags"] == ["AV", "Pumice sample R6"]
    plates, dates = compare.context()
    assert plates["PS0302AT9 907-912 cm"]["thickness_cm"] == ">40"
    assert plates["PS0302AT7 691-710 cm"]["thickness_cm"] == "24"
    # A matching numerical age need not carry the correct stratigraphic sign.
    ql = [dict(TypeOfRegister="Organic matter", RadiocarbonAge=str(dates[k].age),
               RadiocarbonAgeError=str(dates[k].sd), RadiocarbonLabCode=k,
               StratigraphicPosition="Above R1.") for k in compare.CODES]
    assert compare.bracketing(ql, dates)["contact_conflicts"] == ["QL-4294"]
    ql[1]["StratigraphicPosition"] = "Below R1."
    assert compare.bracketing(ql, dates)["contact_conflicts"] == []
    ql[1]["RadiocarbonAge"] = "12600"
    with pytest.raises(ValueError, match="lab identity"):
        compare.bracketing(ql, dates)
