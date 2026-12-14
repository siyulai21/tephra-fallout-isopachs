"""Check the 1931 field packet and prespecified diagnostics without fitting any bed."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from math import exp, pi
from statistics import median
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks import aniakchak_1931 as field
from benchmarks import aniakchak_1931_area as area
from benchmarks import aniakchak_1931_figure as fig
from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks import aniakchak_1931_lithics as lith
from benchmarks import aniakchak_1931_replay as portable
from benchmarks import aniakchak_1931_study as study
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import read_observations


def keyed(items, field_name):
    rows = {r[field_name]: r for r in items}
    assert len(rows) == len(items)
    return rows


def audit(key):
    return read_csv(field.AUDIT/(key+".csv"))


def records(key):
    return json.loads((field.AUDIT/(key+".json")).read_bytes())


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("variants")
    generated = field.build(scratch)
    assert len(generated) == 27
    portable.compare(generated)
    return scratch


def test_portable_compare_preserves_signed_bytes_and_checks_exact_least_squares():
    signed = {path: path.read_bytes() for path in field.build()}
    registration = field.AUDIT / "registration.csv"
    raw = signed[registration]
    changed = dict(signed)
    base = b"57.77928740907927"
    changed[registration] = raw.replace(base, b"57.77928740907926")
    variations, error = portable.compare(changed)
    assert variations == [("A1", 6, "57.77928740907927", "57.77928740907926")]
    assert 2.64e-14 < error < 2.65e-14
    for before, after in ((base, b"57.77928740907931"), (b"34.891", b"34.890"),
                          (b"0.00057537657673", b"0.00057537657674")):
        assert raw.count(before) == 1
        changed[registration] = raw.replace(before, after)
        with pytest.raises(ValueError):
            portable.compare(changed)
    changed = {**signed, field.FITTING: signed[field.FITTING]+b" "}
    with pytest.raises(ValueError, match="changed bytes"):
        portable.compare(changed)


def test_source_identity_and_station_census(replay):
    assert study.verify_prefit() == "f64b180d5b3497cf43a125ca6a4f218b6e1fb31db1b6cb538d3c266927fb3aca"
    sources = keyed(read_csv(field.SOURCE/"sources.csv"), "source")
    assert len(sources) == 34 and sources["N03"]["sha256"] == (
        "d7b342fed396afb1ee4e23be383267090fb4075f9161b887fd01e0da5b6f0474")
    receipt = records("provenance")
    assert receipt["source_sha256"] == field.source_hashes()
    assert receipt["cases"]["principal"]["sha256"] == sha256(field.REPORTED.read_bytes()).hexdigest()
    assert receipt["fitting_sha256"] == sha256(field.FITTING.read_bytes()).hexdigest()
    assert fitting_bytes(field.REPORTED) == field.FITTING.read_bytes()
    assert (replay/"principal-fitting.csv").read_bytes() == field.FITTING.read_bytes()
    assert (replay/"principal-reported.csv").read_bytes() == field.REPORTED.read_bytes()
    records_by_id = keyed(audit("localities"), "id")
    assert len(records_by_id) == 104 and len(geo.sections()) == 95
    fitted = keyed(read_csv(field.REPORTED), "EvidenceID")
    archive, _ = load_inventory(field.FITTING, supplied=field.AUDIT/"archive-sites.json")
    held = keyed(archive["sites"], "id")
    assert not archive["scenarios"]
    assert len(fitted) == 37 and len(held) == 65 and not set(fitted) & set(held)
    assert set(records_by_id) - set(fitted) - set(held) == {"N03-54", "N03-55"}
    assert held["N03-38"]["reading"] == held["N03-50"]["reading"] == "inspected_no_bed"
    assert held["N03-15"]["reading"] == held["N03-79"]["reading"] == "attribution_uncertain"
    assert all(held[f"N03-{k}"]["reading"] == "unresolved_horizon" for k in (23, 24, 25, 27))
    assert len({(r["Lon"], r["Lat"]) for r in fitted.values()}) == len(fitted)


def test_mapped_symbols_and_thickness_policy():
    marks = geo.marks()
    assert {k: len(rows) for k, rows in marks.items()} == geo.NMARKS
    assert Counter(m["symbol"] for m in marks["10"].values()) == dict(complete=31, minimum=6, nonfind=12)
    rows = keyed(audit("T1"), "site")
    accepted = {k for k in rows if rows[k]["fitted_kind"]}
    assert accepted == {k for k, v in marks["10"].items() if v["label"]}
    picks = read_csv(field.SOURCE/"first-passes.csv")
    for reader in ("first", "independent"):
        values = keyed([r for r in picks if r["reader"] == reader and r["cm"]], "resolved_site")
        assert set(values) == accepted
        assert {k for k, p in values.items() if p["status"] == "minimum"} == {"46","47","52","53","62","66"}
        assert all(values[k]["cm"] == rows[k]["map_statistic_cm"] for k in values)
    assert rows["62"]["components"] == "A=0-2"
    assert [rows["62"][k] for k in ("lower_cm", "upper_cm", "fitted_value_cm")] == ["0", "2", "1"]
    assert rows["8"]["qualifier"] == "approximate"
    fits = {r["EvidenceID"][4:]: r for r in read_csv(field.FITTING)}
    assert {k for k, r in fits.items() if r["Reported_lower_limit_cm"]} == field.MINIMA
    assert all(fits[k]["Reported_lower_limit_cm"] == fits[k]["Thickness"] for k in field.MINIMA)
    assert fits["AC-03"]["Thickness"] == "0.3"
    assert fits["45"]["Thickness"] == "164"
    assert {k: (r["Lower_cm"], r["Upper_cm"]) for k, r in fits.items() if r["Kind"] == "interval"} == {
        "10": ("8", "10"), "16": ("19", "23"), "30": ("3.5", "4"), "31": ("14.5", "15.5"),
        "39": ("2.7", "3.2"), "61": ("1.5", "1.7"), "AC-05": ("0.1", "0.2")}
    data, _ = read_observations(field.FITTING)
    assert (len(data.xy), sum(data.interval), sum(data.reported_minimum)) == (37, 7, 6)
    assert not np.any(data.reported_minimum & data.censored)


def test_replotted_station_ids_and_reading_windows():
    sizes = {"10": 49, "11": 44, "12": 6, "A1": 19, "A2": 43, "A2a": 19, "A2b": 11}
    marks = geo.marks()
    generated = dict(fig.build())
    assert len(generated) == len(sizes)
    for panel, n in sizes.items():
        path = fig.FIGURES/f"figure-{panel}.svg"
        assert generated[path] == path.read_bytes()
        root = ElementTree.fromstring(generated[path])
        assert root.find(".//{*}image") is None
        ids = [node.get("data-site") for node in root.iter() if "data-site" in node.attrib]
        assert len(ids) == len(set(ids)) == n
        assert set(ids) == {k for k, _, _ in fig.group_marks(marks[panel])}
    windows = read_csv(fig.FIGURES/"underline-check.csv")
    assert len(windows) == 36
    assert Counter(r["max_gray"] for r in windows) == {"95": 12, "127": 12, "159": 12}
    for row in windows:
        assert row["decision"] == marks["10"][row["site"]]["symbol"]
        height = float(row["median_crossing_height_25px"])
        if row["decision"] == "minimum":
            assert 2.5 <= height <= 6.
        elif row["site"] in {"41", "42", "43"}:
            assert 9. <= height <= 10.


def test_lithic_means_and_phase_disagreement():
    for name, content in lith.crosswalk().items():
        assert (fig.FIGURES/name).read_bytes() == content
    lengths = keyed(read_csv(fig.FIGURES/"lithics.csv"), "table2_row")
    assert len(lengths) == 38 and sum(bool(row["issue"]) for row in lengths.values()) == 2
    assert [lengths["8"][k] for k in ("site", "all_five_mean_mm", "unshaded_mean_mm",
                                       "printed_mm")] == ["15", "74.0", "64.25", "64.3"]
    picked = read_csv(fig.FIGURES/"lithic-map.csv")
    assert len(picked) == 32 and all(m["nearest_register"] == m["site"] for m in picked)
    assert Counter(m["figure"] for m in picked if m["label_mm"]) == {"16": 13, "17": 10}
    assert {m["site"] for m in picked if not m["fig10_cm"]} == {"15"}
    assert [(m["figure"], m["offset_m"], m["label_mm"]) for m in picked if m["site"] == "15"] == [
        ("16", "14.6", "64.3"), ("17", "14.2", "")]


def test_unresolved_t2_uses_exact_endpoints():
    assert field.summed("B=5 A=<1mm") == (Decimal(5), Decimal("5.1"), "open upper")
    for token in ("A=2 A=1", "A=2-1", "A=3 B=?", "A=0", "B=1in"):
        with pytest.raises(ValueError):
            field.summed(token)
    rows = keyed(audit("T2"), "site")
    assert len(rows) == 51
    assert {k for k, r in rows.items() if r["arithmetic"] == "open endpoint"} == {"1", "2"}
    assert {k for k, r in rows.items() if r["arithmetic"] == "outside printed endpoints"} == {
        "38", "59", "66", "AC-01"}
    assert [rows["38"][k] for k in ("lower_cm", "upper_cm", "label_cm")] == ["4122", "4124", "4000"]
    assert rows["53"]["label_cm"] == "6.8" and rows["53"]["nearest_to_marker"] == "52"
    assert all(r["issue"] for r in rows.values() if r["arithmetic"] != "within printed endpoints")
    assert not geo.marks()["12"]["unresolved"]["label"]


def test_positions_and_external_checks():
    surveyed = keyed(audit("positions"), "site")
    assert len(surveyed) == 93
    assert [float(surveyed[k]["adopted_lat"])-float(surveyed[k]["raw_lat"])
            for k in ("47", "48", "49")] == pytest.approx([1., 1., 1.])
    assert float(surveyed["50"]["adopted_lon"])-float(surveyed["50"]["raw_lon"]) == pytest.approx(1.)
    assert surveyed["52"]["raw_lon"] == surveyed["51"]["raw_lon"]
    assert surveyed["66"]["raw_lon"] == surveyed["63"]["raw_lon"]
    assert float(surveyed["52"]["adopted_lat"]) == float(surveyed["52"]["raw_lat"])
    dates = keyed([r for r in audit("pr126-positions") if r["appendix"] == "B"], "stationid")
    control = dates["02ANBLB028"]
    assert control["site"] == "52" and control["date"] == "2002-07-13"
    assert float(control["adopted_distance_m"]) < 41 < 3600 < float(control["raw_distance_m"])
    assert len(audit("pp1810-positions")) == 56 and len(audit("mp164-positions")) == 82
    assert float(keyed(audit("elevation-differences"), "site")["64"]["direct_minus_field_m"]) > 300.
    assert records("field-registration")["outside_hull"] == dict.fromkeys(["47", "52", "66"], True)
    splits = [r for r in audit("registration-tests") if r["anchors"] == "reconciled-40"
              and r["check"].startswith("geographic")]
    assert len(splits) == len({r["site"] for r in splits}) == 40
    assert all(r["trained"] == "30" for r in splits)
    assert median(float(r["robust_error_m"]) for r in splits) == pytest.approx(25.86)
    assert median(float(r["tick_error_m"]) for r in splits) == pytest.approx(46.15)
    vent = records("vent")
    assert vent["accepted_lonlat"] == [-158.21179797, 56.90548045]
    assert {r["site"] for r in vent["rays"] if r["center_difference_m"] > 100} == {"16"}
    assert 3800 < vent["gvp_offset_m"] < 3830 and 170 < vent["avo_offset_m"] < 180


def test_graphical_bulk_calculation_against_quadrature():
    results = {(r["unit"], r["method"]): r for r in audit("published-volume")}
    assert len(results) == 14
    for unit in ("T1", "T2"):
        row = results[unit, "published-stroke-center"]
        v = float(row["total_bulk_km3"])
        assert float(results[unit, "published-stroke-lower"]["total_bulk_km3"]) < v
        assert v < float(results[unit, "published-stroke-upper"]["total_bulk_km3"])
        cut = float(row["sqrt_area_break_km"])

        def integrand(x):
            regime = "near" if x <= cut else "far"
            t0, k = (float(row[regime+suffix]) for suffix in ("_T0_cm", "_k_per_km"))
            return 2.e-5 * x * t0 * exp(-k*x)

        expected = quad(integrand, 0, cut)[0] + quad(integrand, cut, np.inf)[0]
        assert expected == pytest.approx(v, rel=1.e-5)
    assert float(results["T1", "published-stroke-center"]["total_bulk_km3"]) == pytest.approx(.06354, abs=1.e-5)


def test_supplementary_map_and_graph_areas():
    summaries = read_csv(fig.FIGURES/"contour-areas.csv")
    assert len(summaries) == 12
    rows = {(r["figure"], r["cm"]): r for r in summaries if r["points"] == "full"}
    assert {k: int(r["n"]) for k, r in rows.items()} == {
        ("10", "10"): 59, ("11", "10"): 63, ("12", "1"): 52, ("12", "10"): 14}
    assert 116. < float(rows["10", "10"]["graticule_km2"]) < 121.
    assert 3400. < float(rows["12", "1"]["graticule_km2"]) < 3450.
    checks = list(area.graph_checks(summaries))
    assert len(checks) == 21 and geo.table(checks) == (fig.FIGURES/"graph-check.csv").read_bytes()
    for r in checks:
        target = float(r["target_cm"])
        required = target*(float(r["area_km2"])-float(r["last_graph_area_km2"]))*1.e-5
        assert float(r["minimum_tail_if_monotone_km3"]) == pytest.approx(required, abs=1.e-7)
        if r["unit"] == "T2":
            assert required > float(r["graph_tail_km3"])
            assert float(r["extrapolated_area_km2"]) < 780. < 2800. < float(r["area_km2"])
        else:
            assert float(r["extrapolated_cm_at_area"]) > 4. > target


def test_registered_choices_and_separation(replay):
    variants = keyed(audit("sensitivity"), "scenario")
    assert len(variants) == 17
    for name, s in variants.items():
        source, fit = [replay/f"{name}-{kind}.csv" for kind in ("reported", "fitting")]
        assert fitting_bytes(source) == fit.read_bytes()
        assert sha256(fit.read_bytes()).hexdigest() == s["fitting_sha256"]
        assert sha256(source.read_bytes()).hexdigest() == s["reported_sha256"]
    assert variants["complete"]["n"] == "31" and variants["omit-62"]["n"] == "36"
    assert variants["admit-15"]["intervals"] == "8" and variants["map-labels"]["intervals"] == "0"
    plan = keyed(audit("plan"), "run")
    assert len(plan) == 18 and sum(r["priority"] != "second" for r in plan.values()) == 10
    assert plan["principal"]["fitting_sha256"] == plan["principal-polar"]["fitting_sha256"]
    assert {k for k, v in plan.items() if v["mode"] == "crosswind-polar"} == {"principal-polar", "gvp"}
    assert {k for k, v in plan.items() if float(v["available_support"]) == 0.} == {"gvp"}
    masks = audit("validation-masks")
    assert Counter(m["design"] for m in masks) == dict(geographic=4, quadrants=4, distal=1)
    ids = {r["EvidenceID"] for r in read_csv(field.FITTING)}
    for m in masks:
        membership = Counter((m["train"]+" "+m["test"]+" "+m["excluded"]).split())
        assert membership == Counter(ids)
    assert next(m["test_measured"] for m in masks if m["design"] == "distal") == "4"


class Synthetic:
    """Median map = 5 × (1 + 0.75 sin θ). Angles are clockwise from north."""
    def __init__(self, latitude):
        self.scale = EarthDomain.wgs84(latitude).axis_scale

    def quantiles(self, xy, probabilities, **kwargs):
        theta = np.arctan2(xy[:, 0]/self.scale, xy[:, 1]*self.scale)
        return np.log(5*(1+.75*np.sin(theta))[None, :]) + np.array([-.5, 0., .5])[:, None]


def test_annular_mass_moments_and_angular_wrap():
    lonlat = tuple(records("vent")["accepted_lonlat"])
    diag = study.assess(Synthetic(lonlat[1]), lonlat, lonlat)
    assert diag["passed"]
    assert diag["outer_first"] == pytest.approx(.375)
    assert diag["outer_second"] == pytest.approx(0., abs=1.e-10)
    assert diag["middle_mean_deg"] == pytest.approx(90.)
    for key, area in (("inner", 1.), ("middle", 100-2.25), ("outer", 100-9.)):
        assert diag[key+"_km3"] == pytest.approx(5.e-5*pi*area)
    assert study.axis_contrast([1., .5, 0., 0., .75])["mean_deg"] is None
    assert study.axis_contrast([1., .08, .08, 0., 0.])["mean_deg"] is None
    assert study.signed_angle(359, 1) == -2 and study.signed_angle(1, 359) == 2


def test_signed_control_and_checkpoint_identity(replay, tmp_path, monkeypatch):
    """Use analytic fields instead of invoking the fit or the global integrator."""
    def synthetic_fit(data, latitude, continuation):
        deposit = Synthetic(latitude)
        deposit.regional = SimpleNamespace(continuation=SimpleNamespace(mode=continuation))
        diagnostics = dict(training_rows=data.row_ids.tolist(), screen_mass_retained=1., max_ep_residual=0.,
                           corrections=[dict(relative_ess=1., log_evidence_correction=0.)])
        return deposit, None, None, diagnostics

    def synthetic_volume(deposit, xy, latitude):
        return dict(volumes_km3=[.8, 1., 1.2], passed=True, relative_refinement=[.001, .002, .003])

    monkeypatch.setattr(study, "fit", synthetic_fit)
    monkeypatch.setattr(study, "integrate", synthetic_volume)
    selection = ["principal", "principal-polar", "gvp"]
    stats, probes = study.study(replay, tmp_path, selection)
    assert len(probes) == 3*102 and set(stats) == set(selection)
    contrasts = list(study.contrast(stats))
    assert [(r["run"], r["reference"]) for r in contrasts] == [
        ("principal-polar", "principal"), ("gvp", "principal"), ("gvp", "principal-polar")]
    assert all(r["ratio"] == 1. for r in contrasts)
    monkeypatch.setattr(study, "fit", None)
    assert study.study(replay, tmp_path, selection, verify=True) == (stats, probes)
    checkpoint, = (tmp_path/"checkpoints").glob("gvp-*.json")
    tampered = json.loads(checkpoint.read_bytes())
    tampered["payload"]["summary"]["median_map_km3"] += .0001
    checkpoint.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        study.study(replay, tmp_path, ["gvp"], verify=True)
