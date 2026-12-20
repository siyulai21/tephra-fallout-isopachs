"""Keep the published downloads and map tied to the exact accepted editions."""
import csv
from io import StringIO
import json
from urllib.parse import unquote

import numpy as np
import pytest
from shapely.geometry import Polygon

from empirical_isopach.core.catalog import data_directory, datasets
from empirical_isopach.core.projection import make_laea_transform
from empirical_isopach.visualization.deposit_field import read_grid
from empirical_isopach.visualization.deposit_maps import UNDER, colours
from scripts import build_catalogue as export


def test_registered_package_data():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    config = tomllib.loads((export.ROOT / "pyproject.toml").read_text())
    packages = config["tool"]["setuptools"]
    assert packages["package-dir"][""] == "src"
    data = data_directory()
    patterns = packages["package-data"]["empirical_isopach._data"]
    bundled = {p.relative_to(data).as_posix() for glob in patterns for p in data.glob(glob)}
    assert {"datasets.json", "all-observations.csv"} <= bundled
    for record in datasets():
        for row in [record, *record.get("previous_inputs", [])]:
            for key in ("file", "audit", "reported_file", "archive_evidence"):
                if row.get(key):
                    assert row[key] in bundled
            assert set(row.get("published_paths", {}).values()) <= bundled


def test_observation_sources():
    overrides = json.loads((export.DATA / "observation-dois.json").read_bytes())
    for rules in overrides.values():
        for doi, evidence, ids in rules:
            assert ids and len(ids) == len(set(ids))
            assert doi.lower() in unquote((export.ROOT / evidence).read_text(encoding="utf-8")).lower()
    with export.MASTER.open(encoding="utf-8", newline="") as stream:
        rows = {(row["eruption_slug"], row["site_id"]): row for row in csv.DictReader(stream)}
    assert rows["laacher-see", "LST-007"]["source_doi"] == "10.5281/zenodo.13732535"
    assert rows["mazama", "B2020-042"]["source_doi"] == "10.3389/feart.2024.1391441"
    assert rows["mazama", "L2024-JEN13-2E"]["source_doi"] == "10.1016/j.quascirev.2016.02.024"
    assert not rows["shikotsu-1", "ODP1150A"]["source_doi"]
    assert not rows["shikotsu-1", "CHI-SY"]["source_doi"]
    assert export.source_doi({"Reference": "DOI: 10.1130/2018.2536(03)."}, {}) == "10.1130/2018.2536(03)"


def test_downloads_and_every_published_level():
    table, geo = export.compile_catalogue()
    assert table == export.MASTER.read_bytes() and len(table) < 2_000_000
    summary = export.SUMMARY.read_bytes()
    assert len(summary) < 1_000_000
    # Inverse projection may differ in the final decimal across PROJ builds.
    atlas = json.loads(summary)
    current = json.loads(geo)
    assert atlas.keys() == current.keys()
    for key in atlas.keys() - {"features"}:
        assert atlas[key] == current[key]
    for actual, expected in zip(atlas["features"], current["features"], strict=True):
        assert actual["properties"] == expected["properties"]
        assert actual["geometry"]["type"] == expected["geometry"]["type"]
        for path, other in zip(actual["geometry"]["coordinates"],
                               expected["geometry"]["coordinates"], strict=True):
            np.testing.assert_allclose(path, other, atol=1.1e-5, rtol=0)

    records = {r["slug"]: r for r in datasets()}
    rows = list(csv.DictReader(StringIO(table.decode())))
    assert set(r["eruption_slug"] for r in rows) == records.keys()
    for slug, record in records.items():
        with (export.DATA / (record.get("reported_file") or record["file"])).open(
                encoding="utf-8-sig", newline="") as stream:
            source = {n: r for n, r in enumerate(csv.DictReader(stream), 2)
                      if r.get("Pseudo", "").lower() not in ("1", "true", "yes")}
        accepted = [r for r in rows if r["eruption_slug"] == slug]
        assert [int(r["source_row"]) for r in accepted] == list(source)
        for row, original in zip(accepted, source.values(), strict=True):
            assert row["qualifier"] == (original.get("Kind") or "measurement")
            assert row["thickness_cm"] == (original["Thickness"] or original.get("Limit_cm", ""))
            assert row["lower_cm"] == original.get("Lower_cm", "")
            assert row["upper_cm"] == original.get("Upper_cm", "")
            assert row["lat"] == original["Lat"] and row["lon"] == original["Lon"]
        vent, stations, *lines = [f for f in atlas["features"] if f["properties"]["slug"] == slug]
        case_notes = (export.ROOT / "eruptions" / slug / "README.md").read_text(encoding="utf-8")
        if "The map fails geological review." in case_notes:
            assert "fails geological review" in vent["properties"]["assessment"]
        assert len(stations["geometry"]["coordinates"]) == len(accepted) == vent["properties"]["sites"]
        base = export.ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"
        receipt = json.loads((base / "deposit.json").read_bytes())
        properties = vent["properties"]
        assert properties["median_map_km3"] == receipt["median_map_volume_km3"]
        with (base / "volume-methods/volume-methods.csv").open(encoding="utf-8", newline="") as stream:
            exponential = next(row for row in csv.DictReader(stream)
                               if row["principal"] == "True" and row["method"] == "multi-segment exponential")
        assert properties["contour_screen"] == exponential["screen"]
        estimate = properties["multi_segment_exponential_km3"]
        if exponential["volume_km3"]:
            assert estimate == pytest.approx(float(exponential["volume_km3"]), rel=1e-12)
        else:
            assert estimate is None
        levels = receipt["map_views"]["full"]["visible_levels_cm"]
        assert [line["properties"]["cm"] for line in lines] == levels
        bands = properties["observation_bands"]
        assert [band["lower_cm"] for band in bands] == [None, *levels]
        assert [band["upper_cm"] for band in bands] == [*levels, None]
        all_levels = receipt["levels_cm"]
        palette = dict(zip(all_levels, colours(len(all_levels)), strict=True))
        assert [band["color"] for band in bands] == [UNDER, *(palette[level] for level in levels)]
        assert set(vent["properties"]["views"]) == set(receipt["map_views"])
        field = read_grid(base / "median-grid.npz")
        forward = make_laea_transform(*vent["geometry"]["coordinates"])[0]
        for line in lines:
            for path in line["geometry"]["coordinates"]:
                lon, lat = np.asarray(path).T
                assert max(abs(lon)) <= 180 and max(abs(lat)) <= 90
                assert np.max(abs(np.diff(lon))) < 180
                points = np.column_stack(forward.transform(lon, lat))
                mid = (points[:-1] + points[1:]) / 2
                cm = line["properties"]["cm"]
                np.testing.assert_allclose(10 ** field.at_xy(*mid.T), cm, rtol=.05)
                if len(line["geometry"]["coordinates"]) == 1:
                    assert path[0] == path[-1]
                    polygon = Polygon(points)
                    assert polygon.is_valid
                    assert polygon.area == pytest.approx(field.area(cm), rel=.01)


def test_dateline_crossing_has_no_world_spanning_chord():
    assert export.split_date_line([[179, 1], [-179, 3]]) == [
        [[179, 1], [180, 2]], [[-180, 2], [-179, 3]]]
