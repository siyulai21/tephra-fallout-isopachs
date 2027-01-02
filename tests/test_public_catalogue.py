"""Keep the published downloads and map tied to the exact accepted editions."""
from base64 import b64encode
import csv
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
import zlib
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from shapely.geometry import Polygon

from empirical_isopach.core.catalog import data_directory, datasets
from empirical_isopach.core.projection import make_laea_transform
from empirical_isopach.publication.segmented import SegmentedMap, target_root
from empirical_isopach.visualization.deposit_field import PolarField
from empirical_isopach.visualization.deposit_maps import UNDER
from scripts import build_catalogue as export


def test_publication_dates_require_committed_full_history(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(export, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="full Git history"):
        export.check_publication_dates()
    # An archive can still verify the existing snapshot.
    added, edited = export.catalogue_dates()
    assert added.keys() == edited.keys() and added

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    table = tmp_path / "data/inputs/example-phases.csv"
    table.parent.mkdir(parents=True)
    table.write_text("first")
    git("add", "data")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "input")
    export.check_publication_dates()
    shallow = tmp_path / "shallow"
    git("clone", "-q", "--depth=1", tmp_path.as_uri(), str(shallow))
    with monkeypatch.context() as patch:
        patch.setattr(export, "ROOT", shallow)
        with pytest.raises(SystemExit, match="full Git history"):
            export.check_publication_dates()
    table.write_text("second")
    with pytest.raises(SystemExit, match="Commit registry"):
        export.check_publication_dates()
    git("add", "data")
    with pytest.raises(SystemExit, match="Commit registry"):
        export.check_publication_dates()


def test_atlas_bootstrap_uses_local_assets():
    """The catalogue and map can start even when a third-party CDN is blocked."""
    docs = export.ROOT / "docs"
    scripts, stylesheets = [], []

    class AtlasAssets(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "script" and "src" in attrs:
                assert "defer" in attrs
                source, assets = attrs["src"], scripts
            elif tag == "link" and attrs.get("rel") == "stylesheet":
                source, assets = attrs["href"], stylesheets
            else:
                return
            url = urlsplit(source)
            assert not url.scheme and not url.netloc and not url.path.startswith("/")
            asset = (docs / url.path).resolve()
            assert asset.is_relative_to(docs) and asset.is_file()
            if "integrity" in attrs:
                digest = b64encode(sha256(asset.read_bytes()).digest()).decode()
                assert attrs["integrity"] == f"sha256-{digest}"
            assets.append(asset.name)

    AtlasAssets().feed((docs / "index.html").read_text(encoding="utf-8"))
    assert scripts.index("maplibre-gl.js") < scripts.index("atlas.js")
    assert "maplibre-gl.css" in stylesheets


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
    assert not any(name.startswith(("replay/", "eruptions/")) for name in bundled)
    for row in datasets():
        assert row["file"] and row["reported_file"] and row["file"] != row["reported_file"]
        for key in ("file", "audit", "reported_file", "archive_evidence", "phases_file"):
            if row.get(key):
                assert row[key] in bundled
        assert set(row.get("published_paths", {}).values()) <= bundled


def test_only_registered_current_csv_files_in_inputs():
    root = data_directory()
    active = {
        row[key] for row in datasets()
        for key in ("file", "reported_file", "phases_file") if row.get(key)
    }
    assert {f"inputs/{p.name}" for p in (root / "inputs").glob("*.csv")} == active
    for row in datasets():
        for prior in row.get("previous_inputs", []):
            for key in ("file", "reported_file"):
                if key in prior:
                    assert not prior[key].startswith("inputs/")
                    assert (root / prior[key]).is_file()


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
    for station in ("T001", "T040"):
        assert rows["toya", station]["source_doi"] == "10.4116/jaqua.26.2_129"
    assert not rows["shikotsu-1", "ODP1150A"]["source_doi"]
    assert not rows["shikotsu-1", "CHI-SY"]["source_doi"]
    assert export.source_doi({"Reference": "DOI: 10.1130/2018.2536(03)."}, {}) == "10.1130/2018.2536(03)"


def test_only_inverse_projected_positions_allow_a_rounding_unit():
    def build(*, corner=1., tip=2., station=3., volume=4.):
        features = [
            export.feature("case", "Point", [0., 0.], views={"full": [[corner, 0.]]}, median_map_km3=volume),
            export.feature("case", "MultiPoint", [[station, 0.]]),
            export.feature("case", "MultiLineString", [[[tip, 0.], [0., 1.]]]),
        ]
        return json.dumps({"features": features})

    expected = build()
    assert export.same_atlas(build(corner=1.00001, tip=1.99999), expected)
    for change in (dict(corner=1.00002), dict(tip=2.00002), dict(station=3.00001), dict(volume=4.00001)):
        assert not export.same_atlas(build(**change), expected)


@pytest.fixture(scope="module")
def catalogue():
    return export.compile_catalogue(include_contours=True)


@pytest.mark.parametrize("cm, expected, inside", [
    ([.25, 1] + [2] * 18, 1, 19),  # 2 cm covers only 90%
    ([.25] + [4] * 19, 4, 19),     # exactly 95%, including ties
    ([1] + [4] * 18, 1, 19),       # fewer than 20 sites requires all
    ([.1, .2] + [8] * 18, .5, 18),  # minimum display level
])
def test_atlas_outer_contour(cm, expected, inside):
    from types import SimpleNamespace
    from scripts.publish_phases import atlas_outer_contour

    grid = SimpleNamespace(central=lambda xy: np.log10(cm))
    result = atlas_outer_contour(grid, SimpleNamespace(xy=None))
    assert result["level_cm"] == expected
    assert result["inside"] == inside


def test_published_section_limits_use_the_thickest_eligible_contour():
    for record in datasets():
        path = export.DOCS / "sections" / (record["slug"] + ".json")
        field = json.loads(path.read_bytes())
        cm = np.array([row["fitted_cm"] for row in field["rows"]])
        level = field["lines"][0]["cm"]
        assert level >= .5
        assert field["enclosed"] == np.count_nonzero(cm >= level - 1e-12), path
        assert level == .5 or field["enclosed"] >= .95 * len(cm), path
        assert np.count_nonzero(cm >= 2 * level - 1e-12) < .95 * len(cm), path


def test_downloads_and_every_published_level(catalogue):
    table, sites, lines, sources, unlayered = catalogue
    assert table == export.MASTER.read_bytes() and len(table) < 2_000_000
    assert all(f["geometry"]["type"] in ("Point", "MultiPoint") for f in sites)
    assert all(f["geometry"]["type"] == "MultiLineString" for f in lines)
    grids = {e["slug"]: e["grid"] for e in json.loads((export.DOCS / "atlas-index.json").read_bytes())["events"]}
    atlas = dict(features=sites + lines, qualifiers=export.KINDS)
    records = {r["slug"]: r for r in datasets()}
    assert sources.keys() == records.keys()
    assert unlayered.keys() == {f["properties"]["slug"] for f in atlas["features"]
                                if "phases_file" in f["properties"] and "joint" not in f["properties"]}
    assert grids.keys() == {f["properties"]["slug"] for f in atlas["features"]} == records.keys()
    rows = list(csv.DictReader(StringIO(table.decode())))
    assert set(r["eruption_slug"] for r in rows) == records.keys()
    for slug, record in records.items():
        with (export.DATA / (record.get("reported_file") or record["file"])).open(
                encoding="utf-8-sig", newline="") as stream:
            source = {n: r for n, r in enumerate(csv.DictReader(stream), 2)
                      if r.get("Pseudo", "").lower() not in ("1", "true", "yes")}
        accepted = [r for r in rows if r["eruption_slug"] == slug]
        assert [int(r["source_row"]) for r in accepted] == list(source)
        if slug in unlayered:
            assert unlayered[slug] == (export.DATA / record["phases_file"]).read_text(encoding="utf-8-sig")
        with (export.DATA / record["file"]).open(encoding="utf-8-sig", newline="") as stream:
            fitted = dict(enumerate(csv.DictReader(stream), 2))
        for row, (key, lat, lon, event, citation) in zip(accepted, sources[slug], strict=True):
            assert (key, lat, lon) == (row["site_id"], row["lat"], row["lon"])
            assert citation.strip()
            kind = fitted[int(row["source_row"])].get("Kind") or "measurement"
            assert event == {"measurement": "Point", "interval": "Range",
                             "lower_limit": "Lower limit", "upper_limit": "Upper limit"}[kind]
        link = f"https://siyulai21.github.io/tephra-fallout-isopachs/#{slug}"
        assert f"({link})" in (export.ROOT / "eruptions" / slug / "README.md").read_text()
        for row, original in zip(accepted, source.values(), strict=True):
            assert row["qualifier"] == (original.get("Kind") or "measurement")
            assert row["thickness_cm"] == (original["Thickness"] or original.get("Limit_cm", ""))
            assert row["lower_cm"] == original.get("Lower_cm", "")
            assert row["upper_cm"] == original.get("Upper_cm", "")
            assert row["lat"] == original["Lat"] and row["lon"] == original["Lon"]
        vent, stations, *lines = [f for f in atlas["features"] if f["properties"]["slug"] == slug]
        assert len(stations["geometry"]["coordinates"]) == len(accepted) == vent["properties"]["sites"]
        props = stations["properties"]
        for i, (station, row) in enumerate(zip(props["sites"], accepted, strict=True), 2):
            suffix, *fields = station
            site = props.get("id_prefix", "") + suffix
            name = fields.pop(0) if isinstance(fields[0], str) else None
            kind, value, *source = fields
            doi, *explicit = source or [0]
            assert source != [0]
            assert explicit == ([] if int(row["source_row"]) == i else [int(row["source_row"])])
            assert props["dois"][doi] == row["source_doi"]
            assert atlas["qualifiers"][kind] == row["qualifier"]
            assert value == (row["thickness_cm"] or [row["lower_cm"], row["upper_cm"]])
            if name is None:
                name = props["name_prefix"] + site
            assert (site, name) == (row["site_id"], row["site_name"])
        properties = vent["properties"]
        raw = (export.DOCS / "sections" / f"{slug}.json").read_bytes()
        section = json.loads(raw)
        assert properties["model"] == export.MODEL
        assert properties["section_digest"] == sha256(raw).hexdigest()
        assert properties["input_sha256"] == sha256((export.DATA / record["file"]).read_bytes()).hexdigest()
        assert properties["section_sha256"] == sha256((export.DATA / record["phases_file"]).read_bytes()).hexdigest()
        assert properties["phases_file"] == record["phases_file"]
        levels = [line["cm"] for line in section["lines"]]
        assert [line["properties"]["cm"] for line in lines] == levels
        bands = section["observation_bands"]
        assert [band["lower_cm"] for band in bands] == [None, *levels]
        assert [band["upper_cm"] for band in bands] == [*levels, None]
        assert bands[0]["color"] == UNDER
        assert all(b["color"] for b in bands)
        assert section["bends"]["geometry"]["levels"] == len(levels)
        assert section["bends"]["thin_geometry"]["levels"] == 3
        assert section["quadrature_km3"] == pytest.approx(section["km3"], rel=1.e-4)
        # Reconstruct the actual signed web field and check the published lines
        # against its native polar nodes and segmented area transformation.
        binary = (export.DOCS / "fits" / f"{slug}.bin").read_bytes()
        assert sha256(binary).hexdigest() == grids[slug]
        grid = json.loads(zlib.decompress(binary))
        assert grid["vent"] == pytest.approx(vent["geometry"]["coordinates"])
        packed = grid["fields"]["Single"]
        radii = np.asarray(grid["radii"])
        # Integrate the segmented tail directly, through the last partial
        # interval at the Earth boundary, for every published whole deposit.
        from scipy.integrate import quad
        edge, height, rate = section["outer_sqrt_area_km"], section["anchor_cm"], section["rate"]
        limit = np.sqrt(np.pi) * radii[-1]
        tail = 0.
        while edge < limit:
            end = min(limit, edge + np.log(4) / rate)
            tail += quad(lambda r: 2*r*height*np.exp(-rate*(r-edge)), edge, end)[0] * 1e-5
            edge, height, rate = end, height / 4, rate / np.sqrt(2)
        assert tail == pytest.approx(section["tail_km3"], rel=1e-8)
        z = np.asarray(packed["delta"]).reshape(len(radii), -1).cumsum(0).cumsum(1)
        roots = np.cumsum(packed["ranks"]) / 10000.
        roots[-1] = section["outer_sqrt_area_km"]
        logs = np.log(section["anchor_cm"]) - np.expm1(np.linspace(packed["extent"], 0, len(roots)))
        t = dict(method=section["method"], outer_cm=section["anchor_cm"],
                 outer_sqrt_area_km=roots[-1], rate_per_km=section["rate"])
        field = SegmentedMap(PolarField(radii, z / (2000 * np.log(10)), 1.), t, ranks=(logs, roots))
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
                    if cm < t["outer_cm"]:
                        assert polygon.area == pytest.approx(target_root(cm, t)**2, rel=.01)


def test_atlas_scores_are_measured_beds_from_the_same_model_and_input(catalogue):
    with (export.ROOT / "comparisons/principal-volumes.csv").open() as stream:
        rows = {r["eruption"]: r for r in csv.DictReader(stream)}
    for feature in catalogue[1]:
        if feature["geometry"]["type"] != "Point":
            continue
        p = feature["properties"]
        row = rows[p["slug"]]
        section = json.loads((export.DOCS / "sections" / (p["slug"] + ".json")).read_bytes())
        assert row["section_digest"] == p["section_digest"]
        assert row["input_sha256"] == p["input_sha256"]
        assert float(row["principal_volume_km3"]) == section["km3"]
        assert section["scores"]
        for score in section["scores"]:
            prefix = score["design"] + "_" + score["kind"]
            assert 0 <= score["available"] <= score["eligible"]
            for k in ("eligible", "available", "single"):
                cell = row[prefix + "_" + k]
                if score[k] is None:
                    assert not cell
                else:
                    assert float(cell) == pytest.approx(score[k])


def test_web_atlas_rejects_an_archived_model_even_with_current_inputs():
    record = datasets()[0]
    _, meta = export.audited_data(record["path"])
    with (export.ROOT / "comparisons/principal-volumes.csv").open(encoding="utf-8") as stream:
        row = next(r for r in csv.DictReader(stream) if r["eruption"] == record["slug"])
    row["model"] = "wrapped-angular-covariance"
    with pytest.raises(ValueError, match="Stale catalogue"):
        list(export.map_features(record, meta, [None] * int(row["observations"]), row))


def test_dateline_crossing_has_no_world_spanning_chord():
    assert export.split_date_line([[179, 1], [-179, 3]]) == [
        [[179, 1], [180, 2]], [[-180, 2], [-179, 3]]]


def test_published_joint_maps_keep_their_input_rows_and_sum_disjoint_components_once():
    from scripts import phase_catalogue
    from empirical_isopach.thickness_area.terminal import SEGMENTED

    notes = json.loads(phase_catalogue.NOTES.read_bytes())
    assert set(notes) == {p.stem for p in phase_catalogue.FILES.glob("*.json")}
    layer_rows = []
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        p = phase_catalogue.load(record)
        if not p:
            continue
        assert p["method"] == SEGMENTED and p["note"].strip()
        reference = phase_catalogue.publication_reference(record)
        if reference is None:
            assert p["reference_source"] == "sections"
            reference = p["section_reference_km3"]
        else:
            assert p["reference_source"] == "catalogue"
        assert p["reference_km3"] == reference
        assert p["prior_factor"] == (2. if reference is not None else None)
        path = data_directory() / record["phases_file"]
        with path.open(encoding="utf-8-sig", newline="") as f:
            header, *rows = csv.reader(f)
        assert p["columns"][:-4] == header
        assert [r[:-4] for r in p["readings"]] == rows
        assert [r[-4] for r in p["readings"]] == list(range(2, 2 + len(rows)))
        complete = {r[header.index("SectionID")].strip() for r in rows
                    if r[header.index("SectionCompleteness")] == "complete"}
        if "Unassigned" in p["components"]:
            assert set(p["section_fit"]) == complete
            assert p["reach"]["sections"] == len(complete)
            assert all(a >= 0 and b >= 0 and np.isfinite(a + b)
                       for a, b in p["section_fit"].values())
            assert (p["reach"]["status"] == "updated") == (p["reach"].get("gain", 0) > 0.)
        else:
            assert "reach" not in p and "section_fit" not in p
        assert set(p["residual"]) <= complete
        assert all(0 < lo <= hi for lo, hi in p["residual"].values())
        assert bool(p["residual"]) == ("Unassigned" in p["components"])
        for member in p["components"].values():
            assert 0 < member["tail_km3"] < member["km3"]
            assert member["quadrature_km3"] == pytest.approx(member["km3"], rel=1e-4, abs=0)
        for field in p["layers"].values():
            assert len(field["lines"]) + 1 == len(field["observation_bands"])
            assert len(set(field["members"])) == len(field["members"])
        layer_rows.extend(phase_catalogue.field_rows(p))
    assert set(notes) == {r["eruption"] for r in layer_rows}
    with (export.ROOT / "comparisons/joint-volumes.csv").open(newline="") as f:
        for row, public in zip(layer_rows, csv.DictReader(f), strict=True):
            for key in ("eruption", "layer", "estimator", "product_sha256", "phase_sha256",
                        "joint_scope", "layer_label", "sparse_beds", "unresolved_correlations"):
                assert row[key] == public[key]
            assert float(public["volume_km3"]) == pytest.approx(row["volume_km3"], rel=1e-12)
            assert public["prior_source"] == row["prior_source"]
            for key in ("prior_factor", "prior_km3", "training_reference_km3"):
                if row[key] is None:
                    assert not public[key]
                else:
                    assert float(public[key]) == pytest.approx(row[key], rel=1e-12)


def test_rebuilding_shared_relief_keeps_other_vents_intact(tmp_path, monkeypatch):
    from scripts import build_relief as relief

    monkeypatch.setattr(relief, "DEST", tmp_path)
    shared = tmp_path / "a-76.webp"
    shared.write_bytes(b"old")
    old, new = (sha256(data).hexdigest() for data in (b"old", b"new"))
    layers = {"a": [dict(name="a-76", sha256=new)], "b": [dict(name="a-76", sha256=old)]}
    relief.publish_tiles(layers, {new: b"new"}, {"a-76"})
    assert shared.read_bytes() == b"new"
    assert layers["b"][0]["name"] == "b-76"
    assert (tmp_path / "b-76.webp").read_bytes() == b"old"


def test_atlas_relief_files_and_mercator_registration():
    from PIL import Image

    root = export.ROOT / "docs/terrain"
    index = json.loads((root / "index.json").read_bytes())
    catalogue = json.loads((export.DOCS / "atlas-index.json").read_bytes())
    vents = {e["slug"]: e["vent"] for e in catalogue["events"]}
    assert set(index) == set(vents) | {"world"}
    tiles = {t["name"]: t["sha256"] for layers in index.values() for t in layers}
    assert len(tiles) == len(set(tiles.values()))
    assert set(tiles) == {p.stem for p in root.glob("*.webp")}
    for slug, layers in index.items():
        assert len(layers) == (1 if slug == "world" else 3)
        lon, lat = vents.get(slug, (0, 0))
        spans = []
        for layer in layers:
            path = root / (layer["name"] + ".webp")
            assert layer["source"] and layer["arcseconds"] > 0
            assert sha256(path.read_bytes()).hexdigest() == layer["sha256"]
            with Image.open(path) as image:
                assert image.format == "WEBP" and image.width == image.height
            (south, west), (north, east) = layer["bounds"]
            assert (east + west) * .5 == pytest.approx(lon, abs=1e-6)
            y = np.arcsinh(np.tan(np.radians([south, north, lat])))
            assert (y[0] + y[1]) * .5 == pytest.approx(y[2], abs=1e-6)
            assert np.radians(east-west) == pytest.approx(y[1]-y[0], abs=1e-6)
            spans.append(east-west)
        assert spans == sorted(spans, reverse=True)


def test_atlas_rejects_unassigned_or_overlapping_volcanoes(monkeypatch):
    from scripts import atlas_volcanoes as registry

    positions = {"a": [12, 34], "b": [12, 34]}
    monkeypatch.setattr(registry, "SERIES", {})
    monkeypatch.setattr(registry, "SINGLETONS", ("a",))
    with pytest.raises(ValueError, match="Update scripts/atlas_volcanoes"):
        registry.volcano_assignments(positions)
    monkeypatch.setattr(registry, "SINGLETONS", ("a", "b"))
    with pytest.raises(ValueError, match="Overlapping"):
        registry.volcano_assignments(positions)
    monkeypatch.setattr(registry, "SERIES", {"Caldera": ("a", "b")})
    with pytest.raises(ValueError, match="Duplicate"):
        registry.volcano_assignments(positions)
    monkeypatch.setattr(registry, "SINGLETONS", ())
    assert registry.volcano_assignments(positions) == {"a": "Caldera", "b": "Caldera"}


def test_lazy_atlas_matches_verified_exports(catalogue):
    docs = export.DOCS
    _, sites, _, sources, tables = catalogue
    assets = dict(export.web_assets(sites, sources, tables))
    raw = assets.pop(docs / "atlas-index.json")
    assert raw == (docs / "atlas-index.json").read_bytes()
    index = json.loads(raw)
    assert len(raw) < 100_000
    assert "features" not in index
    assert index["qualifiers"] == list(export.KINDS)
    assert index["columns"] == list(export.COLUMNS)
    assert index["contour_policy"] == "segmented-sps-v1"
    assert index["methods"] == dict(single=export.joint.POLICY, joint=export.joint.JOINT_POLICY,
                                    thinning=export.joint.SEGMENTED)
    assert set(assets) == set((docs / "events").glob("*.json"))
    assert len(index["events"]) == len(assets)
    for event in index["events"]:
        slug = event["slug"]
        path = docs / "events" / f"{slug}.json"
        data = assets.pop(path)
        assert path.read_bytes() == data
        assert sha256(data).hexdigest() == event["digest"]
        detail = json.loads(data)
        vent, sites, *lines = detail["features"]
        props = vent["properties"]
        assert not lines and "unit" not in event
        assert not {"review", "unit", "principal_volume_km3", "tail_km3"} & props.keys()
        assert props["section_digest"] == sha256((docs / "sections" / f"{slug}.json").read_bytes()).hexdigest()
        assert sha256((docs / "fits" / f"{slug}.bin").read_bytes()).hexdigest() == event["grid"]
        assert all(f["properties"]["slug"] == slug for f in detail["features"])
        assert len(detail["sources"]) == len(sites["properties"]["sites"]) == event["sites"]
        single = json.loads((docs / "sections" / f"{slug}.json").read_bytes())
        partial = detail.get("bed_only", [])
        assert sorted(r["site_id"] for r in partial) == sorted(single["unbounded"])
        with (export.DATA / props["phases_file"]).open(encoding="utf-8-sig") as stream:
            readings = list(csv.DictReader(stream))
        assert {r["SectionID"].strip() for r in readings} == {
            r["site_id"] for r in single["rows"] + partial}
        for site in partial:
            assert site["qualifier"] == "bed_only" and "thickness_cm" not in site
            assert site["limits"] == [[i, r["EvidenceID"], r["Limit_cm"]]
                                      for i, r in enumerate(readings, 2)
                                      if r["SectionID"].strip() == site["site_id"]]
        assert event["km3"] == pytest.approx(single["km3"])
        assert (event["joint_km3"] is not None) == ("joint" in props)
        assert event["opening"] in {"Joint", "Single"}
        if event["opening"] == "Single":
            assert event["opening_km3"] == pytest.approx(single["km3"])
        assert event["year"] is not None
        for row in single["rows"]:
            for number in row["source_rows"].split(" | "):
                phase, citation = detail["beds"][int(number) - 2]
                assert phase and citation
        if "joint" in props:
            packet = json.loads((docs / "phases" / f"{slug}.json").read_bytes())
            assert event["joint_kind"] == packet["update"]["sparse"]["kind"]
            assert event["joint_km3"] == packet["layers"]["Joint"]["km3"]
            incomplete = event["joint_kind"] == "local_only"
            expected = "Single" if incomplete and single["km3"] > event["joint_km3"] else "Joint"
            assert event["opening"] == expected
            if event["opening"] == "Joint":
                assert event["opening_km3"] == pytest.approx(packet["layers"]["Joint"]["km3"])
            assert detail["menu"].keys() == packet["layers"].keys()
            keys = list(detail["menu"])
            totals = [k for k in ("Subtotal", "Unassigned", "Joint") if k in keys]
            assert keys[-len(totals):] == totals
            assert not detail["table"]
        else:
            assert event["opening"] == "Single"
            assert detail["table"]


def test_phase_menu_keeps_audited_order_and_pooled_roles():
    payload = {"components": {k: {"owner": k[0]} for k in ("Z1", "Z2", "A")},
               "layers": {k: {"members": [k]} for k in ("Joint", "Z1", "Z2", "A", "Z")}}
    payload["layers"]["Z"]["members"] = ["Z1", "Z2"]
    menu = export.phase_menu(payload, "From bottom to top the units are `Z A`.")
    assert list(menu) == ["Z", "Z1", "Z2", "A", "Joint"]
    assert menu["Z"].startswith("1.") and "combined" in menu["Z"]
    assert "inferred from Z" in menu["Z1"]
    assert menu["A"].startswith("2.")
    assert export.approximate_year("18 May 1980") == 1980
    assert export.approximate_year("7.3 ka") < export.approximate_year("43 BCE") < 0


def test_atlas_volume_fits_match_published_rates_and_tail_breaks():
    docs = export.ROOT / "docs"
    events = json.loads((docs / "atlas-index.json").read_bytes())["events"]
    assert {e["slug"] for e in events} == {p.stem for p in (docs / "fits").glob("*.json")}
    for event in events:
        assert event["added"] > 0 and event["edited"] > 0
        name = event["slug"] + ".json"
        packet = (docs / "fits" / name).read_bytes()
        assert len(packet) < 2_000_000
        assert sha256(packet).hexdigest() == event["fit_digest"]
        fits = json.loads(packet)
        meta = {"Single": json.loads((docs / "sections" / name).read_bytes())}
        if event["packages"]:
            phase = json.loads((docs / "phases" / name).read_bytes())
            meta.update(phase["components"])
            assert all(set(layer["members"]) <= fits.keys() for layer in phase["layers"].values())
        for key, model in meta.items():
            n, lines = fits[key]["count"], fits[key]["lines"]
            assert 2 <= n <= 9 and len(lines) > n
            assert all(paths for _, _, paths in lines)
            x, t, _ = lines[0]
            assert x == pytest.approx(model["outer_sqrt_area_km"])
            assert t == pytest.approx(model["anchor_cm"])
            dx = np.array([x - r for r, _, _ in lines[:n]])
            dy = np.log([cm / t for _, cm, _ in lines[:n]])
            assert dx @ dy / (dx @ dx) == pytest.approx(model["rate"], rel=1e-6)
            estimate = dict(outer_cm=t, outer_sqrt_area_km=x, rate_per_km=model["rate"])
            for i, (r, cm, _) in enumerate(lines[n:], 1):
                assert cm == pytest.approx(t / 4**i)
                assert r == pytest.approx(target_root(cm, estimate))


def test_atlas_layer_evidence_and_thickness_display():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node needed to exercise the frontend")
    program = """
const assert = require("node:assert/strict");
const fs = require("fs");
assert.equal(dataLabel("CIA", "mazama"), "Co-ignimbrite ash (CIA)");
assert.equal(dataLabel("CIA|A", "minoan"), "Co-ignimbrite ash (CIA) or A");
assert.match(mapSummary("Single"), /single tephra thickness field.*without distinguishing eruption phases/);
assert.equal(cleanCm(1.99999999), 2);
assert.equal(cleanCm(2.000000001), 2);
assert.equal(cleanCm(0.00001234567), 0.00001234567);
for (const file of fs.readdirSync("phases").filter(f => f.endsWith(".json"))) {
  const packet = JSON.parse(fs.readFileSync("phases/" + file));
  const event = JSON.parse(fs.readFileSync("events/" + file));
  const data = preparePhases(packet, {...event.features[0].properties, menu: event.menu});
  for (const key of data.keys) {
    const included = includedLayers(data, key);
    assert.deepEqual(new Set(included), new Set(data.layers[key].members.filter(k => k !== key)));
    if (file === "mazama.json" && key === "Joint")
      assert(!included.includes("LPU") && included.includes("ELPU") && included.includes("NLPU"));
    const label = phaseLabel(key, data);
    const summary = mapSummary(key, data);
    assert(label && summary);
    assert.doesNotMatch(label + " " + summary, /joint sum|conditional pool|sparse bed|single field|undefined/i);
    if (key === "CIA") assert(label.includes("Co-ignimbrite ash"));
    if (key === "Joint") assert.match(summary, /separate thickness field.*sums/);
    if (key === "Joint" && data.update.sparse.kind === "local_only")
      assert(label.includes("incomplete") && summary.includes("missing"));
    const markers = constraintRows(data, key);
    for (const row of markers) {
      const observed = observedReadings(row.log, data.slug);
      const constraint = constraintText(row, key, data.slug);
      assert.match(observed, / cm/);
      assert.doesNotMatch(observed + constraint, /NaN|undefined|Infinity/);
      if (file === "bishop-tuff.json" && row.site_id === "I36" && key === "Joint") {
        assert.match(observed, /10 cm/);
        assert.equal(row.log[0].section_use, "total measured");
        assert.equal(constraint, "Measurement · 10 cm");
      }
      if (file === "makushin-driftwood.json" && row.site_id === "D0349" && key === "Joint") {
        assert.match(observed, /10 cm/);
        assert.match(constraint, /Upper bound on the sum of mapped layers · ≤10 cm/);
        const single = JSON.parse(fs.readFileSync("sections/" + file));
        const site = single.rows.find(r => r.site_id === row.site_id);
        assert.match(constraintText(site, "Single", data.slug), /Measurement for the whole deposit · 10 cm/);
      }
    }
    const shown = new Map(markers.map(r => [r.site_id, r]));
    assert.equal(shown.size, markers.length);
    assert(markers.every(r => r.log.length && r.log.every(b => b.SectionID.trim() === r.site_id)));
    if (key === "Unassigned") {
      for (const id of Object.keys(data.section_fit)) assert(shown.has(id));
    }
    if (key === "Pooled known") {
      for (const id of data.budget.keys()) assert(shown.has(id));
    }
    if (file === "okmok-ii.json") {
      // The two sparse ceilings bound only A1+A2. With undivided distal
      // fallout present they cannot cap the whole unassigned component.
      assert.equal(data.update.sparse.kind, "shared_excess");
      assert(!shown.has("OK-A15"));
      if (key === "Unassigned") assert(shown.has("OK-A01"));
    }
    for (const [id, log] of data.logs) {
      const route = log[0].section_use;
      if (key !== "Pooled known" && (route.startsWith("total ") || route.includes("ceiling")))
        assert(shown.has(id), file + " " + key + " " + id);
      if (route === "covered by package" && key !== "Pooled known" &&
          !log.some(r => r.sparse_use) && !data.section_fit?.[id]) {
        const included = log.some(r => r.mapped.split("|").some(group =>
          data.layers[key].members.some(name => ("+" + group + "+").includes("+" + name + "+"))));
        assert.equal(shown.has(id), included);
      }
    }
    const rows = phaseRows(data, key, false);
    if (["Joint", "Subtotal"].includes(key)) {
      assert.deepEqual(rows.map(r => r.site_id).sort(), [...data.logs.keys()].sort());
      assert.deepEqual(rows.filter(r => r.qualifier === "bed_only").map(r => r.site_id).sort(),
        (event.bed_only || []).map(r => r.site_id).sort());
      if (file === "okmok-ii.json" && key === "Joint") {
        const site = rows.find(r => r.site_id === "OK-A15");
        assert.equal(site.qualifier, "bed_only");
        assert.equal(site.budget.carrier, "Unassigned");
        assert.equal(site.budget.lower_cm, 0);
        assert.equal(site.budget.upper_cm, 4);
        assert.equal(site.thickness_cm, undefined);
        assert.deepEqual(site.log.map(r => r.Limit_cm), ["2", "2"]);
      }
      continue;
    }
    assert.ok(rows.length);
    if (key === "Pooled known") {
      assert.equal(data.update.sparse.kind, "conditional_pool");
      assert(!data.components.Unassigned);
      assert.equal(rows.length, data.budget.size);
      assert(data.menu[key].includes("Conditional pool"));
      for (const row of rows) {
        assert(row.selected.length > 0);
        assert(row.selected.every(r => r.Phases.split("+").every(k => data.update.sparse.known.includes(k))));
        assert.equal(row.lower_cm, row.budget.lower_cm);
        assert.equal(row.upper_cm, row.budget.upper_cm ?? Infinity);
        assert.equal(row.budget.carrier, key);
      }
    } else if (key === "Unassigned") {
      assert(data.menu[key].includes(data.update.sparse.known.length ? "with sparse beds" : "excess only"));
      assert.deepEqual(rows.map(r => r.site_id).sort(), Object.keys(data.residual).sort());
      assert.equal(phaseRows(data, key, false, true).length, data.reach.sections);
      for (const row of rows) {
        assert.ok(row.inferred);
        assert.deepEqual([row.lower_cm, row.upper_cm], data.residual[row.site_id]);
      }
    } else {
      for (const row of rows) {
        assert.equal(row.selected.length, 1);
        assert.equal(row.selected[0].operator, "package");
        const owner = data.components[key]?.owner || key;
        assert.deepEqual(row.selected[0].Phases.split("+").sort(), owner.split("+").sort());
      }
    }
  }
}
"""
    docs = export.ROOT / "docs"
    functions = (docs / "atlas.js").read_text().split('loadLayer("atlas-index.json")')[0]
    subprocess.run(["node"], input=functions + (docs / "phase-maps.js").read_text() + program,
                   text=True, cwd=docs, check=True)


def test_atlas_click_predictions_reproduce_published_site_values():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node needed to exercise the frontend")
    docs = export.ROOT / "docs"
    check = """
const fs = require("fs"), zlib = require("zlib"), assert = require("node:assert/strict");
const read = path => JSON.parse(fs.readFileSync(path + ".json"));
for (const {slug, packages} of read("atlas-index").events) {
  const grid = JSON.parse(zlib.inflateSync(fs.readFileSync("fits/" + slug + ".bin")));
  const single = read("sections/" + slug);
  const phase = packages ? read("phases/" + slug) : null;
  if (slug === "aniakchak-1931-t1") {
    for (const [name, model] of Object.entries({Single: single, ...phase.components})) {
      const v = enclosedVolume(grid, [name], name === "Single" ? single : phase, model);
      const start = model.outer_sqrt_area_km;
      assert.equal(v(0), 0);
      assert.ok(Math.abs(v(start) - (model.km3-model.tail_km3)) < 1e-10);
      assert.ok(v(start/2) < v(start) && v(start) < v(start*2));
      assert.ok(Math.abs(v(Math.sqrt(Math.PI)*grid.radii.at(-1)) - model.km3) < 1e-6);
    }
    const sum = enclosedVolume(grid, phase.component_order, phase);
    assert.ok(sum(10) > 0 && sum(10) < sum(20));
  }
  for (const row of single.rows) {
    const location = polarLocation(grid.vent, row.lon, row.lat);
    function check(name, meta, expected) {
      const predicted = fieldThickness(grid, name, meta, ...location);
      assert.ok(Math.abs(predicted - expected) <= 0.001 * expected, slug + " " + name + " " + row.site_id);
    }
    check("Single", single, row.fitted_cm);
    if (phase) phase.component_order.forEach((name, i) =>
      check(name, phase.components[name], phase.fitted[row.site_id][i]));
  }
}
"""
    subprocess.run(["node"], cwd=docs, input=(docs / "prediction.js").read_text() + check,
                   text=True, check=True)


def test_atlas_opening_by_phase_coverage():
    assert export.atlas_opening(3, None, None) == ("Single", 3)
    assert export.atlas_opening(3, 2, "local_only") == ("Single", 3)
    assert export.atlas_opening(3, 4, "local_only") == ("Joint", 4)
    assert export.atlas_opening(3, 3, "local_only") == ("Joint", 3)
    for kind in ("mapped_only", "shared_excess", "unassigned_only", "conditional_pool"):
        assert export.atlas_opening(3, 2, kind) == ("Joint", 2)


def test_atlas_all_data_and_sum_areas():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node needed to exercise the frontend")
    docs = export.DOCS
    html = (docs / "index.html").read_text()
    assert html.index('id="joint"') < html.index('id="single"') < html.index('id="data"')
    program = """
const assert = require("node:assert/strict");
const fs = require("fs");
const read = name => JSON.parse(fs.readFileSync(name + ".json"));
const index = read("atlas-index");
for (const [kind, folder] of [["single", "sections"], ["joint", "phases"]]) {
  const model = read(folder + "/mazama");
  verifyModel(model, index.methods, kind);
  assert.throws(() => verifyModel({...model, observation_model: "old"}, index.methods, kind));
  assert.throws(() => verifyModel({...model, method: "old"}, index.methods, kind));
}
const volume = e => Math.max(e.km3, e.joint_km3 ?? -Infinity);
const original = JSON.stringify(index.events);
const groups = volcanoGroups(index.events);
assert.equal(JSON.stringify(index.events), original);
assert.deepEqual(groups.flatMap(g => g.events.map(e => e.slug)).sort(), index.events.map(e => e.slug).sort());
const groupFor = slug => groups.find(g => g.events.some(e => e.slug === slug));
assert.equal(groupFor("atitlan-w").name, "Atitlán caldera");
assert.equal(groupFor("atitlan-w"), groupFor("los-chocoyos"));
assert.deepEqual(groupFor("kusatsu-shirane-2018").events.map(e => e.slug), ["kusatsu-shirane-2018"]);
for (const [name, slugs] of [
  ["Taranaki Maunga", ["taranaki-paetahi-a", "taranaki-paetahi-c"]],
  ["Nisyros", ["nisyros-lower-pumice", "nisyros-upper-pumice"]],
  ["Deception Island", ["deception-island-1967", "deception-island-1969", "deception-island-1970"]],
  ["Montagne Pelée", ["pelee-p1", "pelee-p2", "pelee-p5"]]
]) {
  const group = groupFor(slugs[0]);
  assert.equal(group.name, name);
  for (const slug of slugs) assert.equal(groupFor(slug), group);
}
assert.equal(groupFor("glacier-peak-b").name, "Glacier Peak");
assert.equal(groupFor("glacier-peak-b"), groupFor("glacier-peak-g"));
for (const [a,b] of [["fuji-1707","fuji-omuro"], ["sakurajima-anei","sakurajima-p7"],
    ["minoan","cape-tripiti"], ["taupo-232","taupo-oruanui"], ["hudson-1991","hudson-ho"]])
  assert.equal(groupFor(a), groupFor(b));
for (const [a,b] of [["minoan","kolumbo-1650"], ["aira-osumi","sakurajima-p7"], ["mazama","ytt"]])
  assert.notEqual(groupFor(a), groupFor(b));
assert.notDeepEqual(groupFor("fuji-1707").center, index.events.find(e => e.slug === "fuji-1707").vent);
const ranked = sortedEruptions([...index.events], "volume", false);
assert(ranked.every((e, i) => !i || volume(ranked[i-1]) >= volume(e)));
for (const e of ranked)
  assert.equal(volumeView(e) === "Joint" ? e.joint_km3 : e.km3, volume(e));
for (const sort of ["title", "volume", "year", "added", "edited", "sites"]) {
  const forward = sortedEruptions([...index.events], sort, false);
  assert.deepEqual(sortedEruptions([...index.events], sort, true), forward.reverse());
}
// Exercise the actual link renderer for every newly published phase package.
const links = {replaceChildren() {this.items = []}, append(item) {this.items.push(item)}};
const summary = {textContent: "", replaceChildren(...items) {this.items = items}};
globalThis.document = {
  createElement: tag => ({tag}),
  getElementById: id => ({unit: summary, unmapped: links})[id]
};
for (const entry of index.events) {
  const {slug, vent} = entry;
  const event = read("events/" + slug);
  const decoded = decode({...index, features: event.features}, {[slug]: event.sources}).get(slug);
  decoded.bedOnly = event.bed_only || [];
  decoded.reports = event.reports;
  const phases = entry.packages ? read("phases/" + slug) : null;
  const prepared = phases ? preparePhases(phases, {...decoded, menu: event.menu}) : null;
  const records = prepared?.records || readBedTable(event.table);
  const rows = allObservations(decoded, records);
  const reports = rows.filter(r => r.qualifier === "report");
  assert.equal(reports.length, event.reports?.length || 0);
  assert(reports.every(r => !["inspected_no_bed", "unsurveyed"].includes(r.status) &&
    r.thickness_cm == null && !r.phase && r.source && reportLabel(r)));
  if (slug === "aso-4") {
    for (const core of ["34", "38"]) {
      const row = reports.find(r => r.site_id === "GH89-2-" + core);
      assert(row.site_name.startsWith("GH89-4-" + core));
      assert.equal(row.status, "occurrence_only");
      assert.equal(row.reported_fallout_limit_cm, null);
      assert(!filterReadings(rows, new Set(["undifferentiated"]), false).includes(row));
    }
  }
  if (slug === "shikotsu-1")
    assert.equal(dataLabel("Spfa1_package", slug), "Shikotsu 1 pumice fall (Spfa1)");
  assert.equal(records.length, event.beds.length);
  assert.equal(filterReadings(rows, new Set(), false), rows);
  const reported = new Set(records.flatMap(r => r.Phases.split("|")
    .flatMap(group => group.split("+").map(s => s.trim()))));
  assert.deepEqual(new Set(phaseNames(records)), reported, slug);
  for (const name of reported) {
    const filtered = filterReadings(rows, new Set([name]), false);
    const expected = records.filter(r => r.Phases.split("|").some(g =>
      g.split("+").map(s => s.trim()).includes(name)));
    assert.deepEqual(filtered.map(r => r.evidence), expected.map(r => r.EvidenceID));
    assert.equal(decodeURIComponent(dataHash(slug, new Set([name])).split("/")[2]), name);
  }
  if (slug === "aniakchak-1931-t1") {
    const selected = new Set(["T3"]);
    assert.equal(dataHash(slug, selected), "#aniakchak-1931-t1/Data/T3");
    assert.deepEqual(filterReadings(rows, selected, false).map(r => r.phase), ["T3", "T3", "T2|T3"]);
    assert.deepEqual(filterReadings(rows, selected, true).map(r => r.site_id), ["N03-35", "N03-37"]);
    selected.add("undifferentiated");
    const mixed = filterReadings(rows, selected, false).map(r => r.evidence);
    const undivided = records.filter(r => r.Phases === "undifferentiated").map(r => r.EvidenceID);
    assert(undivided.includes("PP1810B-18"));
    assert.deepEqual(mixed.sort(), ["N03-35-T3", "N03-37-T3", "N03-NA02-10C-fall", ...undivided].sort());
    assert(!mixed.includes("PP1810B-28"));  // An explicit total is not a T3 reading.
    selected.add("T2");
    assert.equal(filterReadings(rows, selected, false).filter(r => r.phase === "T2|T3").length, 1);
  }
  assert.equal(rows.filter(r => r.evidence).length, records.length);
  assert(rows.every(r => r.source && Number.isFinite(+r.lon) && Number.isFinite(+r.lat)));
  const sites = new Set(rows.map(r => r.site_id));
  const single = read("sections/" + slug);
  annotateUses(rows, single, prepared);
  const fitted = new Set(prepared ? constraintRows(prepared, "Joint").flatMap(s =>
    s.log.map(r => r.EvidenceID.trim())) : []);
  for (const r of rows) {
    assert(r.whole_deposit_use && r.by_phase_use && useShapes[r.use]);
    assert.equal(["both", "phase"].includes(r.use), fitted.has(r.evidence?.trim()));
    if (!r.evidence) assert.equal(r.use, r.qualifier === "report" ? "report" : "catalogue");
  }
  if (slug === "aira-osumi")
    assert.equal(rows.find(r => r.evidence === "K05-1011").use, "phase");
  if (slug === "ytt") {
    assert.equal(rows.filter(r => r.use === "neither").length, 19);
    const core = rows.find(r => r.evidence === "T052");
    assert.equal(core.use, "neither");
    assert.match(core.whole_deposit_use, /incomplete section/);
    assert.match(core.by_phase_use, /No by-phase model/);
  }
  if (slug === "bishop-tuff") {
    const friant = rows.find(r => r.evidence === "Friant-6A");
    assert.equal(friant.use, "both");
    assert.equal(siteUse(rows.filter(r => r.site_id === "Friant-6A")), "both");
    assert.equal(siteUse([friant, {evidence: "other", use: "phase"}]), "mixed");
    assert.match(friant.whole_deposit_use, /≥9 cm/);
  }
  assert(single.unbounded.every(id => sites.has(id)));
  if (slug === "okmok-ii") {
    assert(!single.rows.some(r => r.site_id === "OK-A15"));
    assert.deepEqual(rows.filter(r => r.site_id === "OK-A15").map(r => r.phase), ["A1", "A2"]);
  }
  if (!phases) continue;
  const missing = [...reported].filter(name => name !== "ALL" &&
    name !== "undifferentiated" && !(name in phases.layers));
  summary.textContent = missing.join(", ");
  showUnmapped(slug, {...phases, records});
  assert.equal(links.hidden, !missing.length, slug);
  assert.deepEqual(links.items.map(a => a.href).sort(),
    missing.map(name => "#" + slug + "/Data/" + encodeURIComponent(name)).sort(), slug);
  if (slug === "aniakchak-1931-t1")
    assert(summary.items.some(a => a.href === "#aniakchak-1931-t1/Data/T3"));
  for (const [key, layer] of Object.entries(phases.layers)) {
    if (phases.components[key]) continue;
    let previous = Infinity;
    for (const line of layer.lines) {
      const root = contourRoot(vent, line.paths);
      assert(root > 0 && root < previous, slug + " " + key);
      previous = root;
    }
  }
}
const ring = [[179, 1], [181, 1], [181, -1], [179, -1], [179, 1]];
const root = contourRoot([180, 0], [ring]);
assert(Math.abs(root - 221.9) < 0.1);
assert.equal(contourRoot([180, 0], [ring.slice(0, 3), ring.slice(2)]), root);
"""
    functions = (docs / "atlas.js").read_text().split('loadLayer("atlas-index.json")')[0]
    scripts = "".join((docs / name).read_text() for name in ["phase-maps.js", "prediction.js"])
    subprocess.run(["node"], input=functions + scripts + program, text=True, cwd=docs, check=True)


def test_refresh_only_new_or_changed_fields(tmp_path, monkeypatch):
    from scripts import build_atlas_fits

    monkeypatch.setattr(export, "DOCS", tmp_path)
    calls = []
    monkeypatch.setattr(build_atlas_fits, "build", lambda record: calls.append(record["slug"]))
    props = dict(slug="test", phases_file="test.csv", section_digest="first")
    points = [dict(geometry=dict(type="Point"), properties=props)]
    export.refresh_atlas_fits(points)
    assert calls == ["test"]
    grid = tmp_path / "fits/test.bin"
    grid.write_bytes(b"grid")
    packet = dict(sections="first", prediction_digest=sha256(grid.read_bytes()).hexdigest())
    (tmp_path / "fits/test.json").write_text(json.dumps(packet))
    export.refresh_atlas_fits(points)
    assert calls == ["test"]
    props["joint"] = {"digest": "joint"}
    export.refresh_atlas_fits(points)
    assert calls == ["test", "test"]
    props.pop("joint")
    props["section_digest"] = "second"
    export.refresh_atlas_fits(points)
    assert calls == ["test"] * 3
    grid.write_bytes(b"wrong grid")
    with pytest.raises(ValueError, match="Stale prediction grid"):
        export.refresh_atlas_fits(points)
