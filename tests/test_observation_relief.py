"""Check that terrain sampling and water masking match the cartography."""
import json

import numpy as np
from matplotlib import pyplot as plt

from src.Laea import make_laea_transform
from src.empirical_isopach.visualization.relief import elevation, grid, inventory, sample, terrain_rgb
from src.empirical_isopach.core.audit import audited_data
from benchmarks.principal_input_geography import base, shoreline_tier
from benchmarks.wrapped_angular.catalogue import result_home
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.visualization.deposit_maps import regular_axes
from src.empirical_isopach.visualization.shorelines import local_mask


def test_relief_chooses_the_resolution_for_the_frame_span():
    available = inventory()["tiles"]
    for arcseconds, span in ((3, 20), (15, 90), (60, 500)):
        tile = next(tile for tile in available if tile["arcseconds"] == arcseconds
                    and any(p.startswith("pinatubo") for p in tile.get("plates", [])))
        west, south, east, north = tile["bounds"]
        margin = arcseconds / 3600
        lon = np.linspace(west + margin, east - margin, 4)
        lat = np.linspace(south + margin, north - margin, 4)
        valid = np.ones(4, dtype=bool)
        np.testing.assert_allclose(elevation(lon, lat, valid, span), sample(tile, lon, lat), atol=.01)


def test_st_vincent_native_heights_and_isopach_scales():
    from src.empirical_isopach.visualization import relief

    # Coincident posts from both native N13 W062 GeoTIFFs, including the north rim.
    lon = -62 + np.array([984, 986, 984, 981, 864, 1092]) / 1200
    lat = 14 - np.array([780, 782, 802, 880, 864, 864]) / 1200
    valid = np.ones(len(lon), dtype=bool)
    with relief.atlas_terrain("soufriere-st-vincent-2021"):
        np.testing.assert_allclose(elevation(lon, lat, valid, 25), [1098, 1210, 726, 600, 0, 0], atol=.01)
        np.testing.assert_allclose(elevation(lon, lat, valid, 90), [1096, 1205, 729, 601, 0, 0], atol=.01)

    _, inverse, _ = make_laea_transform(-61.182506515, 13.33187371)
    for span, spacing in [(25, 1), (90, 3), (300, 15)]:
        axis = np.linspace(-span / 2, span / 2, 61)
        lon, lat = inverse.transform(*np.meshgrid(axis, axis))
        _, dem = relief.isopach_terrain(lon, lat, np.ones_like(lon), axis, axis)
        assert dem["arcseconds"] == spacing and dem["file"].startswith("st-vincent-")


def test_published_minoan_proximal_map_includes_the_caldera_rim():
    record = next(item for item in datasets() if item["slug"] == "minoan")
    receipt = json.loads((result_home(record) / "deposit.json").read_text())
    vent = audited_data(record["path"])[1]["vent_lonlat"]
    forward, _, _ = make_laea_transform(*vent)
    x, y = forward.transform([25.32, 25.32, 25.50, 25.50], [36.32, 36.51, 36.32, 36.51])
    left, bottom, right, top = receipt["map_views"]["proximal"]["bounds_km"]
    assert left < min(x) - 2 and right > max(x) + 2
    assert bottom < min(y) - 2 and top > max(y) + 2


def test_etopo_crops_capture_land_in_the_source_tiles():
    for plate, minimum_peak in (("b-tm:near-vent.png", 2000), ("minoan:detail-04.png", 100)):
        tile = next(item for item in inventory()["tiles"] if plate in item.get("plates", []))
        assert tile["arcseconds"] == 15
        assert grid(tile["file"], tile["key"]).max() > minimum_peak


def test_global_grid_wraps_and_rendered_water_stays_blue():
    lon = np.array([-180., 180.])
    lat = np.array([65., 65.])
    z = elevation(lon, lat, np.ones(2, dtype=bool), 3000)
    assert z[0] == z[1]

    grid_lon = np.tile(np.linspace(-122.16, -122.06, 6), (7, 1))
    grid_lat = np.tile(np.linspace(42.90, 43.00, 7)[:, None], (1, 6))
    mask = np.ones_like(grid_lon, dtype=np.int8)
    mask[0] = 0
    mask[-1] = -1
    rgb = terrain_rgb(grid_lon, grid_lat, mask, np.arange(6), np.arange(7))
    np.testing.assert_allclose(rgb[0], np.tile([.898, .937, .953], (6, 1)))
    assert np.all(rgb[-1] == 1)
    assert np.ptp(rgb[1:-1, :, 0]) > .025


def test_atlas_land_relief_and_shoreline_share_the_full_lake_mask():
    bounds = np.array([-8., -8., 8., 8.])
    vent = (-122.102, 42.943)
    x, y = regular_axes(bounds, 241)
    expected = local_mask(x, y, vent, "f")
    assert expected[120, 120] == 0 and expected[0, 0] == 1
    assert shoreline_tier(np.array([-100., -100., 100., 100.]), 960) == "f"
    figure, ax = plt.subplots()
    try:
        base(ax, bounds, vent, resolution=241)
        rgb = np.asarray(ax.images[0].get_array())
        is_water = np.all(np.isclose(rgb, [.898, .937, .953]), axis=-1)
        np.testing.assert_array_equal(is_water, expected == 0)
        assert len(ax.collections) == 1  # The outline follows the same land-water transition.
    finally:
        plt.close(figure)


def test_st_vincent_shoreline_at_all_local_s1_positions():
    from pyproj import Transformer
    from benchmarks.st_vincent_shoreline import SRC
    from src.empirical_isopach.visualization import shorelines

    # Match the archived 2020 non-water bits and the independent fixed-site comparison.
    assert shorelines.VINCENT_FILE.read_bytes() == (SRC / shorelines.VINCENT_FILE.name).read_bytes()
    raw = np.genfromtxt(SRC / "constantinescu-s1.csv", delimiter=",", skip_header=1, usecols=(1, 2))[:77]
    vent = (-61.182506515, 13.331873710)
    to_geo = Transformer.from_crs(32620, 4326, always_xy=True)
    forward, _, _ = make_laea_transform(*vent)
    x, y = forward.transform(*to_geo.transform(*raw.T))
    land = np.diag(local_mask(x, y, vent, "f", st_vincent=True))
    assert np.flatnonzero(land == 0).tolist() == [3, 75]
    assert np.count_nonzero(np.diag(local_mask(x, y, vent, "f")) == 0) == 16
