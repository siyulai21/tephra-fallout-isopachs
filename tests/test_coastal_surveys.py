"""Independent controls on the new map inputs, receipt identities and field claims."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.andes_calbuco_water import TABLE, run
from benchmarks.wrapped_angular import wrapped_records
from benchmarks.principal_input_figures import packet, readable_ticks
from src.Laea import make_laea_transform
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.visualization.relief import atlas_terrain, coastal_inventory, elevation, sample
from src.empirical_isopach.visualization.shorelines import (
    IGN,
    WATER_BOX,
    island_mask,
    lake_mask,
    local_mask,
)

ROOT = Path(__file__).resolve().parents[1]
PALMA = "tajogaite-2021"
CALBUCO = "calbuco-2015"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def case(slug):
    return next(r for r in datasets() if r["slug"] == slug)


def release(slug):
    return ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"


def test_narrow_transect_keeps_adjacent_negative_tick_labels_separate():
    from matplotlib import pyplot as plt

    with atlas_terrain(PALMA):
        _, _, _, meta, _ = packet(case(PALMA))
    x0, y0, x1, y1 = meta["details"][23]["bounds_km"]
    fig = plt.figure(figsize=(15, 9.5), dpi=160)
    try:
        ax = fig.add_axes([.073, .323, .423, .544])
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
        ax.tick_params(labelsize=8)
        assert readable_ticks(ax)[0] < 6
        labels = [t.get_window_extent(fig.canvas.get_renderer()) for t in ax.get_xticklabels()]
        assert len(labels) >= 2
        assert all(b.x0 - a.x1 >= 4 * fig.dpi / 72 for a, b in zip(labels, labels[1:]))
    finally:
        plt.close(fig)


def test_replay_distinguishes_core_and_pit_locations_without_adding_sites():
    run()
    checks = rows(TABLE)
    assert len(checks) == 12 and [r["site"] for r in checks if r["position"] == "disputed"] == ["EN02"]
    cores = [r for r in checks if r["medium"] == "core"]
    assert len(cores) == 8 and sum(int(r["gshhg_land"]) for r in cores) == 7
    for row in checks:
        assert row["water2020"] == row["water2021"] == ("80" if row in cores else "10")
    included = {r["EvidenceID"] for r in rows(case(CALBUCO)["path"])}
    previous = {r["EvidenceID"] for r in rows(ROOT / "data/replay/calbuco-2015-pre-segura-fitting.csv")}
    pre_craft = {r["EvidenceID"] for r in rows(ROOT / "data/replay/calbuco-2015-pre-craft-fitting.csv")}
    pre_rincon = {r["EvidenceID"] for r in rows(ROOT / "data/replay/calbuco-2015-pre-rincon-fitting.csv")}
    assert (len(previous), len(pre_craft), len(pre_rincon), len(included)) == (211, 256, 257, 258)
    assert previous < pre_craft < pre_rincon < included
    assert pre_rincon - pre_craft == {"L24-PIE1-10422-T7"}
    assert included - pre_rincon == {"D18-TOT90217-T5"}
    assert len({k for k in included - previous if k.startswith("SA-KAL-")}) == 44
    assert "GA-CALRO-2" in included - previous
    assert {"M-" + r["site"] for r in checks} - included == {"M-EN02", "M-LPT07", "M-LPT08"}


def test_mask_end_to_end_at_all_eight_calbuco_core_sites():
    checks = [r for r in rows(TABLE) if r["medium"] == "core"]
    vent = (-72.618, -41.330)
    fwd, _, _ = make_laea_transform(*vent)
    x, y = fwd.transform([float(r["longitude"]) for r in checks], [float(r["latitude"]) for r in checks])
    assert np.diag(local_mask(x, y, vent, "f")).sum() == 7
    for tier in "fhi":
        assert np.all(np.diag(local_mask(x, y, vent, tier, calbuco=True)) == 0)
    # Adjacent half-open edges never replace a neighbour with the last cell of the crop.
    west, south, east, north = WATER_BOX
    array = np.full(4, -1, dtype=np.int8)
    lake_mask(array, np.array([west, east, west, west - 0.01]), np.array([north, north, south, north]))
    assert array[0] in (0, 1) and list(array[1:]) == [-1, -1, -1]


def test_ign_geometry_matches_all_shatto_coordinates_and_preserves_neighbours():
    assert IGN.read_bytes() == (ROOT / "data/sources" / PALMA / IGN.name).read_bytes()
    sites = rows(ROOT / "data/audits" / PALMA / "localities.csv")
    selected = [r for r in sites if len(r["id"]) == 4 and r["id"].startswith("S") and r["id"][1:].isdigit()]
    assert len(selected) == 481
    x, y = np.array([[float(r["longitude"]), float(r["latitude"])] for r in selected]).T
    mask = np.full(len(selected) + 3, -1, dtype=np.int8)
    island_mask(mask, np.r_[x, -17.70, -16.6, -18.2], np.r_[y, 28.60, 28.2, 28.7])
    assert np.all(mask[:-3] == 1) and list(mask[-3:]) == [0, -1, -1]


@pytest.mark.parametrize(
    "slug,lon,lat,span,seconds",
    [
        (PALMA, -17.8647, 28.6126, 4.0, 1),
        (PALMA, -18.001, 28.80, 42.0, 3),
        (CALBUCO, -72.46, -41.3, 14.0, 1),
        (CALBUCO, -72.47, -36.75, 10.0, 3),
        (CALBUCO, -68.06, -38.95, 10.0, 3),
    ],
)
def test_coastal_detail_resolution(slug, lon, lat, span, seconds):
    x, y = np.array([lon]), np.array([lat])
    tile = next(
        t
        for t in coastal_inventory()["tiles"]
        if t["case"] == slug
        and t["arcseconds"] == seconds
        and t["bounds"][0] < lon < t["bounds"][2]
        and t["bounds"][1] < lat < t["bounds"][3]
    )
    with atlas_terrain(slug):
        z = elevation(x, y, np.array([True]), span)
    np.testing.assert_allclose(z, sample(tile, x, y), atol=0.001)


@pytest.mark.parametrize("slug,count,key", [(PALMA, 192, "la_palma"), (CALBUCO, 113, "calbuco")])
def test_distinct_map_layers_and_coverage(slug, count, key):
    record = case(slug)
    with atlas_terrain(slug):
        xy, _, panels, manifest, _ = packet(record)
    region = manifest["regional_index"]
    visible = np.flatnonzero(((xy >= region["bounds_km"][:2]) & (xy <= region["bounds_km"][2:])).all(axis=1))
    children = np.concatenate([panels[n - 1].indices for n in region["detail_numbers"]])
    assert len(children) == count
    np.testing.assert_array_equal(visible, np.sort(children))
    if slug == CALBUCO:
        # The five stations south of Lago Rupanco fall north of the inset.
        ids = [r["EvidenceID"] for r in rows(record["path"])]
        outside = set(ids) - {ids[i] for i in visible}
        assert {k for k in outside if k.startswith("SA-KAL-")} == {
            f"SA-KAL-{i}" for i in range(39, 44)}
    maps = json.loads((release(slug) / "deposit.json").read_bytes())["map_views"]
    local = manifest["basemap_shoreline"][key]
    for view in maps.values():
        assert view["shoreline"][key] == local


def test_measured_coverage_excludes_ranges_and_minima_and_discloses_large_calbuco_fold():
    for slug, checks in ((CALBUCO, ((135, 137), (83, 137))), (PALMA, ((260, 262), (253, 262)))):
        rec, = wrapped_records([case(slug)])
        source = rows(ROOT / "data" / rec.get("reported_file", rec["file"]))
        with gzip.open(release(slug) / "heldout.csv.gz", "rt") as h:
            predictions = list(csv.DictReader(h))
        for design, (covered, total) in zip(("geographic", "quadrants"), checks, strict=True):
            test = [
                r
                for r in predictions
                if r["design"] == design and source[int(r["row_id"]) - 2]["Kind"] == "measurement"
            ]
            assert len(test) == total
            assert sum(0.025 <= float(r["cdf"]) <= 0.975 for r in test) == covered
        if slug == CALBUCO:
            largest = [r for r in test if r["fold"] == "0"]
            assert len(largest) == 133
            assert sum(float(r["cdf"]) > 0.975 for r in largest) == 54
            ratios = [
                float(r["bed_median_cm"]) / float(source[int(r["row_id"]) - 2]["Thickness"]) for r in largest
            ]
            assert max(ratios) < 1.0 and sum(r < 0.5 for r in ratios) == 129
