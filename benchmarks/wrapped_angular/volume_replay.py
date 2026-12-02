"""Check every reported volume and contour-selection decision against its signed native fit."""

import json
import numpy as np
import pandas as pd
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.thickness_area.contours import superlevels
from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.thickness_area.contours import SCREENS, select_ranks
from src.empirical_isopach.thickness_area.estimates import PROTOCOL, DIRECT, FAMILIES, algorithm_sha256


def verify_volumes(record, native=None):
    native = result_home(record) / FAMILY if native is None else native
    home = native / "volume-methods"
    data, meta = audited_data(record["path"])
    rec = json.loads((home / "volume-methods.json").read_text())
    assert rec["protocol"] == PROTOCOL and meta["input_sha256"] == rec["input_sha256"]
    assert rec["native_manifest_sha256"] == digest(native / "artifacts.json")
    assert rec["native_median_grid_sha256"] == digest(native / "median-grid.npz")
    assert set(rec["artifacts_sha256"]) == {
        "source-stations.csv",
        "contour-selection.csv",
        "volume-methods.csv",
        "thickness-area.png",
        "profiles.csv",
    }
    assert all(digest(home / k) == v for k, v in rec["artifacts_sha256"].items())
    # The previous engine at f4168ee6 used the same source partition for all
    # historical packets. Recompute every retained rank integral below.
    previous = "9e877a18bd79035bc8b1dd21e2376fc318399032280cb0be2d723133c8eedd3b"
    allowed = {algorithm_sha256()}
    if json.loads((native / "report.json").read_text())["protocol"] == "wrapped-angular-cumulative-thinning-v1":
        allowed.add(previous)
    assert rec["algorithm_sha256"] in allowed
    profiles = pd.read_csv(home / "profiles.csv")
    sample = profiles.iloc[np.linspace(0, len(profiles) - 1, 5, dtype=int)]
    with np.load(native / "median-grid.npz") as grid:
        field = PolarField(grid["radii_km"], grid["log10_cm"], grid["axis"].item())
    area, _, total = superlevels(field, sample.thickness_cm)
    np.testing.assert_allclose(area, sample.direct_area_km2, rtol=2e-7, atol=1e-6)
    np.testing.assert_allclose(total, rec["direct_km3"], rtol=1e-9)
    source = pd.read_csv(home / "source-stations.csv")
    np.testing.assert_array_equal(source.row_id, data.row_ids)
    source_ids = source[source.source_local].row_id.tolist()
    assert (
        source_ids
        == rec["source_local_rows"]
        == json.loads((native / "report.json").read_text())["fit"]["source_rows"]
    )
    ranks = pd.read_csv(home / "contour-selection.csv")
    values = pd.read_csv(home / "volume-methods.csv")
    stop = np.sqrt(rec["whole_earth_area_km2"])
    assert set(values[values.principal].method) == {DIRECT, *FAMILIES}
    np.testing.assert_allclose(
        rec["direct_km3"],
        json.loads((native / "deposit.json").read_text())["median_map_volume_km3"],
        rtol=1.0e-9,
    )
    np.testing.assert_allclose(
        rec["direct_km3"], rec["regional_km3"] + rec["local_excess_km3"], rtol=1.0e-10
    )
    for s, coverage in SCREENS.items():
        ix = select_ranks(ranks, coverage)
        np.testing.assert_array_equal(ix, np.flatnonzero(ranks[s]))
        actual = values[values.screen == s].set_index("method")
        if not len(ix):
            assert actual.empty
            continue
        # Use the unrounded native fit parameters for integration. Segment allocation can
        # tie at floating-point precision when the printed area ranks form straight lines.
        from src.empirical_isopach.thickness_area.area_laws import Law
        from src.empirical_isopach.thickness_area.classical_thinning import Power, Segments

        pars = rec["fits"][s]["parameters"]
        models = {
            FAMILIES[0]: Segments(**{key: np.asarray(v) for key, v in pars[FAMILIES[0]].items()}),
            FAMILIES[1]: Power(**pars[FAMILIES[1]]),
            FAMILIES[2]: Law(**pars[FAMILIES[2]]),
        }
        band = ranks.iloc[ix]
        for name, form in models.items():
            for index, col in ((0, "volume_km3"), (-1, "whole_profile_km3")):
                r = band.iloc[index]
                tail = form.integral(r.sqrt_area_km, stop, r.thickness_cm)
                expected = r.enclosed_regional_km3 + rec["local_excess_km3"] + tail
                np.testing.assert_allclose(actual.loc[name, col], expected, rtol=1.0e-9)
            np.testing.assert_allclose(
                actual.loc[name, "distal_km3"]
                + actual.loc[name, "mapped_regional_core_km3"]
                + rec["local_excess_km3"],
                actual.loc[name, "volume_km3"],
            )
