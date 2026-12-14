"""Near-field validation design. Test masks independently of fitted values."""
from collections import Counter
import json

import numpy as np
from pyproj import Transformer
import pytest

from benchmarks import tajogaite_las_manchas as lm
from benchmarks import tajogaite_las_manchas_cluster as study


def test_design_export_and_independent_chord_membership(tmp_path):
    fits, target_blob = study.run(export=tmp_path)
    assert len(set(fits.values())) == 9
    assert fits["one-LM"] == lm.FITTING.read_bytes()
    target_rows = lm.read_csv_from_bytes(target_blob)
    assert tuple(r["EvidenceID"] for r in target_rows) == study.TARGETS
    assert [float(r["Thickness"]) for r in target_rows] == [100., 182., 80., 58., 64., 140.]
    assert all(r["Kind"] == "measurement" and not r[lm.MARKER] for r in target_rows)
    assert (tmp_path/"targets.csv").read_bytes() == target_blob
    assert {r["EvidenceID"] for r in target_rows} == {"LM", "LP34", "LP35", "S004", "S268", "S415"}
    # Use straight-line distances in Earth-centred Cartesian coordinates.
    # For 3 km thresholds the chord correction is much smaller than the
    # distance of the nearest station from each decision boundary.
    geocentric = Transformer.from_crs(4979, 4978, always_xy=True)
    def xyz(r):
        return geocentric.transform(float(r["Lon"]), float(r["Lat"]), 0.)
    points = lm.read_csv_from_bytes(lm.scenario_tables()["section"][1])
    pos = np.array([xyz(r) for r in points])
    dst = np.linalg.norm(pos[:, None, :] - np.array([xyz(r) for r in target_rows])[None, :, :], axis=2)
    ids = np.array([r["EvidenceID"] for r in points])
    assert len(set(ids)) == 283
    for plan, blob in fits.items():
        if plan.startswith("one-"):
            keep = (ids != "LM") & (ids != plan[4:])
        else:
            radius = int(plan.split("-")[1][:-1])
            metric = dst[:, 0] if plan == "lm-500m" else dst.min(axis=1)
            assert np.min(abs(metric-radius)) > 6.
            keep = metric > radius
        training = lm.read_csv_from_bytes(blob)
        assert [r["EvidenceID"] for r in training] == ids[keep].tolist()
        assert (tmp_path/f"{plan}.csv").read_bytes() == blob
    assert fits["lm-500m"] == fits["union-500m"]
    keep = {r["EvidenceID"] for r in lm.read_csv_from_bytes(fits["lm-500m"])}
    assert set(ids)-keep == {*study.TARGETS, "R13", "R18", "R14", "R12"}


def test_nearest_source_families_and_no_leakage():
    indexed = study.source()
    masks = {r["id"]: r for r in lm.read_csv(study.DEST/"masks.csv")}
    exposure = lm.read_csv(study.DEST/"exposure.csv")
    design = json.loads((study.DEST/"design.json").read_bytes())
    assert len(exposure) == 60 and len(masks) == 283
    assert Counter(e["scope"] for e in exposure) == {
        "training comparison": 5, "individual holdout": 6, "group holdout": 24, "unscored": 25}
    for e in exposure:
        t, plan = e["target"], e["plan"]
        members = [name for name in masks if masks[name][plan] == "train"]
        if e["scope"] == "unscored":
            assert (t not in members) == (t == "LM")
        else:
            assert ("holdout" in e["scope"]) == (t not in members)
        assert e["target_in_training"] == str(t in members)
        assert "LM" not in members
        row = design["masks"][plan]
        assert len(members) == row["n"]
        assert sum(bool(indexed[k][lm.MARKER]) for k in members) == row["minima_as_points"]
        for family in ("any", *study.FAMILIES):
            others = [k for k in members if k != t and (family == "any" or masks[k]["source"] == family)]
            assert int(e[f"other_{family}_n"]) == len(others)
            if not others:
                assert not e[f"other_{family}_m"] and not e[f"other_{family}_id"]
            else:
                distance, key = min((float(masks[k][t+"_m"]), k) for k in others)
                assert e[f"other_{family}_id"] == key
                assert float(e[f"other_{family}_m"]) == distance
    assert [design["masks"][p]["n"] for p in study.GROUPED] == [273, 273, 249, 167]
    with pytest.raises(ValueError, match="lineage"):
        study.family({**indexed["S004"], "Reference": indexed["LP35"]["Reference"]})
