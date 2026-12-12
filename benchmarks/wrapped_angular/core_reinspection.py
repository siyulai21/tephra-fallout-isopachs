"""Replay the competing core readings, the preceding releases and local contour reach."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.sakurajima_satsuma import csv_bytes
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, read
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks

OUTPUT = ROOT / "comparisons/wrapped-angular-covariance/core-reinspection"
WB6 = "ASO-LEGACY-067"
NEW = ("GH99-1246", "BT1", "NGA-1")
# Each change replaces one event at the named station. A previous scenario restores
# the exact earlier reported row and order before applying the specified changes.
SCENARIOS = {
    "toya": {
        "previous": (True, (), {}),
        "previous-G4-6.5": (True, (), {"T054": ("measurement", 6.5)}),
        "previous-omit-G4": (True, ("T054",), {}),
        "principal": (False, (), {}),
        "omit-G4": (False, ("T054",), {}),
        "omit-GH99": (False, ("GH99-1246",), {}),
        "omit-BT1": (False, ("BT1",), {}),
        "omit-NGA1": (False, ("NGA-1",), {}),
        "NGA1-130cm-ceiling": (False, (), {"NGA-1": ("upper_limit", 130)}),
        "NGA1-65cm-measurement": (False, (), {"NGA-1": ("measurement", 65)}),
    },
    "aso-4": {
        "previous": (True, (), {}),
        "principal": (False, (), {}),
        "WB6-6cm-ceiling": (True, (), {WB6: ("upper_limit", 6)}),
    },
}
LEVELS = {"toya": {"T054": (8,), "GH99-1246": (2, 4), "BT1": (16, 32), "NGA-1": (16, 32)},
          "aso-4": {WB6: (4, 8, 16)}}


def inputs(slug, name, current, old):
    previous, omitted, changed = SCENARIOS[slug][name]
    rows = [dict(r) for r in current]
    if previous and slug == "toya":
        rows = [old if r["EvidenceID"] == "T054" else r for r in rows if r["EvidenceID"] not in NEW]
    elif previous:
        # Previous accepted CSV row 65 (header is row 1).
        rows.insert(63, old)
    rows = [dict(r) for r in rows if r["EvidenceID"] not in omitted]
    for r in rows:
        if r["EvidenceID"] in changed:
            kind, value = changed[r["EvidenceID"]]
            r.update(Kind=kind, Thickness="", Limit_cm="", Lower_cm="", Upper_cm="")
            r["Thickness" if kind == "measurement" else "Limit_cm"] = str(value)
    return rows


def outer_reach(post, forward, vent, bearing, levels):
    # Outermost above-threshold sample on a fixed WGS84 ray, then refine that
    # crossing by bisection. Return a blank if the level is never attained.
    def thickness(rad):
        lon, lat, _ = GEOD.fwd(np.full(len(rad), vent[0]), np.full(len(rad), vent[1]),
                               np.full(len(rad), bearing), np.asarray(rad) * 1000)
        xy = np.column_stack(forward.transform(lon, lat))
        return np.exp(post.quantiles(xy, (.5,))[0])
    radius = np.arange(0., 2501., 10.)
    curve = thickness(radius)
    if np.any(curve[-1] >= min(levels)):
        raise ValueError("Outer crossing extends beyond the sampled bearing")
    reaches = {}
    for level in levels:
        hits = np.flatnonzero(curve >= level)
        if not len(hits):
            reaches[level] = None
            continue
        lo, hi = radius[hits[-1]:hits[-1]+2]
        for _ in range(8):
            midpoint = (lo + hi) / 2
            if thickness([midpoint])[0] >= level:
                lo = midpoint
            else:
                hi = midpoint
        reaches[level] = round((lo + hi) / 2, 1)
    return reaches


def run(slug, verify, previous_packet=None):
    path = resolve_dataset(slug)
    _, meta = audited_data(path)
    current = read_csv(ROOT / meta["reported_source"])
    old, = read_csv(OUTPUT / f"{slug}-previous-row.csv")
    audit = json.loads((ROOT / "data" / meta["audit"]["file"]).read_text())
    baseline = (audit["preceding_release"]["fitting_sha256"] if slug == "toya" else
                audit["core_review"]["preceding_fitting_sha256"])
    rows_by_id = {r["EvidenceID"]: r for r in [old, *current] if r["EvidenceID"]}
    vent = meta["vent_lonlat"]
    forward = make_laea_transform(*vent)[0]
    output = OUTPUT / f"{slug}-refits.csv"
    saved = pd.read_csv(output, keep_default_na=False).set_index(["scenario", "site", "level_cm"]) if verify else None
    results = []
    with TemporaryDirectory() as folder:
        source, target = (Path(folder) / n for n in ("reported.csv", "fitting.csv"))
        for name in SCENARIOS[slug]:
            rows = inputs(slug, name, current, old)
            source.write_bytes(csv_bytes(list(current[0]), rows))
            target.write_bytes(fitting_bytes(source))
            data, scenario = audited_data(target)
            digest = scenario["input_sha256"]
            if name in ("previous", "principal"):
                assert digest == (baseline if name == "previous" else meta["input_sha256"])
            published = None
            if verify and name in ("principal", "previous"):
                packet = ROOT / "eruptions" / slug / "results" / FAMILY if name == "principal" else previous_packet
                if packet is not None:
                    published = read(packet / "posterior.npz", dict(meta, input_sha256=digest))
            if not verify:
                train = data.canonical()
                post, regional, _, diag = fit(train, vent[1])
                volume = integrate(post, train.xy, vent[1])
                checks = numerical_checks(diag)["passed"]
            used = {r["EvidenceID"] for r in rows}
            for key, levels in LEVELS[slug].items():
                row = rows_by_id[key]
                lon, lat = float(row["Lon"]), float(row["Lat"])
                az, _, distance = GEOD.inv(*vent, lon, lat)
                xy = np.array([forward.transform(lon, lat)])
                qs = (.025, .5, .975)
                if verify:
                    for level in levels:
                        record = saved.loc[name, key, level]
                        assert record.input_sha256 == digest and record.observations == len(data.xy)
                        assert record.in_fit == (key in used) and record.integration_passed and record.fit_passed
                        assert 0 < record.field_p025_cm <= record.field_median_cm <= record.field_p975_cm
                        assert 0 < record.bed_p025_cm <= record.bed_median_cm <= record.bed_p975_cm
                        if published is not None:
                            np.testing.assert_allclose(
                                [record.field_p025_cm, record.field_median_cm, record.field_p975_cm],
                                np.exp(published.quantiles(xy, qs)[:, 0]), rtol=2e-5)
                    continue
                field = np.exp(post.quantiles(xy, qs)[:, 0])
                bed = regional.distribution(xy, noise=True)
                bed_q = [np.exp(bed.quantile(q)[0]) for q in qs]
                for level, reach in outer_reach(post, forward, vent, az, levels).items():
                    results.append(dict(scenario=name, site=key, level_cm=level, outer_reach_km=reach,
                        bearing_deg=az % 360, distance_km=distance / 1000, in_fit=key in used,
                        field_p025_cm=field[0], field_median_cm=field[1], field_p975_cm=field[2],
                        bed_p025_cm=bed_q[0], bed_median_cm=bed_q[1], bed_p975_cm=bed_q[2],
                        observations=len(train.xy), input_sha256=digest,
                        median_map_km3=volume["volumes_km3"][1], fit_passed=checks,
                        integration_passed=volume["passed"]))
            if not verify:
                print(slug, name, len(data.xy), flush=True)
    if verify:
        assert len(saved) == len(SCENARIOS[slug]) * sum(map(len, LEVELS[slug].values()))
    else:
        pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SCENARIOS)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--previous-packet", type=Path, help="Also check against the preceding archived posterior")
    args = parser.parse_args()
    run(args.case, args.verify, args.previous_packet)
