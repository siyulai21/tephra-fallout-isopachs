"""Refit the wrapped posterior under named alternative readings of the European field records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.european_airfall import ROOT, CI, LST, csv_bytes, read_csv
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import dataset_record, resolve_dataset
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256


def scenarios(slug):
    if slug == CI:
        return [
            ("principal", [], {}),
            ("omit-compiler-russian-plain", [f"S2-Russia{i:02}" for i in range(1, 17)], {}),
            ("omit-historical-basal-pumice", ["R03-SM", "R03-TRE"], {}),
            ("omit-san-martino", ["R03-SM"], {}),
            ("one-record-per-rounded-cell", ["S2-Italia46", "S2-Italia47", "S2-Italia60"], {}),
            ("urluia-northwest-section", [], {"F13-URL": ("measurement", "50", "")}),
            ("s2-rudkino-and-monticchio", [], {"S2-Russia17": ("measurement", "3", ""),
                                               "T1-LGdM": ("measurement", "15", "")}),
        ]
    return [
        ("principal", [], {}),
        ("omit-hamelsee", ["LST-476"], {}),
        ("omit-recurring-eifel-range", [f"LST-{n}" for n in (505, 514, 524, 526, 539, 541, 554)], {}),
        ("omit-separated-primary-beds", ["LST-280", "LST-327", "LST-503"], {}),
        ("netzen-catalogue-cap", [], {"LST-196": ("upper_limit", "1", "")}),
        ("netzen-all-three-silt-beds", [], {"LST-196": ("measurement", "2.5", "")}),
        ("one-shelter-at-regional-coordinate", [], {"LST-483": ("interval", "10", "20")}),
    ]


def modified(source, ledger, omitted, edits, temp):
    rows = read_csv(source)
    fields = list(rows[0])
    ids = {r["EvidenceID"] for r in rows}
    if not set(omitted) <= ids:
        raise ValueError("Unknown deletion")
    additions = set(edits) - ids
    for key in sorted(additions):
        site = ledger[key]
        rows.append({**dict.fromkeys(fields, ""), "EvidenceID": key, "Site": site["site"],
                     "Lat": site["latitude"], "Lon": site["longitude"], "Vent Lon": rows[0]["Vent Lon"],
                     "Vent Lat": rows[0]["Vent Lat"], "Reference": site["reference"]})
    for r in rows:
        if r["EvidenceID"] in edits:
            kind, value, high = edits[r["EvidenceID"]]
            r.update(Kind=kind, Thickness=value if kind=="measurement" else "",
                     Limit_cm=value if kind.endswith("_limit") else "",
                     Lower_cm=value if kind=="interval" else "", Upper_cm=high)
    raw = temp / "reported.csv"
    raw.write_bytes(csv_bytes(fields, [r for r in rows if r["EvidenceID"] not in omitted]))
    target = temp / "effective.csv"
    target.write_bytes(fitting_bytes(raw))
    return target


def run(slug, output):
    rec = dataset_record(resolve_dataset(slug))
    data, meta = audited_data(rec["path"])
    source = source_for(meta, data)
    audit = ROOT / "data" / rec["audit"]
    ledger = {r["id"]: r for r in read_csv(audit.with_name("localities.csv"))}
    cases = []
    with TemporaryDirectory() as temp:
        for name, omitted, edits in scenarios(slug):
            path = modified(ROOT / "data" / rec["reported_file"], ledger, omitted, edits, Path(temp))
            sample, edition = read_observations(path)
            if name == "principal" and path.read_bytes() != rec["path"].read_bytes():
                raise ValueError("Principal sensitivity control differs from the registered input")
            deposit, _, _, _ = fit(sample, meta["vent_lonlat"][1], source)
            vol = integrate(deposit, sample.xy, meta["vent_lonlat"][1])
            cases.append(dict(scenario=name, omitted=omitted, readings=edits, observations=len(sample.xy),
                              fitting_sha256=edition["input_sha256"], quartile_map_integrals_km3=vol["volumes_km3"],
                              relative_refinement=vol["relative_refinement"], quadrature_passed=vol["passed"]))
            print(name, vol["volumes_km3"], flush=True)
    packet = dict(case=slug, principal_input_sha256=meta["input_sha256"], engine_sha256=engine_sha256(),
                  source_sha256=source["source_sha256"], probabilities=[0.25,0.5,0.75],
                  definition="Native full-field quadrature on Earth. Every alternative uses the same eruption source geometry.",
                  scenarios=cases)
    output.write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def map_band_check(slug, output):
    from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, MapView, read
    from src.empirical_isopach.visualization.deposit_field import polar_nodes
    from src.empirical_isopach.visualization.thickness_band import PROBABILITIES, field_quantiles
    data, meta = audited_data(resolve_dataset(slug))
    home = ROOT / "eruptions" / slug / "results" / FAMILY
    receipt = json.loads((home / "deposit.json").read_text())
    shape = receipt["thickness_band"]["grid_shape"]
    lat = meta["vent_lonlat"][1]
    view = MapView(read(home / "posterior.npz", meta), lat)
    _, grid, _ = polar_nodes(data, lat, *shape)
    xy = np.vstack(([0., 0.], grid))
    # Outside the conditioned source the native regional quantiles are analytic and ordered.
    conditioned = view.deposit.params is not None and not view.deposit.prior_only
    eligible = view.deposit.local(xy) if conditioned else np.zeros(len(xy), dtype=bool)
    points = xy[eligible]
    raw = view.values(points, PROBABILITIES) if len(points) else np.empty((3, 0))
    ix = np.flatnonzero(np.any(np.diff(raw, axis=0) < 0, axis=0))
    corrected = field_quantiles(view, points[ix]) if len(ix) else raw[:, :0]
    if not np.allclose(raw[1, ix], corrected[1], rtol=0, atol=1e-11) or not np.all(np.diff(corrected, axis=0)>=0):
        raise ValueError("Map quartiles must be ordered and preserve the native median")
    packet = dict(input_sha256=meta["input_sha256"], posterior_sha256=sha256((home/"posterior.npz").read_bytes()).hexdigest(),
                  grid_shape=shape, distinct_grid_points=len(xy), conditioned_source_points=len(points), crossed_points=len(ix), probabilities=PROBABILITIES,
                  nodes=[dict(xy_km=points[i].tolist(), raw_cm=(10.**raw[:,i]).tolist(),
                              displayed_cm=(10.**corrected[:,j]).tolist()) for j,i in enumerate(ix)])
    output.write_text(json.dumps(packet, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(LST, CI))
    parser.add_argument("output", type=Path)
    parser.add_argument("--map-band", action="store_true")
    args = parser.parse_args()
    (map_band_check if args.map_band else run)(args.case, args.output)
