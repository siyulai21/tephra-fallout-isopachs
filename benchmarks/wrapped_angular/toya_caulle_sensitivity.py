"""Replay field interpretations and check their influence on the wrapped posterior."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from benchmarks.european_airfall import COLUMNS, ROOT, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.toya_caulle_airfall import CAULLE, TOYA
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks

# An omitted site and the competing published reading answer different field questions.
# Events are (Kind, first endpoint, upper endpoint for a range).
SCENARIOS = {
    CAULLE: {
        "principal": ([], {}),
        "without-section-038": (["PC-038"], {}),
        "without-negative-subtotals": (["PC-GPS53", "PC-GPS159"], {}),
        "without-vent-area-sections": (["PC-055", "PC-056"], {}),
        "without-Rio-Gol-Gol": (["PC-057"], {}),
        "without-Jacobacci": (["PC-055R"], {}),
        "without-nearby-pass-GPS12": (["PC-GPS12"], {}),
    },
    TOYA: {
        "principal": ([], {}),
        "without-Takushin": (["T017"], {}),
        "Takushin-original-table": ([], {"T017": ("measurement", 100, "")}),
        "without-dispersed-host-ceilings": (["T021", "T022", "T058"], {}),
        "without-Hachimori-proxy": (["T041"], {}),
        "without-Oga-exposures": (["T044", "T045"], {}),
        "Oga-original-readings": ([], {"T044": ("measurement", 55, ""), "T045": ("measurement", 6, "")}),
        "without-Kudo-mixed-bed": (["T050"], {}),
        "Kudo-basal-minimum-only": ([], {"T050": ("lower_limit", 14, "")}),
        "without-Kitakami-patches": (["T057"], {}),
        "without-corrected-marine-stations": (["T055", "T058"], {}),
        "ODP1150A-full-host-ceiling": ([], {"T056": ("upper_limit", 76, "")}),
    },
}
SENTINELS = {CAULLE: ["PC-055", "PC-057", "PC-038", "PC-055R"], TOYA: ["T017", "T044", "T050", "T055", "T058"]}


def scenario_table(original, ledger, omitted, changes):
    revised = {r["EvidenceID"]: dict(r) for r in original}
    for key in omitted:
        del revised[key]
    for key, (kind, value, upper) in changes.items():
        if kind == "position":
            revised[key].update(Lon=value, Lat=upper)
            continue
        if key not in revised:
            r = ledger[key]
            revised[key] = dict(original[0], EvidenceID=key, Site=r["site"], Lon=r["longitude"],
                                Lat=r["latitude"], Reference=r["reference"])
        row = revised[key]
        row.update(Kind=kind, Thickness="", Limit_cm="", Lower_cm="", Upper_cm=upper)
        column = {"measurement": "Thickness", "lower_limit": "Limit_cm", "upper_limit": "Limit_cm", "interval": "Lower_cm"}[kind]
        row[column] = value
    return list(revised.values())


def run(slug, verify):
    run_scenarios(slug, verify, SCENARIOS[slug], SENTINELS[slug], 1 if slug == CAULLE else 4)


def run_scenarios(slug, verify, scenarios, keys, threshold, *, principal=None, checkpoints=None, output=None):
    """Rebuild each field interpretation, retaining common locations and a fixed bearing."""
    path = resolve_dataset(slug)
    _, meta = audited_data(path)
    original = read_csv(ROOT / meta["reported_source"])
    folder = (ROOT / "data" / meta["audit"]["file"]).parent
    ledger = {r["id"]: r for r in read_csv(folder / "localities.csv")}
    vent = meta["vent_lonlat"]
    forward, _, _ = make_laea_transform(*vent)
    points = [forward.transform(float(ledger[k]["longitude"]), float(ledger[k]["latitude"])) for k in keys]
    # Fixed geodesic toward the most distal sentinel. The reach is sampled every 5 km.
    azimuth, _, _ = GEOD.inv(*vent, float(ledger[keys[-1]]["longitude"]), float(ledger[keys[-1]]["latitude"]))
    radius = np.arange(0, 1501, 5)
    ray = [forward.transform(*GEOD.fwd(*vent, azimuth, float(r) * 1000)[:2]) for r in radius]
    reach = f"distal_bearing_{threshold}cm_reach_km"
    output = folder / "wrapped-sensitivity.csv" if output is None else Path(output)
    if checkpoints is not None:
        checkpoints = Path(checkpoints) / slug
        checkpoints.mkdir(parents=True, exist_ok=True)
        engine = engine_sha256()
        scorer = sha256(Path(__file__).read_bytes()).hexdigest()
    if verify:
        saved = pd.read_csv(output).set_index("scenario")
        if list(saved.index) != list(scenarios):
            raise ValueError(f"Unexpected scenarios at {slug}")
    results = []
    with TemporaryDirectory() as folder_name:
        reported, fitting = (Path(folder_name) / name for name in ("reported.csv", "fitting.csv"))
        for name, (omitted, changes) in scenarios.items():
            rows = scenario_table(original, ledger, omitted, changes)
            reported.write_bytes(csv_bytes(COLUMNS, rows))
            fitting.write_bytes(fitting_bytes(reported))
            data, scenario = audited_data(fitting)
            if name == "principal" and scenario["input_sha256"] != meta["input_sha256"]:
                raise ValueError("Principal sensitivity input differs from the registered fit")
            if verify:
                row = saved.loc[name]
                assert row.input_sha256 == scenario["input_sha256"] and row.observations == len(rows)
                assert row.regional_numerics_passed and row.integration_passed
                assert 0 <= row[reach] < max(radius)
                columns = ["q25_map_km3", "median_map_km3", "q75_map_km3"]
                assert (np.diff(row[columns].to_numpy(dtype=float)) > 0).all()
                assert all(row[k + "_median_cm"] > 0 for k in keys)
                continue
            cache = None
            if checkpoints is not None and name != "principal":
                identity = dict(scenario=name, sha256=scenario["input_sha256"], engine=engine, scorer=scorer,
                                keys=keys, threshold=threshold, locations=points, ray=ray)
                fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                cache = checkpoints / (fingerprint + ".json")
                if cache.exists():
                    entry = json.loads(cache.read_bytes())
                    payload = json.dumps(entry["result"], sort_keys=True, allow_nan=False)
                    if (entry["fingerprint"] != fingerprint
                            or entry["result"]["input_sha256"] != scenario["input_sha256"]
                            or entry["sha256"] != sha256(payload.encode()).hexdigest()):
                        raise ValueError(f"Damaged sensitivity checkpoint at {cache}")
                    results.append(entry["result"])
                    print(slug, name, "resumed", flush=True)
                    continue
            if name == "principal" and principal is not None:
                posterior, diagnostics, volume = principal
            else:
                train = data.canonical()
                posterior, _, _, diagnostics = fit(train, vent[1])
                volume = integrate(posterior, train.xy, vent[1])
            q25, median, q75 = volume["volumes_km3"]
            values = np.exp(posterior.quantiles(np.asarray(points + ray), [.5])[0])
            above = radius[values[len(keys):] >= threshold]
            if len(above) and above[-1] == radius[-1]:
                raise ValueError(f"Extend the sensitivity ray for {slug} {name}")
            results.append(dict(scenario=name, observations=len(rows), input_sha256=scenario["input_sha256"],
                                q25_map_km3=q25, median_map_km3=median, q75_map_km3=q75,
                                regional_numerics_passed=numerical_checks(diagnostics)["passed"],
                                integration_passed=volume["passed"], bearing_deg=azimuth % 360,
                                **{reach: int(above[-1]) if len(above) else 0},
                                **{k + "_median_cm": v for k, v in zip(keys, values[:len(keys)], strict=True)}))
            print(slug, name, len(rows), f"{median:.3f} km³", flush=True)
            if cache is not None:
                results[-1] = {k: v.item() if isinstance(v, np.generic) else v for k, v in results[-1].items()}
                payload = json.dumps(results[-1], sort_keys=True, allow_nan=False)
                entry = dict(fingerprint=fingerprint, sha256=sha256(payload.encode()).hexdigest(), result=results[-1])
                temporary = cache.with_suffix(".tmp")
                temporary.write_text(json.dumps(entry, allow_nan=False) + "\n")
                temporary.replace(cache)
    if not verify:
        pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="SLUG")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for case in args.cases or SCENARIOS:
        if case not in SCENARIOS:
            parser.error(f"Unknown case {case}")
        run(case, args.verify)
