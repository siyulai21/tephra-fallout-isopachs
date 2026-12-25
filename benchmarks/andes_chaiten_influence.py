"""Change one feature of the Chumildén observation at a time, using the frozen model."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from benchmarks import andes_chaiten_challenge as check
from benchmarks import andes_chaiten_sensitivity as sens
from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import GEOD, ROOT, VENT, point
from benchmarks.european_airfall import COLUMNS, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

OUT = west.OUT / "influence"
# The only plan edit points the earlier fit at its immutable archive.
PLAN = "54afe2dbed4881c1706466a032a2d32cb52ff4f1a8f7c3dc81115829aae8d07c"
COAST = "bb125a01929f738f46022eeedba6a1afcdc004fba259e064268e65a690a88927"
BEFORE = ROOT / "comparisons/wrapped-angular-covariance/chaiten-west/before"
CASES = ("omit", "coastal", "locality", "1-mm", "4-mm", "interval", "logSD")
PLACES = ("village", "locality", "F30")
LEVELS = (.1, .5, 1., 2., 4.)
KM = np.arange(0., 150.5, .5)
ARTIFACTS = ("fields.csv", "nodes.csv.gz", "profiles.csv.gz", "reach.csv", "receipt.json",
             "screens.csv", "sites.csv")


def inputs(scratch):
    """Reconstitute each survey and check that the 328 fitted likelihoods and positions are unchanged."""
    if west.digest(OUT / "PLAN.md") != PLAN:
        raise ValueError("Different influence plan")
    original = read_csv(west.REPORTED)
    if original[-1]["EvidenceID"] != west.KEY or original[:-1] != read_csv(west.base.REPORTED):
        raise ValueError("Coastal observation is no longer a single addition")
    label = point(west.index("places")["locality"])
    change = {"locality": ("position", *label), "1-mm": ("measurement", "0.1", ""),
              "4-mm": ("measurement", "0.4", ""), "interval": ("interval", "0.1", "0.4")}
    reported, fitting = scratch / "reported.csv", scratch / "fitting.csv"
    for name in CASES:
        rows = sens.scenario_table(original, {}, [west.KEY] if name == "omit" else [],
                                   {west.KEY: change[name]} if name in change else {})
        cols = list(COLUMNS)
        if name == "logSD":
            cols.append("LogSD")
            rows[-1]["LogSD"] = str(float(np.log(2)))
        reported.write_bytes(csv_bytes(cols, rows))
        fitting.write_bytes(sens.fitting_bytes(reported))
        data, meta = sens.audited_data(fitting)
        mode = sens.effective_mode(data.xy, VENT[1])
        if mode != check.MODE or len(data.xy) != len(rows) or np.any(data.lower_censored & ~data.interval):
            raise ValueError("Continuation, row count or minimum translation mismatch")
        if name == "omit":
            if meta["input_sha256"] != west.PREVIOUS[west.base.FITTING]:
                raise ValueError("Earlier observations changed")
            base = data
        else:
            if name == "coastal" and meta["input_sha256"] != COAST:
                raise ValueError("Coastal observations changed")
            old = data.row_ids != 330
            for key in ("xy", "log_value", "row_ids", "log_sd", "censored", "lower_censored",
                        "interval_log_upper", "reported_minimum"):
                np.testing.assert_array_equal(getattr(data, key)[old], getattr(base, key))
            if data.log_sd[~old].item() != (np.log(2) if name == "logSD" else 0.):
                raise ValueError("Extra measurement noise changed")
            if data.interval[~old].item() != (name == "interval"):
                raise ValueError("Wrong type for the added observation")
        info = dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(rows),
                    continuation=mode, protocol=sens.protocol(mode), numerical_backend=sens.BACKEND,
                    engine_sha256=check.ENGINE)
        yield info, data, meta


def geometry(grid):
    projection = sens.make_laea_transform(*VENT)[0]
    f30, = [r for r in read_csv(west.base.REPORTED) if r["EvidenceID"] == "A5c-354"]
    xy = np.vstack([grid.xy[grid.names[s]] for s in PLACES[:2]] +
                   [projection.transform(float(f30["Lon"]), float(f30["Lat"]))])
    bearing = GEOD.inv(*VENT, *map(float, point(west.index("places")["village"])))[0] % 360
    axes = {k: (bearing+a) % 360 for k, a in (("left", -22.5), ("centre", 0), ("right", 22.5))}
    rays = np.array([projection.transform(*GEOD.fwd(*VENT, az, r*1000)[:2])
                     for az in axes.values() for r in KM])
    return xy, axes, rays


def recipe():
    files = (Path(__file__), Path(sens.__file__), Path(check.__file__), Path(west.__file__))
    return dict(plan_sha256=PLAN, scorer_sha256={f.name: west.digest(f) for f in files},
                spacing_m=250, ray_step_km=.5, last_km=150, levels_mm=list(LEVELS))


def packet_identity(folder, info):
    if folder is None:
        return {}
    report = json.loads((folder / "report.json").read_bytes())
    digest = west.digest(folder / "posterior.npz")
    if (report["input_sha256"] != info["input_sha256"]
            or digest != report["artifacts_sha256"]["posterior.npz"]
            or (info["scenario"] == "omit" and digest != check.PACKET)):
        raise ValueError("Wrong principal packet")
    return dict(engine_sha256=report["engine_sha256"], posterior_sha256=digest,
                report_sha256=west.digest(folder / "report.json"))


def training(data, state, detail, mode):
    if (detail["continuation"] != mode or state.regional.continuation.mode != mode
            or state.numerical_backend != sens.BACKEND or detail["training_rows"] != data.row_ids.tolist()
            or detail["covariance"] != "wrapped" or state.source is not None):
        raise ValueError("Changed rows, protocol or regional field")


def evaluate(info, data, meta, packet, folder, grid, sites, rays):
    mode = info["continuation"]
    with sens.using_numerics(sens.BACKEND):
        if packet:
            signed, signed_detail, truth = sens.principal(folder, meta, packet["engine_sha256"])
            training(data, signed, signed_detail, mode)
        if packet.get("engine_sha256") == check.ENGINE:
            post, detail = signed, signed_detail
            method = "signed"
        else:
            post, _, _, detail = sens.fit(data, VENT[1], continuation=mode)
            training(data, post, detail, mode)
            method = "refit"
        capture = sens.Capture(post)
        earth = sens.integrate(capture, data.xy, VENT[1])
        sectors = sens.sector_integrals(capture.values, earth)
        checks = sens.numerical_checks(detail)
        maps = np.asarray(earth["volumes_km3"])
        stations = np.exp(post.quantiles(sites, check.LEVELS)).T*10
        nodes = np.exp(post.quantiles(grid.xy, (.5,))[0])*10
        profile = np.exp(post.quantiles(rays, (.5,))[0])*10
        replay = {}
        if packet:
            replay["map_difference"] = float(np.max(np.abs(maps / truth["volumes_km3"]-1)))
            if method == "refit":
                ref = np.exp(signed.quantiles(grid.xy, (.5,))[0])*10
                replay["node_difference"] = float(np.max(np.abs(nodes/ref-1)))
            replay["passed"] = max(replay.values()) <= 1e-8
        result = dict(**info, method=method, q25_map_km3=maps[0], median_map_km3=maps[1], q75_map_km3=maps[2],
                      regional_numerics_passed=checks["passed"], integration_passed=earth["passed"],
                      screen_retained=checks["screen_retained"], max_ep_residual=checks["max_ep_residual"],
                      min_relative_ess=checks["min_relative_ess"],
                      log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                      max_relative_refinement=max(earth["relative_refinement"]), **sectors)
        return dict(**result, stations=stations.tolist(), nodes=nodes.tolist(), profile=profile.tolist(),
                    packet={**packet, **replay})


def reach(profile, axes):
    for (az, bearing), y in zip(axes.items(), np.asarray(profile).reshape(len(axes), -1), strict=True):
        for value in LEVELS:
            select = np.flatnonzero(y >= value)
            yield dict(ray=az, bearing_deg=bearing, level_mm=value, n_at_or_above=len(select),
                       first_km=KM[select[0]] if len(select) else -1,
                       last_km=KM[select[-1]] if len(select) else -1,
                       gaps=int(np.count_nonzero(np.diff(select) > 1)), outer_ge=bool(y[-1] >= value))


def screens(grid, nodes, reference):
    for key in grid.cells:
        if key[1] != 250:
            continue
        idx = grid.sites(key)
        current, before = nodes[idx], reference[idx]
        yield dict(region=key[0], count=len(idx), min_mm=current.min(), max_mm=current.max(),
                   min_ratio=(current/before).min(), max_ratio=(current/before).max(),
                   min_difference_mm=(current-before).min(), max_difference_mm=(current-before).max(),
                   largest_difference_node=int(idx[np.argmax(abs(current-before))]))


def changes(grid, axes, table):
    """Recompute all spatial comparisons from archived median predictions."""
    rays, regions = [], []
    for name in CASES:
        x, y = table["nodes"][name].to_numpy(), table["profiles"][name].to_numpy()
        if (not np.isfinite(x).all() or not np.isfinite(y).all() or min(x.min(), y.min()) <= 0
                or len(x) != len(grid.xy) or len(y) != len(axes)*len(KM)):
            raise ValueError("Invalid spatial comparison")
        rays.extend(dict(scenario=name, **r) for r in reach(y, axes))
        regions.extend(dict(scenario=name, **r) for r in screens(grid, x, table["nodes"]["omit"].to_numpy()))
    return {"reach": pd.DataFrame(rays), "screens": pd.DataFrame(regions)}


def assemble(grid, axes, records):
    fields, sites, packets = [], [], {}
    nodes = {"node": np.arange(len(grid.xy))}
    profiles = {"ray": np.repeat(list(axes), len(KM)),
                "bearing_deg": np.repeat(list(axes.values()), len(KM)), "km": np.tile(KM, len(axes))}
    for r in records:
        name = r["scenario"]
        nodes[name], profiles[name] = r["nodes"], r["profile"]
        if r["packet"]:
            packets[name] = r["packet"]
        for site, q in zip(PLACES, r["stations"], strict=True):
            sites.append(dict(scenario=name, site=site, q025_mm=q[0], median_mm=q[1], q975_mm=q[2]))
        fields.append({k: v for k, v in r.items() if k not in ("nodes", "profile", "stations", "packet")})
    table = dict(fields=pd.DataFrame(fields), sites=pd.DataFrame(sites),
                 nodes=pd.DataFrame(nodes), profiles=pd.DataFrame(profiles))
    table.update(changes(grid, axes, table))
    files = {"receipt.json": json_bytes(dict(**recipe(), packets=packets))}
    for name, t in table.items():
        if name in ("nodes", "profiles"):
            # Preserve binary64 predictions across a text round trip. Recomputed
            # differences at nearby nodes can be much smaller than either value.
            stream = BytesIO()
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as handle:
                handle.write(t.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode())
            files[name+".csv.gz"] = stream.getvalue()
        else:
            files[name+".csv"] = check.csv_table(t)
    files["SHA256SUMS"] = "".join(f"{sha256(files[k]).hexdigest()}  {k}\n" for k in ARTIFACTS).encode()
    return files


def field_audit(rows, expected, packets):
    if list(rows.scenario) != list(CASES) or set(packets) != {"omit", "coastal"}:
        raise ValueError("Missing scenario or packet")
    for (_, row), target in zip(rows.iterrows(), expected, strict=True):
        if any(row[k] != v for k, v in target.items()):
            raise ValueError("Input, count or protocol changed")
        key = row.scenario
        stamp = packets.get(key)
        if stamp:
            if row.method != ("signed" if stamp["engine_sha256"] == check.ENGINE else "refit"):
                raise ValueError("Changed packet interpretation")
            delta = max(stamp.get("node_difference", 0), stamp["map_difference"])
            if stamp["passed"] != (delta <= 1e-8):
                raise ValueError("Inconsistent replay status")
        elif row.method != "refit":
            raise ValueError("An alternative must use a fresh fit")
        valid = (row.screen_retained >= .99998 and row.max_ep_residual < 3e-6
                 and row.min_relative_ess >= .1 and row.log_evidence_scramble_range < .1)
        if (valid != row.regional_numerics_passed
                or (row.max_relative_refinement < .01) != row.integration_passed):
            raise ValueError("Inconsistent numerical status")
        if not 0 < row.q25_map_km3 < row.median_map_km3 < row.q75_map_km3 < np.inf:
            raise ValueError("Invalid map integral")
        if (not np.isclose(sum(row[k+"_km3"] for k in sens.SECTORS[:3]),
                           row.median_map_km3, rtol=1e-9, atol=0)
                or not all(0 < row[k+"30_km3"] < row[k+"_km3"] for k in sens.SECTORS[:3])
                or not all(0 <= row[k+"_refinement"] < np.inf for k in sens.SECTORS)):
            raise ValueError("Invalid sector partition")


def verify(folder):
    """Recover source rows, projection, comparisons, and checks without refitting."""
    west.run()
    manifest = "".join(f"{west.digest(folder / k)}  {k}\n" for k in ARTIFACTS)
    if (folder / "SHA256SUMS").read_text() != manifest:
        raise ValueError("Changed influence inventory")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    stamp = receipt.pop("packets")
    from benchmarks.andes_chaiten_replay import matches
    if (not matches(receipt, recipe()) or stamp["omit"]["posterior_sha256"] != check.PACKET
            or stamp["omit"]["engine_sha256"] != check.ENGINE):
        raise ValueError("Mismatch in analytical recipe or signed packet")
    with tempfile.TemporaryDirectory() as scratch:
        expected = [info for info, _, _ in inputs(Path(scratch))]
    results = pd.read_csv(folder / "fields.csv")
    field_audit(results, expected, stamp)
    grid = check.sampling_grid()
    _, axes, _ = geometry(grid)
    table = {key: pd.read_csv(folder / (key+".csv.gz"), converters={k: float for k in CASES})
             for key in ("nodes", "profiles")}
    np.testing.assert_array_equal(table["nodes"].node.values, np.arange(len(grid.xy)))
    rays = table["profiles"]
    np.testing.assert_array_equal(rays.ray.values, np.repeat(list(axes), len(KM)))
    np.testing.assert_allclose(rays.bearing_deg, np.repeat(list(axes.values()), len(KM)), rtol=1e-10)
    np.testing.assert_array_equal(rays.km.values, np.tile(KM, len(axes)))
    for key, df in changes(grid, axes, table).items():
        check.close_rows(df, pd.read_csv(folder / (key+".csv")))
    marks = pd.read_csv(folder / "sites.csv")
    for case in CASES:
        rows = marks.loc[marks.scenario == case]
        if (list(rows.site) != list(PLACES) or not (rows.q025_mm > 0).all()
                or not (rows.q025_mm < rows.median_mm).all() or not (rows.median_mm < rows.q975_mm).all()):
            raise ValueError("Changed point comparisons")
        for site in PLACES[:2]:
            np.testing.assert_allclose(rows.loc[rows.site == site, "median_mm"].item(),
                                       table["nodes"].loc[grid.names[site], case], rtol=1e-9)
    earlier = pd.read_csv(check.OUT / "nodes.csv.gz", converters={"latent_median_mm": float})
    np.testing.assert_allclose(table["nodes"]["omit"], earlier.latent_median_mm, rtol=1e-9)
    return results


def run(before, coastal, cache, budget):
    if sens.engine_sha256() != check.ENGINE:
        raise ValueError("Use the 5570b366 field implementation")
    west.run()
    grid = check.sampling_grid()
    sites, axes, rays = geometry(grid)
    records = []
    start = time.process_time()
    with tempfile.TemporaryDirectory() as scratch:
        for info, data, meta in inputs(Path(scratch)):
            if budget and time.process_time()-start >= budget:
                raise TimeoutError("CPU budget reached. Resume using this same checkpoint folder.")
            folder = {"omit": before, "coastal": coastal}.get(info["scenario"])
            packet = packet_identity(folder, info)
            identity = dict(**info, packet=packet, **recipe())
            result = sens.receipt(cache, identity, lambda: evaluate(
                info, data, meta, packet, folder, grid, sites, rays))
            if any(result[k] != v for k, v in info.items()):
                raise ValueError("Receipt contents differ from this survey")
            records.append(result)
    return assemble(grid, axes, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=BEFORE)
    parser.add_argument("--coastal", type=Path, help="Signed 329-site packet (required for fitting)")
    parser.add_argument("--cache", type=Path, default=ROOT / "results/andes/influence-checkpoints")
    parser.add_argument("--budget", type=float, help="Stop before another scenario after this many CPU seconds")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.coastal:
        files = run(args.before, args.coastal, args.cache, args.budget)
        for file, payload in files.items():
            path = args.output / file
            if args.verify:
                if path.read_bytes() != payload:
                    raise ValueError(f"Influence replay differs at {path}")
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(payload)
    elif not args.verify:
        parser.error("Use --verify or --coastal PACKET")
    result = verify(args.output)
    print(result[["scenario", "observations", "median_map_km3",
                  "regional_numerics_passed", "integration_passed"]].to_string(index=False))


if __name__ == "__main__":
    main()
