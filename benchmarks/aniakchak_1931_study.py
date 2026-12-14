"""Execute or verify the prespecified Aniakchak T1 sensitivity study.

Run only after the pre-fit protocol is frozen. Write each run atomically, with
an input, program and engine identity. The evidence builder does no fitting.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from benchmarks.aniakchak_1931_geodesy import AUDIT, table
from benchmarks.european_airfall import ROOT, read_csv, json_bytes
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.numerics import BACKENDS, REFERENCE, current_backend, using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol, read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256, numerical_checks

ANNULI = ("inner", "middle", "outer")
RULES = ((8, 48, .50), (12, 96, .25), (18, 144, .50), (24, 192, .25))
MANIFEST = AUDIT/"prefit.sha256"


def verify_prefit():
    """Require the frozen design, source ledger, numerical runner and primary data."""
    paths = set()
    for record in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, name = record.split("  ", 1)
        path = (ROOT/name).resolve()
        if path in paths or not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Unexpected pre-fit input at {name}")
        paths.add(path)
    required = {Path(__file__).resolve(), AUDIT/"PROTOCOL.md", AUDIT/"plan.csv",
                AUDIT/"localities.csv", AUDIT/"sensitivity.csv", AUDIT/"validation-masks.csv",
                AUDIT/"vent.json", AUDIT/"T1.csv", AUDIT/"provenance.json"}
    if not required.issubset(paths):
        raise ValueError("Incomplete pre-fit design")
    return digest(MANIFEST)


def signed_angle(new, old):
    return (new-old+180.) % 360.-180.


def forecast(deposit, xy):
    parts = [deposit.quantiles(xy[i:i+96], [.25, .50, .75], prior_seed=81119)
             for i in range(0, len(xy), 96)]
    cm = np.exp(np.hstack(parts))
    if not np.isfinite(cm).all() or np.any(cm <= 0.) or np.any(np.diff(cm, axis=0) < 0.):
        raise ArithmeticError("Unusable field quantiles")
    return cm


def moments(deposit, model_vent, center, rule):
    """Pointwise median thickness times physical area in a specified equal-area chart."""
    domain = EarthDomain.wgs84(center[1])
    scale = domain.axis_scale
    forward, _, _ = make_laea_transform(*model_vent)
    _, reverse, _ = make_laea_transform(*center)
    edges = [0., 1., 1.5, 3., 10., domain.rho_max]
    n, count, phase = rule
    sums = np.zeros((3, 5))
    for i, (xy, areas) in enumerate(earth_cells(domain, edges, n, count, 8., phase)):
        if i not in (0, 2, 3):
            continue
        if not np.isclose(areas.sum(), np.pi*(edges[i+1]**2-edges[i]**2), rtol=1e-9):
            raise ArithmeticError("Annulus area mismatch")
        theta = np.arctan2(xy[:, 0]/scale, xy[:, 1]*scale)
        points = xy
        if not np.array_equal(center, model_vent):
            lon, lat = reverse.transform(*xy.T)
            points = np.column_stack(forward.transform(lon, lat))
        mass = forecast(deposit, points)[1] * areas * 1.e-5
        layer = np.array([np.ones_like(theta), np.cos(theta), np.sin(theta),
                          np.cos(2*theta), np.sin(2*theta)]) @ mass
        if i == 0:
            sums[0] += layer
        else:
            sums[1] += layer
            if i == 3:
                sums[2] += layer
    if np.any(sums[:, 0] <= 0.):
        raise ArithmeticError("Unresolved annulus")
    sums[:, 1:] /= sums[:, :1]
    return sums


def axis_contrast(m):
    r1, r2 = float(np.hypot(*m[1:3])), float(np.hypot(*m[3:5]))
    bearing = float(np.degrees(np.arctan2(m[2], m[1])) % 360.)
    # Refuse a single directional summary for weak or predominantly axial fields.
    active = r1 >= .15 and r1 > r2
    return dict(km3=float(m[0]), first=r1, second=r2, mean_deg=bearing if active else None)


def assess(deposit, model_vent, center):
    coarse = moments(deposit, model_vent, center, RULES[0])
    for rule in RULES[1:]:
        fine = moments(deposit, model_vent, center, rule)
        dv = float(np.max(np.abs(coarse[:, 0]/fine[:, 0]-1)))
        dm = float(np.max(np.abs(coarse[1:, 1:]-fine[1:, 1:])))
        if dv <= .01 and dm <= .002:
            break
        coarse = fine
    passed = bool(dv <= .01 and dm <= .002)
    result = dict(passed=passed, max_volume_change=dv, max_moment_change=dm,
                  radial_order=rule[0], bearings=rule[1], inner_km3=float(fine[0, 0]))
    for title, m in zip(ANNULI[1:], fine[1:], strict=True):
        result.update({title+"_"+k: v for k, v in axis_contrast(m).items()})
    return result


def principal_packet(folder, meta, identity):
    report = json.loads((folder/"report.json").read_bytes())
    for key in ("input_sha256", "numerical_backend", "engine_sha256", "protocol"):
        if report.get(key, REFERENCE if key == "numerical_backend" else None) != identity[key]:
            raise ValueError(f"Released primary packet differs at {key}")
    for name in ("earth-integrals.json", "posterior.npz"):
        if digest(folder/name) != report["artifacts_sha256"][name]:
            raise ValueError(f"Damaged primary packet file {name}")
    deposit = read(folder/"posterior.npz", meta)
    if deposit.numerical_backend != identity["numerical_backend"]:
        raise ValueError("Released fit uses a different posterior solver")
    volume = json.loads((folder/"earth-integrals.json").read_bytes())
    return deposit, report["fit"], volume


def run_model(data, meta, identity, baseline, packet=None):
    vent = tuple(meta["vent_lonlat"])
    if packet is not None:
        if identity["run"] != "principal":
            raise ValueError("Packet may only replace the primary fit")
        deposit, diagnostics, volume = principal_packet(packet, meta, identity)
    else:
        deposit, _, _, diagnostics = fit(data, vent[1], continuation=identity["mode"])
        volume = integrate(deposit, data.xy, vent[1])
    if diagnostics["training_rows"] != data.row_ids.tolist():
        raise ValueError("Model excluded or reordered rows")
    if deposit.regional.continuation.mode != identity["mode"]:
        raise ValueError("Model continuation changed")
    q25, median, q75 = (float(v) for v in volume["volumes_km3"])
    regional = numerical_checks(diagnostics)
    fixed = assess(deposit, vent, baseline)
    own = fixed if np.array_equal(vent, baseline) else assess(deposit, vent, vent)
    summary = dict(q25_map_km3=q25, median_map_km3=median, q75_map_km3=q75,
                   regional_passed=bool(regional["passed"]), integration_passed=bool(volume["passed"]),
                   refinement=float(max(volume["relative_refinement"])),
                   screen_retained=float(regional["screen_retained"]),
                   min_relative_ess=float(regional["min_relative_ess"]),
                   max_ep_residual=float(regional["max_ep_residual"]),
                   correction_range=float(regional["log_evidence_scramble_range"]),
                   **{"fixed_"+k: v for k, v in fixed.items()}, **{"own_"+k: v for k, v in own.items()})
    # All summaries here are at the fixed locations of the primary register.
    sentinels = [r for r in read_csv(AUDIT/"localities.csv") if r["longitude"]]
    transform = make_laea_transform(*vent)[0]
    points = np.array([transform.transform(float(r["longitude"]), float(r["latitude"])) for r in sentinels])
    y = forecast(deposit, points)
    positions = [dict(run=identity["run"], id=r["id"], primary_target=r["kind"] or r["reading"],
                      q25_cm=float(a), median_cm=float(b), q75_cm=float(c))
                 for r, (a, b, c) in zip(sentinels, y.T, strict=True)]
    return dict(summary=summary, probes=positions)


def checked(path, identity):
    item = json.loads(path.read_bytes())
    payload = item["payload"]
    if item["identity"] != identity or item["payload_sha256"] != sha256(json_bytes(payload)).hexdigest():
        raise ValueError(f"Unknown checkpoint {path}")
    s = payload["summary"]
    if not 0. < s["q25_map_km3"] <= s["median_map_km3"] <= s["q75_map_km3"]:
        raise ValueError("Invalid ordered volumes")
    probes = payload["probes"]
    expected = [r["id"] for r in read_csv(AUDIT/"localities.csv") if r["longitude"]]
    if len(expected) != 102 or [r["id"] for r in probes] != expected:
        raise ValueError("Incomplete probes")
    if not all(r["run"] == identity["run"] and 0 < r["q25_cm"] <= r["median_cm"] <= r["q75_cm"]
               for r in probes):
        raise ValueError("Invalid probes")
    for basis in ("fixed_", "own_"):
        for ring in ("middle_", "outer_"):
            for order in ("first", "second"):
                if not 0. <= s[basis+ring+order] <= 1. + 1.e-12:
                    raise ValueError("Invalid moment")
    return payload


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def contrast(summaries):
    def passed(item):
        return all(item[key] for key in ("regional_passed", "integration_passed", "fixed_passed", "own_passed"))

    for name, row in summaries.items():
        # The fixed-geometry comparison and the control isolate the origin and mode.
        reference = ["principal"] + (["principal-polar"] if name == "gvp" and "principal-polar" in summaries else [])
        for ref in reference:
            if ref not in summaries or ref == name:
                continue
            base = summaries[ref]
            comp = dict(run=name, reference=ref, ratio=row["median_map_km3"]/base["median_map_km3"],
                        both_passed=passed(base) and passed(row))
            for basis in ("fixed_", "own_"):
                for ring in ("middle_", "outer_"):
                    key = basis+ring+"mean_deg"
                    comp[basis+ring+"shift_deg"] = (signed_angle(row[key], base[key])
                                                      if None not in (row[key], base[key]) else None)
            yield comp


def study(inputs, output, selected, packet=None, verify=False):
    manifest_sha256 = verify_prefit()
    plans = read_csv(AUDIT/"plan.csv")
    variants = {r["scenario"]: r for r in read_csv(AUDIT/"sensitivity.csv")}
    origin = tuple(json.loads((AUDIT/"vent.json").read_bytes())["accepted_lonlat"])
    if not selected or set(selected)-{r["run"] for r in plans}:
        raise ValueError("Choose known runs")
    fingerprint = dict(engine_sha256=engine_sha256(), numerical_backend=current_backend().name,
                       prefit_sha256=manifest_sha256,
                       program_sha256=digest(__file__), plan_sha256=digest(AUDIT/"plan.csv"),
                       register_sha256=digest(AUDIT/"localities.csv"), vent_sha256=digest(AUDIT/"vent.json"))
    summaries, probes = {}, []
    for plan in plans:
        name = plan["run"]
        if name not in selected:
            continue
        path = inputs/(plan["input"]+"-fitting.csv")
        source = inputs/(plan["input"]+"-reported.csv")
        signature = plan["fitting_sha256"]
        variant = variants[plan["input"]]
        if (digest(source) != variant["reported_sha256"] or variant["fitting_sha256"] != signature
                or digest(path) != signature or fitting_bytes(source) != path.read_bytes()):
            raise ValueError(f"Changed data for {name}")
        data, meta = audited_data(path)
        mode = effective_mode(data.xy, meta["vent_lonlat"][1], plan["requested"])
        if mode != plan["mode"] or meta["input_sha256"] != signature:
            raise ValueError("Changed pre-fit design")
        packet_hash = digest(packet/"report.json") if name == "principal" and packet is not None else ""
        identity = dict(run=name, mode=mode, protocol=protocol(mode), input_sha256=signature,
                        principal_report_sha256=packet_hash, **fingerprint)
        checkpoint = output/"checkpoints"/(name+"-"+sha256(json_bytes(identity)).hexdigest()+".json")
        if not checkpoint.exists() and not verify:
            payload = run_model(data, meta, identity, origin, packet if name == "principal" else None)
            atomic(checkpoint, json_bytes(dict(identity=identity, payload=payload,
                                               payload_sha256=sha256(json_bytes(payload)).hexdigest())))
        result = checked(checkpoint, identity)
        summaries[name] = dict(**identity, **result["summary"])
        probes.extend(result["probes"])
        s = result["summary"]
        flags = [k for k, v in s.items() if k.endswith("passed") and not v]
        print(name, f"{s['median_map_km3']:.6g} km³", "failed "+", ".join(flags) if flags else "passed", flush=True)
    return summaries, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Directory generated with --sensitivity-dir")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--principal-packet", type=Path, help="Optional, same engine and backend required")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default=REFERENCE)
    parser.add_argument("--verify", action="store_true", help="Check identities, checkpoints and exported bytes. Never fit.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", help="Specific runs, checkpoint only")
    group.add_argument("--tier", choices=("first", "all"), default="first")
    args = parser.parse_args()
    selected = args.only or [r["run"] for r in read_csv(AUDIT/"plan.csv")
                             if r["priority"] != "second" or args.tier == "all"]
    with using_numerics(args.backend):
        summaries, probes = study(args.inputs, args.output, selected, args.principal_packet, args.verify)
    if not args.only:
        for label, rows in (("volumes", summaries.values()), ("positions", probes), ("changes", contrast(summaries))):
            path = args.output/f"{args.tier}-{label}.csv"
            data = table(rows)
            if args.verify:
                if path.read_bytes() != data:
                    raise ValueError(f"Changed signed result at {path}")
            else:
                atomic(path, data)


if __name__ == "__main__":
    main()
