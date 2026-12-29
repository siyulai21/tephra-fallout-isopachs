"""Run the frozen Las Manchas sensitivity in the reference engine at 8d94fc05.

--prepare checks the old engine, sources and input identities only.
--output DIR runs the study and saves each posterior before quadrature.
--resume reuses matching local receipts. --verify FILE checks compact results.
The bound sensitivity is an explicit noncatalogue calculation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from benchmarks import tajogaite_las_manchas as lm
from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.source_fixtures import archive_url
from src.Laea import make_laea_transform
from src.empirical_isopach.models.wrapped_angular import packet
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import RULES, integrate
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks
from src.empirical_isopach.visualization.deposit_field import open_field


ENGINE = "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"
BASE = ROOT / "eruptions/tajogaite-2021/results/wrapped-angular-covariance"
CONTROL = {
    "report.json": "b1412ad8d5ea61b4e046e5375051fe8c0662e433476397e35c15c87ed5e43e7e",
    "posterior.npz": "b8ae24bef100febcc9de6e018999ac505168af2768ab2f1a2a588cf417c81f73",
    "earth-integrals.json": "ed32a722786d23c0093154c07a67613d3fbecf29544abc882530bd251a18fee8",
}
PROTOCOL = "8390b2b540e5ccd86b62e11b8e8c05ae7cbbe9ceae74d1008c282a6f0185f88c"
DESIGN = "5eb24a8ec13cba57a59b48f6d7d77f9104da33291c9eb4391c6d3fe0ebcae212"
NAME = "wrapped-comparison.json"
CONTRASTS = (("section", "omit"), ("bound", "section"), ("section-omit-R13", "section"))


def encode(value):
    return (json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()


def put(path, content):
    partial = path.with_suffix(".part")
    partial.write_bytes(encode(content))
    partial.replace(path)


def check_digest(path, expected):
    if lm.digest(path.read_bytes()) != expected:
        raise ValueError(f"Digest changed for {path.name}")


def prepare(check_engine=True):
    # Links moved to releases and Git history. Recover the signed protocol bytes.
    document = (lm.DEST / "PROTOCOL.md").read_bytes()
    link = b"https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/tajogaite-2021-posterior.npz"
    original = b"../../../../eruptions/tajogaite-2021/results/wrapped-angular-covariance/posterior.npz"
    for name in ("earth-integrals.json", "report.json"):
        old_path = (BASE / name).relative_to(ROOT)
        archived = archive_url(old_path).encode("ascii")
        if document.count(archived) == 1:
            document = document.replace(archived, b"../../../../" + old_path.as_posix().encode("ascii"))
    if document.count(link) != 1 or lm.digest(document.replace(link, original)) != PROTOCOL:
        raise ValueError("Digest changed for PROTOCOL.md")
    check_digest(lm.DEST / "design.json", DESIGN)
    design = json.loads((lm.DEST / "design.json").read_bytes())
    tables = lm.scenario_tables()
    if list(design["scenarios"]) != list(lm.SCENARIOS) or design["scenarios"] != lm.identities(tables):
        raise ValueError("Scenario identity mismatch")
    if design["probes"] != list(lm.PROBES):
        raise ValueError("Probe selection mismatch")
    if check_engine:
        if engine_sha256() != ENGINE:
            raise ValueError("Use the original reference engine at 8d94fc05 for numerical replay")
        if tuple(RULES) != ((12, 72, .5), (20, 144, .25)):
            raise ValueError("Unexpected integral rules")
        lm.run()
    return design["scenarios"], tables


def probes(post):
    rows = {r["id"]: r for r in read_csv(lm.AUDIT / "localities.csv")}
    coords = [lm.LM, *((float(rows[k]["longitude"]), float(rows[k]["latitude"])) for k in lm.PROBES[1:])]
    forward = make_laea_transform(*lm.VENT)[0]
    xy = np.asarray([forward.transform(*p) for p in coords])
    q = np.exp(post.quantiles(xy, [.25, .5, .75]))
    if not np.isfinite(q).all() or np.min(q) <= 0 or np.any(np.diff(q, axis=0) < 0.):
        raise ArithmeticError("Invalid primary field quantiles")
    return dict(median_cm=dict(zip(lm.PROBES, q[1].tolist(), strict=True)), lm_quartiles_cm=q[:, 0].tolist())


def bands(rule, edges):
    levels = np.asarray(rule["annulus_quartile_volumes_km3"])[:, 1]
    indices = np.searchsorted((3., 30., 300.), edges[:-1], side="right")
    values = np.bincount(indices, weights=levels, minlength=4)
    if not np.isclose(sum(values), rule["volumes_km3"][1], rtol=1e-12, atol=0.):
        raise ValueError("Median volume mismatch")
    return values.tolist()


def summarize(volume):
    edges = np.asarray(volume["annulus_edges_km"])
    rules = volume["rules"]
    if (volume["probabilities"] != [.25, .5, .75] or not {3., 30., 300.}.issubset(edges)
            or tuple((r["radial_order"], r["bearings"], r["phase"]) for r in rules) != tuple(RULES)
            or volume["volumes_km3"] != rules[-1]["volumes_km3"]):
        raise ValueError("Integral definition differs from the protocol")
    return dict(coarse_km3=rules[0]["volumes_km3"], final_km3=volume["volumes_km3"],
                median_rings_km3=bands(rules[-1], edges), relative_refinement=volume["relative_refinement"],
                integration_passed=volume["passed"])


def diagnostics(detail):
    checks = numerical_checks(detail)
    return {**{k: float(v) for k, v in checks.items() if k != "passed"}, "passed": bool(checks["passed"])}


def reference(meta):
    for name, digest in CONTROL.items():
        check_digest(BASE / name, digest)
    field, verified = open_field(BASE, meta)
    report = json.loads((BASE / "report.json").read_bytes())
    if (report["engine_sha256"] != ENGINE or verified["posterior.npz"] != CONTROL["posterior.npz"]
            or report["artifacts_sha256"]["earth-integrals.json"] != CONTROL["earth-integrals.json"]):
        raise ValueError("Published control identity differs")
    return field.deposit, diagnostics(report["fit"]), json.loads((BASE / "earth-integrals.json").read_bytes())


def new_fit(name, data, geometry):
    """Use the standard all-site likelihood except at the one deliberately censored LM."""
    if name == "bound":
        if (data.censored.sum() != 1 or data.lower_censored.sum() != 1 or data.interval.any()
                or data.row_ids[data.lower_censored].tolist() != [284]
                or not np.isclose(data.log_value[data.lower_censored].item(), np.log(100.))):
            raise ValueError("The LM-only bound design changed")
        # fit() requires the catalogue's point policy. Here we explicitly
        # study one native one-sided event under otherwise identical settings.
        posterior = Posterior.fit(data, lm.VENT[1], power=12, covariance="wrapped", continuation=geometry)
        regional = RegionalField.from_fit(posterior)
        return Deposit(regional, None, regional.coherent()), diagnostics(posterior.detail)
    if name not in {"section", "section-omit-R13"} or data.censored.any():
        raise ValueError("Expected ordinary measurement rows")
    post, _, _, detail = fit(data, lm.VENT[1], continuation=geometry.mode)
    return post, diagnostics(detail)


def scenario(name, identity, payload, folder, resume):
    data, meta, geometry = lm.load_table(payload)
    if (meta["input_sha256"] != identity["fit_sha256"] or geometry.mode != identity["mode"]
            or packet.protocol(geometry.mode) != identity["protocol"]):
        raise ValueError("Effective continuation or input mismatch")
    key = dict(name=name, engine_sha256=ENGINE, protocol_sha256=PROTOCOL, design_sha256=DESIGN, input=identity)
    path = folder / f"{name}.npz"
    receipt = folder / f"{name}.json"
    integral = folder / f"{name}-integral.json"
    saved = None
    if name == "omit":
        post, checks, volume = reference(meta)
        posterior_sha = CONTROL["posterior.npz"]
    else:
        volume = None
        if resume and receipt.exists():
            saved = json.loads(receipt.read_bytes())
            if saved["key"] != key:
                raise ValueError(f"Checkpoint identity mismatch at {name}")
            posterior_sha, checks = saved["posterior_sha256"], saved["numerics"]
            check_digest(path, posterior_sha)
            post = packet.read(path, meta)
            if "integral_sha256" in saved:
                check_digest(integral, saved["integral_sha256"])
                volume = json.loads(integral.read_bytes())
        else:
            if receipt.exists() or path.exists() or integral.exists():
                raise ValueError(f"Review earlier checkpoint at {name} or use a new output directory")
            post, checks = new_fit(name, data, geometry)
            packet.write(path, post, meta)
            posterior_sha = lm.digest(path.read_bytes())
            saved = dict(key=key, posterior_sha256=posterior_sha, numerics=checks)
            put(receipt, saved)
    if (post.regional.continuation.mode != geometry.mode or post.regional.covariance != "wrapped"
            or post.source is not None):
        raise ValueError("Unexpected regional posterior")
    if not checks["passed"]:
        raise ArithmeticError(f"Review regional numerics at {name}")
    if volume is None:
        print("integrating", flush=True)
        volume = integrate(post, data.xy, lm.VENT[1])
        put(integral, volume)
        put(receipt, {**saved, "integral_sha256": lm.digest(integral.read_bytes())})
    if not volume["passed"]:
        raise ArithmeticError(f"Review Earth integration at {name}")
    return dict(input=identity, posterior_sha256=posterior_sha, numerics=checks,
                **summarize(volume), **probes(post))


def contrasts(rows):
    out = {}
    for target, baseline in CONTRASTS:
        a, b = rows[target], rows[baseline]
        changes = {k: float(np.log(a["median_cm"][k]/b["median_cm"][k])) for k in lm.PROBES}
        maximum = max(changes, key=lambda k: abs(changes[k]))
        out[f"{target}_vs_{baseline}"] = dict(
            lm_ratio=a["median_cm"]["LM"]/b["median_cm"]["LM"],
            largest_abs_log_change_site=maximum, signed_log_change=changes[maximum],
            delta_median_km3=a["final_km3"][1]-b["final_km3"][1],
            median_map_ratio=a["final_km3"][1]/b["final_km3"][1],
            delta_rings_km3=np.subtract(a["median_rings_km3"], b["median_rings_km3"]).tolist())
    return out


def package(rows):
    return dict(engine_sha256=ENGINE, protocol_sha256=PROTOCOL, design_sha256=DESIGN, control=CONTROL,
                primary_quartiles=[.25, .5, .75], ring_breaks_laea_km=[3., 30., 300.],
                scenarios=rows, contrasts=contrasts(rows), omitted_median_ratio=rows["omit"]["median_cm"]["LM"]/100.)


def verify(path):
    expected, _ = prepare(check_engine=False)
    result = json.loads(path.read_bytes())
    rows = result["scenarios"]
    if list(rows) != list(expected) or rows["omit"]["posterior_sha256"] != CONTROL["posterior.npz"]:
        raise ValueError("Missing or unexpected scenario")
    for name, row in rows.items():
        if (row["input"] != expected[name] or len(row["posterior_sha256"]) != 64
                or list(row["median_cm"]) != list(lm.PROBES)
                or row["median_cm"]["LM"] != row["lm_quartiles_cm"][1]):
            raise ValueError(f"Case or location mismatch for {name}")
        for k in ("coarse_km3", "final_km3", "lm_quartiles_cm"):
            q = row[k]
            if not len(q) == 3 or q != sorted(q) or min(q) <= 0:
                raise ValueError(f"Invalid quantile order in {name}")
        rings = row["median_rings_km3"]
        relative = np.abs(np.subtract(row["final_km3"], row["coarse_km3"]))/row["final_km3"]
        n = row["numerics"]
        if (len(rings) != 4 or min(rings) < 0. or min(row["median_cm"].values()) <= 0.
                or not np.isclose(sum(rings), row["final_km3"][1], rtol=1e-12, atol=0.)
                or not np.allclose(relative, row["relative_refinement"], rtol=1e-12, atol=1e-15)
                or max(relative) >= .01 or not row["integration_passed"] or not n["passed"]
                or n["max_ep_residual"] >= 3e-6 or n["screen_retained"] < .99998
                or n["min_relative_ess"] < .1 or n["log_evidence_scramble_range"] >= .1):
            raise ValueError(f"Numerical criteria failed in {name}")
    if encode(package(rows)) != path.read_bytes():
        raise ValueError("Comparison rows or frozen identities differ")
    return rows


def run(folder, resume=False):
    expected, tables = prepare()
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, identity in expected.items():
        t = time.process_time()
        print(name, identity["fit_sha256"], flush=True)
        rows[name] = scenario(name, identity, tables[name][1], folder, resume)
        put(folder / "progress.json", rows)
        print(f"numerics passed, CPU seconds {time.process_time()-t:.1f}", flush=True)
    put(folder / NAME, package(rows))
    verify(folder / NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--output", type=Path)
    g.add_argument("--verify", type=Path)
    g.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        print("Verified reference engine, sources and protocol")
    elif args.verify:
        verify(args.verify)
        print("Verified comparison identities, arithmetic and checks")
    else:
        run(args.output, args.resume)
