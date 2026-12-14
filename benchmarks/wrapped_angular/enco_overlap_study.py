"""All-label variation, rare-event transfer and normalized first-moment comparison."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import scipy

from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, NORMALIZED_TRANSPORT
from .enco_filters import STUDIES
from .enco_overlap import TOL, Weights, derivative_bracket, variation, transfer
from .enco_overlap_check import controls
from .enco_overlap_data import (
    DISK, SURVEYS, GROUPS, SHAPES, SLUG, POINT, LOW64, HIGH64, LOW256, HIGH256, REF,
    discrepancy, evaluate,
)
from .enco_tail import cases


HISTORY = {
    "enco-overlap/design.md": "bd9998a1f15c9e51e157355efa1912e3f179cd5f44f7ba30efbf84113d747d53",
    "enco-tail/normalization.json": "6758519b787ed971fa2e113ba9638a93375e9112b92f81181349c2c35ecbd6aa",
    "enco-tail/posterior-tails.csv": "611b84f95a37fb33f74b961af75199da218dbc428665a3d16a1abb3b66f87322",
    "enco-interpolation/decisions.csv": "fa19377d6f0ea9a7c4e2aba9f049fdaff97f90cb2cd1d16e75e141bc2b0e465e",
    "enco-interpolation/expectations.csv": "37d2931b72913945329e661b41a8b4b14fc9033a039e4fc1109f05566449b335",
    "enco-huilo/populations.csv": "6ad30242603b9b91d34e4f6ceb84c078e47fd7b588af6cfc14440a1f0b92335f",
    "enco-huilo/checks.csv": "8eb1cfd331e5da4b36adc87daa8819c223c2dfe12852216ecdcee21dc7546857",
    "enco-convex-events/decisions.csv": "bf8a5458c996a0021c171c4f2cf1741b3469e42cc7c7213d344af6e532cd5d82",
    "enco-sector-sums/probabilities.csv": "c1da003bb949f7a0354e65e3dbf17d7f1fea4588e1165ac179356f69f6918bc5",
}
LEVELS = (100., 1.e4, 1.e6, 1083210579581.27)


def signature():
    """Pin every historical comparison and the numerical implementation actually imported."""
    root = Path(__file__).resolve().parents[2]
    paths = []
    for key, digest in HISTORY.items():
        path = STUDIES/key
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Historical source changed at {key}")
        paths.append(path)
    paths.extend(Path(import_module("benchmarks.wrapped_angular."+mod).__file__) for mod in (
        "enco_overlap", "enco_overlap_check", "enco_overlap_data", "enco_overlap_study",
        "enco_tail", "enco_filters", "enco_convex", "enco_huilo", "enco_huilo_study",
        "enco_censored", "enco_tilt", "enco_envelope", "enco_interpolation", "enco_rearrangement_study",
        "partial_exposure", "calibration_events", "calibration_receipts",
    ))
    paths.extend(Path(import_module("src.empirical_isopach."+mod).__file__) for mod in (
        "models.wrapped_angular.geometry", "models.wrapped_angular.regional", "models.wrapped_angular.packet",
        "models.wrapped_angular.field", "core.earth", "core.likelihood", "core.audit", "core.observations",
    ))
    files = [dict(path=path.resolve().relative_to(root).as_posix(), sha256=sha256(path.read_bytes()).hexdigest())
             for path in paths]
    versions = dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    digest = sha256(json.dumps([files, versions], sort_keys=True).encode("utf-8")).hexdigest()
    return files, dict(**versions, implementation=digest)


def fingerprint(record, version):
    code = sha256(version["implementation"].encode("ascii"))
    folder = record["folder"]
    for f in (record["path"], folder/"report.json", folder/"posterior.npz", folder/"earth-integrals.json"):
        code.update(sha256(f.read_bytes()).digest())
    return code.hexdigest()


def checkpoint(path, record, version, resume):
    """Allow survey-level restart only with an unchanged code, control and data inventory."""
    digest = fingerprint(record, version)
    note = path.with_suffix(".sha256")
    if path.exists() or note.exists():
        if (not resume or not path.exists() or not note.exists()
                or sha256(path.read_bytes()).hexdigest() != note.read_text().strip()):
            raise ValueError("Checkpoint absent, unverified or already present without --resume")
    else:
        logs, shifts, top, head, checks = evaluate(record)
        if signature()[1] != version or digest != fingerprint(record, version):
            raise ValueError("A pinned source changed during the numerical work")
        head.update(version, checkpoint=digest)
        info = json.dumps([head, checks], allow_nan=False, default=lambda x: x.item())
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, logs=logs, shifts=shifts, top=top, info=info)
        tmp.replace(path)
        note.write_text(sha256(path.read_bytes()).hexdigest()+"\n")
    with np.load(path, allow_pickle=False) as f:
        head, rows = json.loads(f["info"].item())
        logs, shifts, top = f["logs"], f["shifts"], f["top"]
    slug = record["slug"]
    if (head["slug"] != slug or head["checkpoint"] != digest or len(rows) != GROUPS
            or logs.shape != (2, GROUPS, SHAPES, 6) or shifts.shape != (GROUPS, SHAPES)
            or top.shape != shifts.shape or not np.isfinite(logs).all() or not np.isfinite(shifts).all()
            or np.any(shifts < 0.) or (slug in DISK and not np.isfinite(top).all())):
        raise ValueError("Invalid or stale survey block")
    return logs, shifts.ravel(), top, head, rows


def frozen(slug):
    """Return directed source ceilings and any independently established target floors."""
    digest, packet = SURVEYS[slug][:2]
    if slug == SLUG:
        table = pd.read_csv(STUDIES/"enco-interpolation/decisions.csv")
        a = table[(table.slug == slug) & (table["mode"] == NORMALIZED_TRANSPORT)]
        b = table[(table.slug == slug) & (table["mode"] == CROSSWIND_POLAR)]
        sector = pd.read_csv(STUDIES/"enco-sector-sums/probabilities.csv")
        s = sector[(sector.slug == slug) & (sector["mode"] == CROSSWIND_POLAR)]
        if (set(a.input_sha256) != {digest} or set(b.input_sha256) != {digest}
                or set(s.input_sha256) != {digest} or set(s.components) != {GROUPS*SHAPES}):
            raise ValueError("Original or normalized reference uses a different survey")
        np.testing.assert_array_equal(b.threshold_km3, LEVELS)
        np.testing.assert_array_equal(s.threshold_km3, LEVELS[:2])
        discrepancy(b.lower.iloc[:2].to_numpy(), s.previous.to_numpy())
        ceiling = a.upper.to_numpy()
        floor = np.r_[s.updated.to_numpy(), b.lower.iloc[2:].to_numpy()]
    else:
        table = pd.read_csv(STUDIES/"enco-convex-events/decisions.csv")
        a = table[(table.slug == slug) & (table.population == "full")]
        if set(a.input_sha256) != {digest} or set(a.posterior_sha256) != {packet}:
            raise ValueError("Original convex-order decisions use a different posterior")
        ceiling = a.best.to_numpy()
        floor = np.zeros(len(ceiling))
    np.testing.assert_array_equal(a.threshold_km3, LEVELS)
    if np.any(np.diff(ceiling) > 0.) or np.any(np.diff(floor) > 0.):
        raise ValueError("Nonmonotone historical bounds")
    return ceiling, floor


def historical(slug, step, evidence, tv):
    """Compare with the preceding point identity or original event likelihood."""
    if slug == SLUG:
        ref = json.loads((STUDIES/"enco-tail/normalization.json").read_text())
        expected = np.array([ref["log_evidence_ratio"], ref["total_variation"]])
        return discrepancy(np.array([evidence["log_ratio_low"], tv["label_high"]]), expected)
    old = pd.read_csv(STUDIES/"enco-huilo/populations.csv")
    ref = old[(old.slug == slug) & (old.population == "full")].iloc[0]
    if ref.components != GROUPS*SHAPES or ref.input_sha256 != SURVEYS[slug][0]:
        raise ValueError("Historical likelihood is not for the full matching survey")
    suffix = "64" if step == 64 else ""
    expected = np.array([ref["log_evidence_lower"+suffix], ref.log_evidence_order128,
                         ref["log_evidence_upper"+suffix]])
    actual = np.array([evidence["p_log_event_"+code] for code in ("low", "order128", "high")])
    return discrepancy(expected, actual)


def ratios(logs, left, right):
    totals = logsumexp(logs, axis=(1, 2))
    rows = {}
    for tag, block in zip(("p", "q"), totals, strict=True):
        rows[tag+"_log_point_weight"] = block[POINT]
        for code, k in zip(("low", "high", "order128"), (left, right, REF), strict=True):
            rows[tag+"_log_event_"+code] = block[k]-block[POINT]
    rows["log_ratio_low"] = totals[1, left]-totals[0, right]
    rows["log_ratio_high"] = totals[1, right]-totals[0, left]
    rows["log_ratio_order128"] = totals[1, REF]-totals[0, REF]
    if not rows["log_ratio_low"]-TOL <= rows["log_ratio_order128"] <= rows["log_ratio_high"]+TOL:
        raise ArithmeticError("Order-128 likelihood outside numerical bracket")
    return rows


def first_moment(slug, top, q, tags, area):
    log_upper = logsumexp(top)-q.log_evidence_low
    if slug == SLUG:
        df = pd.read_csv(STUDIES/"enco-interpolation/expectations.csv")
        ref = df[(df.slug == slug) & (df["mode"] == NORMALIZED_TRANSPORT)
                 & (df.vertices == 2112) & (df.steps == 4) & (df.strips == 64)].iloc[0]
        discrepancy(np.log(ref.upper_km3), log_upper)
        discrepancy(ref.area_km2/area, 1.)
        old, lower = ref.upper_km3, np.nan
    else:
        df = pd.read_csv(STUDIES/"enco-huilo/populations.csv")
        ref = df[(df.slug == slug) & (df.population == "full")].iloc[0]
        lower, old = ref.lower_km3, np.nan
    if ref.components != GROUPS*SHAPES or ref.input_sha256 != SURVEYS[slug][0]:
        raise ValueError("Different historical first-moment population")
    return dict(**tags, q_log_numerator_upper=logsumexp(top), q_log_evidence_low=q.log_evidence_low,
                q_upper_km3=np.exp(log_upper), old_q_upper_km3=old, old_p_lower_km3=lower)


def event_bounds(slug, tags, source, target, shifts, tv):
    ceilings, floors = frozen(slug)
    tests, multipliers = [], []
    for t, r, low in zip(LEVELS, ceilings, floors, strict=True):
        result, details = transfer(source, target, shifts, r, tv["state_high"])
        z = result["best"]
        if low > z+TOL or low-r > tv["state_high"]+TOL:
            raise ArithmeticError("Transferred limit contradicts an existing lower bound")
        if abs(z-.025) <= TOL or (low > 0. and abs(low-.025) <= TOL):
            raise ArithmeticError("Quantile decision inside numerical sensitivity margin")
        decision = "above" if low > .025 else "at most" if z < .025 else "unresolved"
        route = dict(**tags, threshold_km3=t, direction="q_to_p" if slug == SLUG else "p_to_q")
        tests.append(dict(**route, **result, old_target_lower=low, volume_tv_lower=max(0., low-r),
                          percentile_975=decision))
        multipliers.extend(dict(**route, **x) for x in details)
    return tests, multipliers


def summarize(logs, shifts, top, head, rows):
    slug = head["slug"]
    records = dict(surveys=[head], groups=rows, variation=[], transfers=[], multipliers=[], means=[], derivatives=[])
    cases = ((0, POINT, POINT),) if slug == SLUG else ((64, LOW64, HIGH64), (256, LOW256, HIGH256))
    for step, left, right in cases:
        tags = dict(slug=slug, subdivisions=step)
        p, q = [Weights.from_logs(x[:, :, left].ravel(), x[:, :, right].ravel()) for x in logs]
        result = variation(p, q, shifts, point=slug == SLUG)
        ratio = ratios(logs, left, right)
        delta = historical(slug, step, ratio, result)
        records["variation"].append(dict(**tags, **ratio, **result, historical_error=delta))
        if slug == SLUG:
            former = (0., 1.)
            for steps in (32, 128):
                lo, hi = derivative_bracket(p.low, q.low, shifts, steps)
                if (lo > result["state_low"]+TOL or hi < result["state_high"]-TOL
                        or lo < former[0]-TOL or hi > former[1]+TOL):
                    raise ArithmeticError("Failed independent derivative integral")
                records["derivatives"].append(dict(slug=slug, steps=steps, lower=lo, upper=hi))
                former = lo, hi
        source, target = (q, p) if slug == SLUG else (p, q)
        tests, candidates = event_bounds(slug, tags, source, target, shifts, result)
        records["transfers"].extend(tests)
        records["multipliers"].extend(candidates)
        if slug in DISK:
            records["means"].append(first_moment(slug, top, q, tags, head["area_km2"]))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    start = process_time()
    files, version = signature()
    collection = dict(sources=files, **controls())
    print("Manufactured controls passed", flush=True)
    records = cases(args.root)
    for slug in SURVEYS:
        frozen(slug)
        block = args.output/"blocks"/f"{slug}.npz"
        values = checkpoint(block, records[slug], version, args.resume)
        for key, rows in summarize(*values).items():
            collection.setdefault(key, []).extend(rows)
        print(slug, "complete", flush=True)
    if signature()[1] != version:
        raise ArithmeticError("Implementation changed during comparison")
    for key, rows in collection.items():
        pd.DataFrame(rows).to_csv(args.output/f"{key}.csv", index=False)
    print("CPU s", process_time()-start)


if __name__ == "__main__":
    main()
