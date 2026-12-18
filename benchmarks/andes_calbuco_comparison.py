"""Calbuco public-policy sensitivity, PLAN.md. Contains data supplied by UKRI."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks import andes_calbuco as old
from benchmarks import andes_calbuco_primary as new
from benchmarks.andes_calbuco_sensitivity import effective_mode
from benchmarks.european_airfall import accept, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.wrapped_angular.calbuco_qualifiers import ENGINE, LOWER, UPPER, EXTRA
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks

SIGNS = set(LOWER) | set(UPPER) | set(EXTRA)
STEPS = {"signed": set(), "omit020": {"V-CAL020"}, "omit087": {"V-CAL087"}, "both": new.NONPRIMARY}
GROUPS = {"006": {"V-CAL006"}, "mixed": new.MIXED, "093": {"V-CAL093"}}
ARMS = ("old", *STEPS, "primary", "feed006", "omit006", "feedmixed", "omitmixed",
        "feed093", "omit093", "feed052", "omit032", "dust", "original112")


def scenarios():
    """Keep the original order even when changing survey membership."""
    previous = {r["id"]: r for r in old.localities()}
    revised = {r["id"]: r for r in new.review()}

    def table(*, restore=(), omit=(), overrides=None):
        rows = [previous[k] if k in restore else (overrides or {}).get(k, r)
                for k, r in revised.items() if k not in omit]
        return new.tables(rows)[new.FITTING]

    yield "old", old.INPUT.read_bytes()
    for name, drop in STEPS.items():
        yield name, table(restore=previous.keys() - SIGNS - drop)
    yield "primary", table()
    for suffix, ids in GROUPS.items():
        yield "feed" + suffix, table(restore=ids)
        yield "omit" + suffix, table(omit=ids)
    yield "feed052", table(restore={"V-CAL052"})
    yield "omit032", table(omit={"V-CAL032"})
    dust = {k: revised[k].copy() for k in new.DUST}
    for row in dust.values():
        accept(row, "upper_limit", "0.1", "Tentative cutoff in companion F.")
    yield "dust", table(overrides=dust)
    point = revised["V-CAL112"].copy()
    accept(point, "measurement", "10", "Estimate of original depth, D113.")
    yield "original112", table(overrides={point["id"]: point})


def sites():
    """Same union of sites in every contrast, in source order."""
    transform = make_laea_transform(*old.VENT)[0]
    return {r["id"]: transform.transform(float(r["longitude"]), float(r["latitude"]))
            for r in old.localities() if r["kind"] or r["id"] in EXTRA}


def run(name, payload):
    if engine_sha256() != ENGINE:
        raise ValueError("Use the engine in PLAN.md")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "arm.csv"
        path.write_bytes(payload)
        data, meta = audited_data(path)
    mode = effective_mode(data)
    deposit, _, _, detail = fit(data, old.VENT[1], continuation=mode)
    volume = integrate(deposit, data.xy, old.VENT[1])
    checks = numerical_checks(detail)
    xy = np.asarray(list(sites().values()))
    local = np.concatenate([np.exp(deposit.quantiles(part, [.5])[0]) for part in np.array_split(xy, 3)])
    return dict(arm=name, sha256=meta["input_sha256"], n=len(data.xy), mode=mode,
                fit_pass=checks["passed"], integral_pass=volume["passed"],
                max_refinement=max(volume["relative_refinement"]),
                max_ep=checks["max_ep_residual"], min_ess=checks["min_relative_ess"],
                evidence_range=checks["log_evidence_scramble_range"], median_km3=volume["volumes_km3"][1],
                edges_km=volume["annulus_edges_km"],
                rings_km3=[r[1] for r in volume["rules"][-1]["annulus_quartile_volumes_km3"]],
                local_cm=local.tolist())


def generate(folder, selected):
    folder.mkdir(parents=True, exist_ok=True)
    for name, payload in scenarios():
        if name in selected:
            result = run(name, payload)
            (folder / f"{name}.json").write_text(json.dumps(result, allow_nan=False))
            print(name, result["median_km3"], result["fit_pass"], result["integral_pass"], flush=True)


def summarize(folder):
    """Expose every result, including numerical failures, and the local shifts behind each contrast."""
    summaries, values = [], {key: {"evidence_id": key} for key in sites()}
    for name, payload in scenarios():
        row = json.loads((folder / f"{name}.json").read_bytes())
        if row["arm"] != name or row["sha256"] != sha256(payload).hexdigest():
            raise ValueError(f"Different scenario at {name}")
        edges = row.pop("edges_km")
        if edges[:4] != [0, 3, 30, 300] or not np.isclose(edges[4], 509.30897793315):
            raise ValueError("Check shared equal-area annuli")
        for label, v in zip(("0_3", "3_30", "30_300", "300_last", "beyond_last"), row.pop("rings_km3"), strict=True):
            row[f"km3_{label}"] = v
        for point, value in zip(values.values(), row.pop("local_cm"), strict=True):
            point[name] = value
        summaries.append(row)
    return {"sensitivity.csv": summaries, "medians-cm.csv": list(values.values())}


def verify(tables):
    summaries, values = tables["sensitivity.csv"], tables["medians-cm.csv"]
    if tuple(r["arm"] for r in summaries) != ARMS or [r["evidence_id"] for r in values] != list(sites()):
        raise ValueError("Incomplete Calbuco comparison")
    for row, (name, payload) in zip(summaries, scenarios(), strict=True):
        if (row["arm"] != name or row["sha256"] != sha256(payload).hexdigest()
                or int(row["n"]) != len(payload.splitlines()) - 1 or row["mode"] != "crosswind-polar"
                or (name == "primary" and payload != new.FITTING.read_bytes())):
            raise ValueError(f"Revisit identity of {name}")
        total = sum(float(v) for k, v in row.items() if k.startswith("km3_"))
        if not np.isclose(total, float(row["median_km3"]), rtol=1e-12, atol=0):
            raise ValueError(f"Annuli mismatch in {name}")
        local = np.asarray([float(r[name]) for r in values])
        if not np.all(np.isfinite(local) & (local > 0)):
            raise ValueError(f"Bad prediction at {name}")
        if str(row["fit_pass"]) != "True" or str(row["integral_pass"]) != "True":
            raise ValueError(f"Check numerics at {name}")


def matched(control, primary):
    """Use exact measured targets and site weights. Keep each edition's actual training samples."""
    from benchmarks.wrapped_angular.field_validation import checked_inputs, input_kinds
    results = []
    for path, folder in ((old.INPUT, control), (new.FITTING, primary)):
        raw, report, forecasts = checked_inputs({"file": path.name, "slug": old.SLUG}, path.parent, folder)
        if report["engine_sha256"] != ENGINE or report.get("numerical_backend") != "reference":
            raise ValueError("Use matched reference-engine refits")
        kinds = input_kinds(raw)
        records = dict(enumerate(read_csv(path), 2))
        selected = {}
        for row in forecasts:
            i = int(row["row_id"])
            if row["design"] != "geographic" or kinds[i] != ("point", False):
                continue
            key = tuple(records[i][k] for k in ("EvidenceID", "Lon", "Lat", "Thickness"))
            if key in selected or row["kind"] != "point":
                raise ValueError("Duplicate or misclassified geographic prediction")
            selected[key] = row
        if len(selected) != list(kinds.values()).count(("point", False)):
            raise ValueError("Missing measured forecasts")
        results.append(selected)
    a, b = results
    rows = []
    for k in sorted(a.keys() & b.keys()):
        out = {"evidence_id": k[0]}
        for name, forecast in (("old", a[k]), ("primary", b[k])):
            out[name + "_fold"] = forecast["fold"]
            out[name + "_loss"] = -float(forecast["log_score"])
            out[name + "_covered95"] = int(.025 <= float(forecast["cdf"]) <= .975)
        rows.append(out)
    return rows


def interval_deltas(control, primary):
    """Trace the changed distal minus geographic interval scores, including the two lost targets."""
    from benchmarks.wrapped_angular.field_validation import checked_inputs

    merged = {}
    for label, path, folder in (("old", old.INPUT, control), ("primary", new.FITTING, primary)):
        _, _, forecasts = checked_inputs({"file": path.name, "slug": old.SLUG}, path.parent, folder)
        records = dict(enumerate(read_csv(path), 2))
        scores = {}
        for row in forecasts:
            if row["design"] in ("distal", "geographic") and row["kind"] == "interval":
                r = records[int(row["row_id"])]
                key = tuple(r[k] for k in ("EvidenceID", "Lon", "Lat", "Lower_cm", "Upper_cm"))
                pair = scores.setdefault(key, {})
                if row["design"] in pair or r["Kind"] != "interval":
                    raise ValueError(f"Check paired rows for {key[0]}")
                pair[row["design"]] = row
        for key, pair in scores.items():
            if "distal" in pair:
                result = merged.setdefault(key, dict(evidence_id=key[0], old_block="", primary_block="",
                                                     old_delta="", primary_delta=""))
                result[label + "_block"] = pair["geographic"]["fold"]
                result[label + "_delta"] = (float(pair["geographic"]["log_score"])
                                            - float(pair["distal"]["log_score"]))
    return [merged[key] for key in sorted(merged)]


def precision(control, primary):
    """Exploratory simulation ranges for the two fixed posteriors at all five stopping budgets."""
    from benchmarks.wrapped_angular.calibration_ranks import quantile_ranks

    rows = []
    for name, path, folder in (("old", old.INPUT, control), ("primary", new.FITTING, primary)):
        report = json.loads((folder / "report.json").read_bytes())
        raw = (folder / "earth-integrals.json").read_bytes()
        if (report["input_sha256"] != sha256(path.read_bytes()).hexdigest()
                or report["artifacts_sha256"]["earth-integrals.json"] != sha256(raw).hexdigest()):
            raise ValueError("Check input and draw identities")
        joint = json.loads(raw)["joint_volume"]
        draws = np.sort(np.asarray(joint["final_draws_km3"]).ravel())
        for p, value in zip(joint["probabilities"], joint["quantiles_km3"], strict=True):
            i, j = quantile_ranks(len(draws), Fraction(str(p)), targets=6, budgets=5)
            if not (1 <= i < j <= len(draws) and np.isclose(np.quantile(draws, p), value)):
                raise ValueError("Check order statistics")
            rows.append(dict(edition=name, probability=p, draws=len(draws), estimate_km3=value,
                             low_rank=i, high_rank=j, low_km3=draws[i-1], high_km3=draws[j-1]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fit", type=Path, metavar="SCRATCH")
    action.add_argument("--summarize", type=Path, metavar="SCRATCH")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--matched", nargs=2, type=Path, metavar=("CONTROL", "PRIMARY"))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if args.fit:
        generate(args.fit, args.arms)
    elif args.verify:
        verify({p: read_csv(new.AUDIT / p) for p in ("sensitivity.csv", "medians-cm.csv")})
    else:
        if args.summarize:
            tables = summarize(args.summarize)
            verify(tables)
        else:
            tables = {"matched.csv": matched(*args.matched), "precision.csv": precision(*args.matched),
                      "intervals.csv": interval_deltas(*args.matched)}
        for filename, data in tables.items():
            (new.AUDIT / filename).write_bytes(csv_bytes(list(data[0]), data))
