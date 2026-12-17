"""Change only the nominated Mazama minima and query the original 304 sites."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks import mazama_window as window
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import packet
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks

PLAN = "11e0126f2bc3df6e97eea749f8c7d01b7198e7ab4eed489d1ea98fd221af0e0e"
ENGINE = "b8386d0b16fff5a6691693b8c6bed21c1d54f09f32267de7d75e75a8035dc722"
ARCHIVE = "4cb441f5ecd578d95d557d0ef683f4c8ef45e8fb33db0c68532d131e72a58723"
SIGNED = window.ROOT / "eruptions/mazama/results/wrapped-angular-covariance/posterior.npz"
MB = "B2020-046"
LAT = window.ORIGIN[1]
SIZES = dict(base=0, cap=1, omit=1, half=1, plain=78, pairs=97)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare():
    window.verify_inputs()
    if digest(window.STUDY / "INFLUENCE.md") != PLAN or digest(SIGNED) != ARCHIVE:
        raise ValueError("Changed design or original posterior")
    rows = window.inventory.rows(window.REPORTED)
    sections = list(window.read_sections(rows))
    original, meta = audited_data(window.FITTING)
    if tuple(meta["vent_lonlat"]) != window.ORIGIN or len(original.xy) != len(rows):
        raise ValueError("Changed survey support")
    ids = np.array([rows[i-2]["EvidenceID"] for i in original.row_ids])
    if len(set(ids)) != 304 or np.count_nonzero(ids == MB) != 1:
        raise ValueError("Check row identifiers")
    return rows, sections, original, meta, ids


def changes(case, sections):
    if case in ("plain", "pairs"):
        kinds = ("plain", "minimum") if case == "pairs" else ("plain",)
        result = {r["section"]: r["pumices_cm"] for r, _ in sections
                  if r["direct"] == "lower_limit" and r["pumices"] in kinds}
    elif case == "base":
        result = {}
    else:
        result = {MB: dict(cap="51.6", half="25.8", omit=None)[case]}
    if len(result) != SIZES[case]:
        raise ValueError(f"Check members of {case}")
    return result


def variant(case, context):
    rows, sections, original, meta, ids = context
    changed = changes(case, sections)
    if not changed:
        return original, meta
    updated = []
    for row in rows:
        key = row["EvidenceID"]
        if key in changed:
            if row["Kind"] != "lower_limit" or (key == MB and Decimal(row["Limit_cm"]) != 44):
                raise ValueError(f"Unexpected source at {key}")
            if changed[key] is None:
                continue
            row = dict(row, Limit_cm=changed[key], Evidence="Development scenario " + case,
                       Qualification="Conditional stress test only")
        updated.append(row)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "scenario.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(updated)
        model = Path(tmp) / "fitting.csv"
        model.write_bytes(fitting_bytes(path))
        data, alt = audited_data(model)
    # Canonical ordering can change. Reconcile by EvidenceID after conversion.
    index = {updated[i-2]["EvidenceID"]: j for j, i in enumerate(data.row_ids)}
    keep = np.array([k in index for k in ids])
    ix = [index[k] for k in ids[keep]]
    if (len(ix) != len(data.xy) or len(ix) != 304-int(case == "omit")
            or tuple(alt["vent_lonlat"]) != window.ORIGIN):
        raise ValueError("Unexpected spatial support")
    for key in ("xy", "reported_minimum", "censored", "lower_censored", "log_sd", "interval_log_upper"):
        np.testing.assert_array_equal(getattr(original, key)[keep], getattr(data, key)[ix])
    expected = [np.log(float(changed[k])) if k in changed else v
                for k, v in zip(ids[keep], original.log_value[keep])]
    np.testing.assert_allclose(data.log_value[ix], expected, atol=1e-14, rtol=0)
    if set(ids[~keep]) != {k for k, v in changed.items() if v is None}:
        raise ValueError("Different omission")
    return data, alt


def predict(deposit, xy):
    values = np.exp(deposit.quantiles(xy, (.5,))[0])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Check predicted thicknesses")
    return values


def calculate(case, folder):
    context = prepare()
    data, meta = variant(case, context)
    mode = packet.effective_mode(data.xy, LAT)
    if mode != "crosswind-polar" or engine_sha256() != ENGINE:
        raise ValueError("Check computational edition and geometry")
    with using_numerics("accelerated"):
        post, _, _, details = fit(data, LAT, continuation=mode)
        if (post.source is not None or details["training_rows"] != data.row_ids.tolist()
                or post.numerical_backend != "accelerated" or details["continuation"] != mode):
            raise ValueError("Check training")
        checks = numerical_checks(details)
        values = predict(post, context[2].xy)
    item = dict(case=case, input_sha256=meta["input_sha256"], engine_sha256=ENGINE,
                plan_sha256=PLAN, checks=checks, median_cm=dict(zip(context[4], values)))
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"{case}.json").write_text(json.dumps(item, allow_nan=False, sort_keys=True)+"\n")
    print(case, checks, flush=True)
    if not checks["passed"]:
        raise ValueError("Numerical checks failed")


def summarize(context, estimates):
    _, sections, _, _, ids = context
    groups = {r["section"]: r["interior"] for r, _ in window.directional(sections)
              if r["status"] == "plain"}
    direct = {r["section"] for r, _ in sections if r["direct"] == "lower_limit"}
    if len(direct) != 106 or list(groups.values()).count("NNE") != 52 or list(groups.values()).count("ESE") != 20:
        raise ValueError("Check sample membership")
    for case, predicted in estimates.items():
        if case == "base":
            continue
        shift = 100*(predicted/estimates["base"]-1)
        if case == "signed":
            shift = np.round(shift, 6) + 0.0  # suppress sub-resolution signed zeros
        changed = changes(case, sections) if case != "signed" else {}
        altered = np.isin(ids, list(changed))
        other = ~altered & ~np.isin(ids, list(direct))
        extreme = int(np.abs(shift).argmax())
        result = dict(case=case, mb_pct=window.show(shift[ids == MB].item()),
                      max_site=ids[extreme] if shift[extreme] else "",
                      max_signed_pct=window.show(shift[extreme]))
        for g in ("ESE", "NNE"):
            use = [groups.get(k) == g for k in ids]
            result[g+"_median_pct"] = window.show(np.median(shift[use]))
        for name, mask in (("changed", altered), ("unchanged", ~altered), ("outside", other)):
            result[name] = int(mask.sum())
            result[name+"_ge10"] = int(np.sum(np.abs(shift[mask]) >= 10))
            result[name+"_max_abs_pct"] = window.show(np.max(np.abs(shift[mask]))) if mask.any() else ""
        yield result


def collect(folder, output):
    context = prepare()
    _, _, original, meta, ids = context
    signed = predict(packet.read(SIGNED, meta), original.xy)
    receipts = []
    estimates = {"signed": signed}
    for case in SIZES:
        data, alt = variant(case, context)
        record = json.loads((folder / f"{case}.json").read_text())
        keys = dict(case=case, input_sha256=alt["input_sha256"], engine_sha256=ENGINE, plan_sha256=PLAN)
        if any(record[k] != v for k, v in keys.items()) or set(record["median_cm"]) != set(ids):
            raise ValueError(f"Different calculation for {case}")
        checks = record["checks"]
        values = np.array([record["median_cm"][k] for k in ids])
        if not checks["passed"] or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"Inspect failed case {case}")
        estimates[case] = values
        receipts.append(dict(case=case, count=len(data.xy), input_sha256=keys["input_sha256"],
                             **{k: format(v, ".10g") for k, v in checks.items() if k != "passed"}))
    if np.max(np.abs(signed/estimates["base"]-1)) > .01:
        raise ValueError("Baseline differs from published field by more than 1%")
    rows = [dict(site=k, **{c+"_cm": format(v[i], ".10g") for c, v in estimates.items()})
            for i, k in enumerate(ids)]
    window.save("refits.csv", receipts, output)
    window.save("medians.csv", sorted(rows, key=lambda r: r["site"]), output)
    window.save("influence.csv", list(summarize(context, estimates)), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", choices=list(SIZES))
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.fit:
        calculate(args.fit, args.scratch)
    else:
        collect(args.scratch, args.output)
