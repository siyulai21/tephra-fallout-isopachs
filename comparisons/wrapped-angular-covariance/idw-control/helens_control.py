"""Check and compare the two frozen Helens arms without any further fits."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import fmean

from helens_match import table
from helens_refit import (ADDITIONS, ARCHIVE, BASELINE, CONTROLS, HERE, NEW, PROTOCOL, SLUG,
                          STUDY, arms, identity, trial)

OUTPUT = HERE / "helens-fixed"
ARMS = ("legacy", "revised")
SCALES = ("abs_log", "log_bias", "abs_cm", "below_half", "above_twice")
FORECASTS = ("bed", "primary")


def compress(raw):
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as f:
        f.write(raw)
    return stream.getvalue()


def group_means(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def metric(row):
    z = row["measured_cm"]
    result = {}
    for arm_name in ARMS:
        result[arm_name+"_negative_log_score"] = -row[arm_name+"_event_log_score"]
        for method in FORECASTS:
            predicted = row[arm_name+"_"+method+"_cm"]
            delta = math.log(predicted) - math.log(z)
            values = (abs(delta), delta, abs(predicted-z), int(predicted < z/2), int(predicted > 2*z))
            for label, value in zip(SCALES, values, strict=True):
                result[arm_name+"_"+method+"_"+label] = value
    for key in list(result):
        if key.startswith("legacy_"):
            label = key.removeprefix("legacy_")
            result["change_"+label] = result["revised_"+label]-result[key]
    return result


def groups(rows):
    """All finite diagnostics stay visible, including a fold with failed checks."""
    by_fold = defaultdict(list)
    for r in rows:
        if r["kind"] == "point":
            by_fold[r["design"], r["fold"]].append(r)
    fold_rows, design_rows = [], []
    for design in trial.DESIGNS:
        results = []
        for (label, k), sample in by_fold.items():
            if label != design:
                continue
            passed = all(x["joint_checks_passed"] for x in sample)
            stats = group_means([metric(x) for x in sample])
            results.append((len(sample), passed, stats))
            fold_rows.append(dict(design=design, fold=k, measured=len(sample), joint_checks_passed=passed, **stats))
        for name in ("clean", "all_finite"):
            use = [(n, stats) for n, passed, stats in results if passed or name == "all_finite"]
            score = (group_means([stats for _, stats in use]) if use else {k: None for k in results[0][2]})
            design_rows.append(dict(design=design, scope=name, eligible=sum(n for n, _, _ in results),
                                    paired=sum(n for n, _ in use), folds=len(use), **score))
    if len(fold_rows) != len(ADDITIONS):
        raise ValueError("An expected measured fold is unavailable")
    return fold_rows, design_rows


def load_arm(folder, info, target):
    path = folder / (info["fold"]+".json.gz")
    fitted = trial.load(path, info, target)
    envelope = gzip.decompress(path.read_bytes())
    data = dict(identity=info, result=fitted)
    digest = trial.digest(trial.canonical(data))
    if envelope != trial.canonical(dict(data=data, sha256=digest)):
        raise ValueError(f"Check content or encoding in {path}")
    return fitted, envelope


def geometry_row(meta, mode, data, name, arm, fitted):
    section = trial.partial
    axis = section.EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
    geometry = section.Continuation.from_training(mode, data.xy, axis, data.xy)
    detail = fitted["detail"]
    corrections = detail["corrections"]
    return dict(split=name, arm=arm, training=len(data.xy),
                measured=int((~(data.censored | data.reported_minimum)).sum()),
                minima=int(data.reported_minimum.sum()), intervals=int(data.interval.sum()),
                requested=mode, effective=geometry.mode, inner_radius_km=float(geometry.inner_radius_km),
                support=float(geometry.support), upwind_variance=json.dumps(list(geometry.upwind_variance)),
                proposed=detail["proposed"], retained=detail["retained"],
                powers="|".join(str(r["power"]) for r in corrections),
                seeds="|".join(str(r["seed"]) for r in corrections), **fitted["checks"])


def pair(name, idx, source, target_index, results, original):
    des, k = name.split("-")
    pre, post = [results[u]["predictions"] for u in ARMS]
    j = target_index
    if pre["kind"][j] != post["kind"][j] or pre["observed"][j] != post["observed"][j]:
        raise ValueError(f"Changed test target {name} {idx}")
    kind = pre["kind"][j]
    expected = "point" if kind == "minimum" else kind
    if original["kind"] != expected:
        raise ValueError(f"Changed historical label at {name} {idx}")
    passed = all(r["checks"]["passed"] for r in results.values())
    row = dict(design=des, fold=int(k), row_id=idx, code=source["EvidenceID"], kind=kind,
               measured_cm=float(source["Thickness"]) if kind == "point" else None,
               minimum_cm=source["Reported_lower_limit_cm"], lower_cm=source["Lower_cm"],
               upper_cm=source["Upper_cm"], joint_checks_passed=passed)
    for label, record in zip(ARMS, (pre, post), strict=True):
        row[label+"_event_log_score"] = record["score"][j]
        row[label+"_cdf"] = record["cdf"][j]
        for method in FORECASTS:
            value = math.exp(record[method][j])
            if not 0 < value < math.inf:
                raise ValueError(f"Invalid prediction {label} {name} {idx}")
            row[label+"_"+method+"_cm"] = value
    row["archived_bed_log_difference"] = post["bed"][j] - math.log(float(original["bed_median_cm"]))
    row["archived_primary_log_difference"] = post["primary"][j] - math.log(float(original["primary_median_cm"]))
    row["archived_cdf_difference"] = post["cdf"][j] - float(original["cdf"])
    row["archived_point_policy_score_difference"] = post["historical_score"][j] - float(original["log_score"])
    return row


def render(archive, legacy, revised):
    outputs, checks, targets = {}, [], []
    with NEW.open() as f:
        source = dict(enumerate(csv.DictReader(f), 2))
    with gzip.open(archive / "heldout.csv.gz", "rt") as f:
        history = {(r["design"]+"-"+r["fold"], int(r["row_id"])): r for r in csv.DictReader(f)}
    for meta, mode, name, small, full, test in arms(archive):
        fits = {}
        for arm, train, folder in (("legacy", small, legacy), ("revised", full, revised)):
            info = identity(meta, mode, name, train, test, reduced=arm == "legacy")
            result, envelope = load_arm(folder, info, test)
            outputs[f"{arm}/{name}.json.gz"] = compress(envelope)
            fits[arm] = result
            checks.append(geometry_row(meta, mode, train, name, arm, result))
        for j, idx in enumerate(test.row_ids.tolist()):
            targets.append(pair(name, idx, source[idx], j, fits, history.pop((name, idx))))
    kinds = dict(Counter(r["kind"] for r in targets))
    if history or kinds != dict(point=412, minimum=40, interval=12):
        raise ValueError(f"Changed held-out observations or classes {kinds}")
    means, designs = groups(targets)
    for label, records in (("pairs", targets), ("numerics", checks), ("folds", means), ("designs", designs)):
        outputs[label+".csv"] = table(records)
    differences = {k: max(abs(row[k]) for row in targets) for k in targets[0] if k.startswith("archived_")}
    digest = {k: trial.digest(gzip.decompress(data) if k.endswith(".gz") else data)
              for k, data in outputs.items()}
    rec = dict(protocol_sha256=PROTOCOL, engine_sha256=trial.ENGINE, trial_sha256=STUDY,
               legacy_input_sha256=BASELINE,
               signed_revision=json.loads((CONTROLS / "receipt.json").read_bytes())["additional_cases"][SLUG],
               finite_test_events=kinds, numerical_checks_passed=sum(r["passed"] for r in checks),
               total_numerical_checks=len(checks), maximum_absolute_differences_vs_released=differences,
               uncompressed_sha256=digest)
    outputs["receipt.json"] = (json.dumps(rec, indent=2, allow_nan=False)+"\n").encode()
    return outputs


def store(outputs, verify):
    for item, data in outputs.items():
        path = OUTPUT / item
        if verify:
            old = path.read_bytes()
            if item.endswith(".gz"):
                old, data = gzip.decompress(old), gzip.decompress(data)
            if old != data:
                raise ValueError(f"Changed evidence {item}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--legacy", type=Path)
    p.add_argument("--revised", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify and (args.legacy is None or args.revised is None):
        p.error("Supply both newly fitted arms to create a release")
    reports = render(args.archive, args.legacy or OUTPUT / "legacy", args.revised or OUTPUT / "revised")
    store(reports, args.verify)
    print("Checked both arms, 8 splits, 464 events and 412 held-out measurements")
