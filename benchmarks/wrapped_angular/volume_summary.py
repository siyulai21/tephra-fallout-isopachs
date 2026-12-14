"""Read every signed volume-pilot draw and reconstruct conditional CDFs and diagnostics."""

import argparse
import csv
from hashlib import sha256
from io import StringIO, BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .volume_labels import attributes, MODES, N_LABEL
from .volume_proposal import THRESHOLDS, PROBABILITIES, SHIFTS, posterior, prior_law, reference_centres
from .volume_disk import TOL
from .volume_trial import CASES, ROSTER, SIZE, STREAMS, task

Q_NAMES = ("log_q025", "log_q500", "log_q975")
T_NAMES = ("gt100", "gt10000", "gt1000000", "gt_earth")
CONTROLS = (("original", "planar"), ("tapered",))
ROOT = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/volume-prior"


def distribution(law):
    quantiles = {key: law.quantile(q) for key, q in zip(Q_NAMES, PROBABILITIES, strict=True)}
    logs = {key: law.log_survival(t) for key, t in zip(T_NAMES, THRESHOLDS, strict=True)}
    return dict(
        **quantiles, **{k: np.exp(v) for k, v in logs.items()}, **{"log_" + k: v for k, v in logs.items()}
    )


def priors():
    rows = []
    for name, shift in SHIFTS.items():
        law = prior_law(shift)
        rows.append(
            dict(prior=name, shift=shift, mean_km3=np.exp(law.log_tail_moment(1.0)), **distribution(law))
        )
    return rows


def read(root, i, j):
    path = root / (task(i, j) + ".npz")
    info = json.loads(path.with_suffix(".json").read_bytes())
    blob = path.read_bytes()
    if (
        info["sha256"] != sha256(blob).hexdigest()
        or info["input"] != CASES[i][3]
        or info["mode"] != MODES[j]
        or set(info["exact"]) != {"flat", *CONTROLS[j]}
    ):
        raise ValueError(f"Wrong study input, file hash or manifest {path}")
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        d = {key: archive[key] for key in archive.files}
    validate(d)
    return d, info


def validate(d, count=SIZE * STREAMS):
    if set(d) != {"id", "offset", "a", "d2", "coarse", "fine", "final", "selected", "failed"}:
        raise ValueError("Incomplete draw table")
    if any(v.shape != (count,) or not np.all(np.isfinite(v)) for v in d.values()):
        raise ValueError("Invalid or incomplete streams")
    if (
        d["id"].dtype.kind not in "iu"
        or min(d["id"]) < 0
        or max(d["id"]) >= N_LABEL
        or min(d["d2"]) <= 0
        or d["selected"].dtype.kind != "b"
        or d["failed"].dtype.kind != "b"
    ):
        raise ValueError("Unexpected label, variance or flag")
    check = np.abs(d["fine"] - d["coarse"]) > TOL
    if (
        not np.array_equal(check, d["selected"])
        or not np.all(d["final"][~check] == d["fine"][~check])
        or not np.array_equal(d["failed"], np.abs(d["fine"] - d["final"]) > TOL)
    ):
        raise ValueError("Broken refinement record")


def law_for(d, prior, resolution):
    samples = d["a"], d["d2"], d[resolution]
    if prior in SHIFTS:
        return posterior(*samples, centres=reference_centres() + SHIFTS[prior])
    if prior not in ("original", "planar", "tapered"):
        raise ValueError("Unrecognized prior")
    return posterior(*samples, control=-d["offset"] if prior == "planar" else 0.0)


def estimate(d, info, prior, resolution):
    law = law_for(d, prior, resolution)
    summary = info["exact"]
    log_evidence = summary["flat"]["log_evidence"] + law.log_norm
    exact = summary[prior]["log_evidence"] if prior in summary else None
    # Add over prior components BEFORE calculating draw concentration.
    w = law.weights.sum(axis=1)
    groups = attributes(d["id"])
    p = w[groups["extreme"]].sum()
    coarse = np.abs(d["coarse"] - d["fine"])
    finer = np.abs(d["final"] - d["fine"])
    return dict(
        n=len(w),
        log_evidence=log_evidence,
        log_weight=law.log_norm,
        control_error=log_evidence - exact if exact is not None else None,
        ess=1.0 / (w @ w),
        max_weight=w.max(),
        extreme_hits=int(groups["extreme"].sum()),
        p_extreme=p,
        p_refined=w[d["selected"]].sum(),
        p_failed=w[d["failed"]].sum(),
        max_coarse_delta=coarse.max(),
        max_check_delta=finer.max(),
        **distribution(law),
    )


def ranges(key, pooled, streams, coarse, stream_size=SIZE):
    if len(streams) != STREAMS or any(r["n"] != stream_size for r in streams):
        raise ValueError("Incomplete stream comparison")
    result = {**key, "min_stream_ess": min(r["ess"] for r in streams)}
    flags = []
    if pooled["ess"] < 1000:
        flags.append("pooled ESS")
    if result["min_stream_ess"] < 200:
        flags.append("stream ESS")
    if pooled["max_weight"] > 0.01:
        flags.append("maximum weight")
    if pooled["control_error"] is not None and abs(pooled["control_error"]) > 0.05:
        flags.append("evidence")
    if pooled["max_check_delta"] > TOL:
        flags.append("disk")
    for name in ("log_evidence", *Q_NAMES, *T_NAMES):
        values = np.array([r[name] for r in streams])
        result[name + "_min"] = values.min()
        result[name + "_max"] = values.max()
        result[name + "_spread"] = np.ptp(values)
        result[name + "_minus_coarse"] = pooled[name] - coarse[name]
        if (name in Q_NAMES and np.ptp(values) > 0.1) or (name in T_NAMES and np.ptp(values) > 0.005):
            flags.append(name)
    result["flags"] = " | ".join(flags) or "none"
    return result


def case(i, j, d, info):
    results = []
    sensitivity = []
    for prior in (*CONTROLS[j], *SHIFTS):
        key = dict(case=CASES[i][0], shape=MODES[j], prior=prior)
        rows = []
        for r in range(STREAMS):
            part = {k: v[r * SIZE : (r + 1) * SIZE] for k, v in d.items()}
            summary = estimate(part, info, prior, "final")
            rows.append(dict(**key, stream=str(r), resolution="final", **summary))
        # Recompute from all equally probable proposal draws. Averaging four
        # individually normalized posterior laws would change the estimator.
        pooled = estimate(d, info, prior, "final")
        coarse = estimate(d, info, prior, "coarse")
        sensitivity.append(ranges(key, pooled, rows, coarse))
        results.extend(
            [
                dict(**key, stream="all", resolution="final", **pooled),
                dict(**key, stream="all", resolution="coarse", **coarse),
                *rows,
            ]
        )
    return results, sensitivity


def relative(rows):
    """Separate amplitude shifts at fixed shape from shape comparisons at fixed prior."""
    out = []
    for case_name, *_ in CASES:
        select = {
            (x["shape"], x["prior"]): x
            for x in rows
            if x["case"] == case_name and x["stream"] == "all" and x["resolution"] == "final"
        }
        for (mode, name), row in select.items():
            base = select[(mode, "original" if mode == MODES[0] else "tapered")]
            first = select.get((MODES[0], name))
            out.append(
                dict(
                    case=case_name,
                    shape=mode,
                    prior=name,
                    log_evidence=row["log_evidence"],
                    log_vs_own_amplitude=row["log_evidence"] - base["log_evidence"],
                    log_vs_original=row["log_evidence"] - select[(MODES[0], "original")]["log_evidence"],
                    log_vs_other_shape_same_prior=(
                        row["log_evidence"] - first["log_evidence"]
                        if mode != MODES[0] and first is not None
                        else None
                    ),
                )
            )
    return out


def build(root):
    labels, blocks, precision, records, pooled, checks = [], [], [], [], [], []
    for i, j in ROSTER:
        d, info = read(root, i, j)
        key = dict(case=CASES[i][0], shape=MODES[j])
        diag = info["checks"]
        records.append(
            dict(
                **key,
                draw_hash=info["sha256"],
                input_hash=info["input"],
                **{k: info[k] for k in ("inner", "support", "width", "distinct")},
                **info["plateaus"],
                **{k: v for k, v in diag.items() if k != "precision"},
                n_refined=int(d["selected"].sum()),
                n_failed=int(d["failed"].sum()),
            )
        )
        for name, detail in diag["precision"].items():
            precision.append(dict(**key, method=name, **detail))
        for name, detail in info["exact"].items():
            labels.append(dict(**key, method=name, **{k: v for k, v in detail.items() if k != "blocks"}))
            for attr, mass in detail["blocks"].items():
                for value, p in mass.items():
                    blocks.append(dict(**key, method=name, attribute=attr, value=value, probability=p))
        rows, diagnostics = case(i, j, d, info)
        pooled.extend(rows)
        checks.extend(diagnostics)
        print(task(i, j), "checked", flush=True)
    return {
        "priors": priors(),
        "receipts": records,
        "precision": precision,
        "labels": labels,
        "groups": blocks,
        "estimates": pooled,
        "sensitivity": checks,
        "comparisons": relative(pooled),
    }


def encode(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
        )
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=Path, default=ROOT / "draws")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in build(args.draws).items():
        path = args.output / (name + ".csv")
        body = encode(rows)
        if args.verify:
            if path.read_bytes() != body:
                raise ValueError(f"Changed volume summary {path}")
        else:
            path.write_bytes(body)


if __name__ == "__main__":
    main()
