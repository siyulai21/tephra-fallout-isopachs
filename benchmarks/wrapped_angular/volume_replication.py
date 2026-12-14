"""Generate the independent upper-tail replication, with a separate pilot replay gate."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import logsumexp

from .volume_labels import MODES, inversion
from .volume_betting import WeightedCDF, NORMALIZER
from .volume_trial import CASES, ROSTER, SEED, STREAMS, task, geometry, integrate_samples, sample
from .volume_summary import ROOT, Q_NAMES, T_NAMES, CONTROLS, read, encode, validate
from .volume_proposal import SHIFTS, THRESHOLDS, PROBABILITIES

N = 16384


def independent_replay(pilot):
    with (pilot / "estimates.csv").open(encoding="utf-8", newline="") as f:
        ref = list(csv.DictReader(f))
    rows = []
    for i, j in ROSTER:
        d, info = read(pilot / "draws", i, j)
        for prior in (*CONTROLS[j], *SHIFTS):
            (source,) = [
                r
                for r in ref
                if (r["case"], r["shape"], r["prior"], r["resolution"], r["stream"])
                == (CASES[i][0], MODES[j], prior, "final", "all")
            ]
            law = WeightedCDF.from_draws(d, prior)
            errors = {}
            for name, p in zip(Q_NAMES, PROBABILITIES, strict=True):
                errors[name] = law.quantile(p) - float(source[name])
            for name, t in zip(T_NAMES, THRESHOLDS, strict=True):
                errors[name] = law.mass(t, True).sum() / law.sum_w - float(source[name])
            score = info["exact"]["flat"]["log_evidence"] + np.log(law.sum_w * NORMALIZER / len(law.w))
            errors["log_evidence"] = score - float(source["log_evidence"])
            if not np.all(np.isfinite(list(errors.values()))) or max(map(abs, errors.values())) > 1.0e-8:
                raise ArithmeticError(f"Independent pilot calculation disagrees {i, j, prior, errors}")
            rows.append(dict(case=CASES[i][0], shape=MODES[j], prior=prior, **errors))
        print(task(i, j), "pilot control passed", flush=True)
    return rows


def new_stream(cdf, width, i, j, r):
    generator = np.random.Generator(np.random.PCG64DXSM((SEED, 3, i, j, r)))
    u = generator.random(N)
    ids = np.searchsorted(cdf, u, side="right")
    normals = generator.standard_normal((N, width))
    return ids, normals


def check_ids(cdf, ids, i, j, r):
    """Redraw uniforms, test their inequalities directly, check zero-step plateaus."""
    gen = np.random.Generator(np.random.PCG64DXSM([SEED, 3, i, j, r]))
    u = gen.uniform(0.0, 1.0, N)
    left = np.r_[np.longdouble(0), cdf[:-1]][ids]
    if not np.all((left <= u) & (u < cdf[ids])):
        raise ArithmeticError("Independent label replay failed")


def stream_path(out, i, j, s):
    return out / (task(i, j) + f"-{s}.npz")


def read_stream(out, i, j, s, *, expected_width=119):
    """Check scalar archives separately from the slower full likelihood and label replay."""
    path = stream_path(out, i, j, s)
    info = json.loads(path.with_suffix(".json").read_bytes())
    blob = path.read_bytes()
    if (
        sha256(blob).hexdigest() != info["sha256"]
        or info["input"] != CASES[i][3]
        or info["seed"] != [SEED, 3, i, j, s]
        or info["size"] != N
        or info["width"] != expected_width
    ):
        raise ValueError(f"Mismatched replication stream {path}")
    with np.load(BytesIO(blob), allow_pickle=False) as f:
        fields = {name: f[name] for name in f.files}
    validate(fields, N)
    if info["distinct"] != len(np.unique(fields["id"])):
        raise ValueError("Wrong number of distinct labels")
    return fields, info


def check_conditionals(design, fields, cdf, width, i, j, s):
    """Regenerate Gaussian draws through the stored scalar conditional parameters."""
    labels, normals = new_stream(cdf, width, i, j, s)
    np.testing.assert_array_equal(labels, fields["id"])
    repeated = design.simulate(labels, normals)
    for name in ("a", "d2", "offset"):
        np.testing.assert_array_equal(
            repeated[name], fields[name], err_msg=f"Changed {name} in {task(i, j)}-{s}"
        )


def run(i, j, out, pilot, verify, stream=None, *, conditionals=False):
    start = process_time()
    design = geometry(i, j)
    old, info = read(pilot / "draws", i, j)
    logs, diagnostics = design.analyse()
    for key, scores in logs.items():
        if abs(logsumexp(scores) - info["exact"][key]["log_evidence"]) > 1.0e-8:
            raise ValueError(f"Changed marginal evidence under {key}")
    cdf, plateaus = inversion(logs["flat"])
    if len(cdf) != 225792:
        raise ValueError("Incomplete proposal")
    width = next(iter(design.features.values())).shape[1] - 1
    historical = np.concatenate([sample(cdf, width, i, j, s)[0] for s in range(STREAMS)])
    np.testing.assert_array_equal(historical, old["id"])
    print(task(i, j), "all likelihoods and pilot label sequences agree", flush=True)
    for s in range(STREAMS) if stream is None else (stream,):
        path = stream_path(out, i, j, s)
        receipt_path = path.with_suffix(".json")
        if verify or receipt_path.exists():
            fields, stored = read_stream(out, i, j, s, expected_width=width)
            check_ids(cdf, fields["id"], i, j, s)
            if stored["plateaus"] != plateaus or stored["checks"] != diagnostics:
                raise ValueError(f"Different inversion or precision diagnostics at {path}")
            if conditionals:
                check_conditionals(design, fields, cdf, width, i, j, s)
                print(path.stem, "conditional scalars replayed exactly", flush=True)
            print(path.stem, "receipt and label replay passed", flush=True)
            continue
        if path.exists():
            raise ValueError(f"Unpaired archive {path}, preserve it and rerun in a new directory")
        ids, normals = new_stream(cdf, width, i, j, s)
        check_ids(cdf, ids, i, j, s)
        draws = design.simulate(ids, normals)
        fields = integrate_samples(design, ids, draws)
        validate(fields, N)
        with path.open("xb") as f:
            np.savez_compressed(f, **fields)
        receipt = dict(
            input=CASES[i][3],
            sha256=sha256(path.read_bytes()).hexdigest(),
            seed=[SEED, 3, i, j, s],
            distinct=len(np.unique(ids)),
            width=width,
            size=N,
            plateaus=plateaus,
            checks=diagnostics,
        )
        with receipt_path.open("x", encoding="utf-8") as f:
            f.write(json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n")
        print(
            path.stem,
            "saved",
            fields["selected"].sum(),
            "extra grids",
            fields["failed"].sum(),
            "flags",
            round(process_time() - start, 2),
            "CPU s",
            flush=True,
        )
        del ids, normals, draws, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=ROOT)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--conditionals",
        action="store_true",
        help="With --verify, regenerate the coefficient draws and compare a, d² and offsets",
    )
    parser.add_argument("--only", choices=[task(*ij) for ij in ROSTER])
    parser.add_argument("--stream", type=int, choices=range(STREAMS))
    args = parser.parse_args()
    if args.conditionals and (not args.verify or args.check_only):
        parser.error("--conditionals needs --verify without --check-only")
    if args.stream is not None and not args.only:
        parser.error("--stream requires --only")
    if args.only and args.check_only:
        parser.error("--only and --check-only cannot be combined")
    if not args.verify:
        args.output.mkdir(exist_ok=True, parents=True)
    body = encode(independent_replay(args.pilot))
    check = args.output / "pilot_replay.csv"
    if args.verify or check.exists():
        if body != check.read_bytes():
            raise ValueError("Different rounding in pilot controls")
    else:
        with check.open("xb") as f:
            f.write(body)
    if not args.check_only:
        for i, j in ROSTER:
            if args.only is None or task(i, j) == args.only:
                run(i, j, args.output, args.pilot, args.verify, args.stream, conditionals=args.conditionals)


if __name__ == "__main__":
    main()
