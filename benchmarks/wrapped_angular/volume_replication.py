"""Generate the independent upper-tail replication, with a separate pilot replay gate."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import logsumexp

from .volume_labels import MODES, inversion
from .volume_betting import WeightedCDF, NORMALIZER
from .volume_trial import CASES, ROSTER, SEED, STREAMS, task, geometry, integrate_samples, sample
from .volume_summary import ROOT, Q_NAMES, T_NAMES, CONTROLS, read, encode
from .volume_proposal import SHIFTS, THRESHOLDS, PROBABILITIES

N = 16384


def independent_replay(pilot):
    ref = list(csv.DictReader((pilot / "estimates.csv").open()))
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
            if max(map(abs, errors.values())) > 1.0e-8:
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


def run(i, j, out, pilot, verify):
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
    for s in range(STREAMS):
        path = out / (task(i, j) + f"-{s}.npz")
        receipt_path = path.with_suffix(".json")
        if verify or receipt_path.exists():
            info_new = json.loads(receipt_path.read_bytes())
            if (
                sha256(path.read_bytes()).hexdigest() != info_new["sha256"]
                or info_new["input"] != CASES[i][3]
                or info_new["seed"] != [SEED, 3, i, j, s]
            ):
                raise ValueError("Mismatched replication stream")
            with np.load(path, allow_pickle=False) as f:
                check_ids(cdf, f["id"], i, j, s)
            print(path.stem, "receipt and label replay passed", flush=True)
            continue
        ids, normals = new_stream(cdf, width, i, j, s)
        check_ids(cdf, ids, i, j, s)
        draws = design.simulate(ids, normals)
        fields = integrate_samples(design, ids, draws)
        np.savez_compressed(path, **fields)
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
        receipt_path.write_text(json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n")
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
    args = parser.parse_args()
    if not args.verify:
        args.output.mkdir(exist_ok=True, parents=True)
    body = encode(independent_replay(args.pilot))
    check = args.output / "pilot_replay.csv"
    if args.verify:
        if body != check.read_bytes():
            raise ValueError("Different rounding in pilot controls")
    else:
        check.write_bytes(body)
    if not args.check_only:
        for i, j in ROSTER:
            run(i, j, args.output, args.pilot, args.verify)


if __name__ == "__main__":
    main()
