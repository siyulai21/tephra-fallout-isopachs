"""Optional one-unit regeneration using a pinned public engine. No scores."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):
    raise RuntimeError("Use python -I -B without optimization")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
os.umask(0o077)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import environment as env
import inputs as replay
import packet as p


def preflight(folder, calibration, engine, driver, stage):
    meta, records, arrays, seal, _, _ = replay.verified(folder, calibration)
    unchanged = env.install(stage, engine, driver, calibration, meta["metadata"])
    import networks as net

    generated, details = net.build()
    p.check(p.hash_blob(p.encode(dict(details, archive_sha256=meta["archive_sha256"]))) == p.FIXED)
    for key, member in (("nodes", "nodes.f64"), ("truth", "truth.f64"), ("cell", "cell.u8")):
        p.check(np.array_equal(generated[key], arrays[member]), "A historical array did not regenerate")
    checks, hashes, old, trial, xy, weights = env.gate.validate()
    p.check(len(hashes) == 97 and len(old) == 84 and len(trial) == 13)
    p.check(checks["control"]["identical_draws"])
    p.check(all(v == 0 for k,v in checks["control"].items() if k != "identical_draws"))
    cases, probes, grid_weight = net.cases()
    p.check(np.array_equal(xy, probes) and np.array_equal(weights, grid_weight))
    p.check(np.array_equal(probes, arrays["nodes.f64"][:4096, :2]))
    units = {}
    for name, (shape, layout, arm) in net.JOBS.items():
        historical = trial[f"{shape}-{layout}-capped"] if arm == "censored" else old[name]
        ident = records[name]["identity"]
        expected = env.run.survey_hash(cases[name])
        p.check(expected == ident["previous"]["survey_sha256"] == meta["jobs"][name]["survey_sha256"])
        p.check(expected == historical[0]["identity"]["survey_sha256"])
        p.check(historical[0]["passed"] and historical[0]["mode"] == "local-direction")
        p.check(ident["previous"] in hashes)
        units[name] = cases[name], arm, historical
    unchanged()
    return units, meta, records, arrays, unchanged


def verify_unit(name, result, diagnostic, historical, meta, records, arrays):
    import probability as prob
    prob.verify(result, diagnostic, historical, 8)
    entry = records[name]
    check = entry["diagnostics"]
    block, arm = name.rsplit("-", 1)
    i, j = p.BLOCKS.index(block), p.ARMS.index(arm)
    labels, control = p.classify(result["cdf"], result["checks"], meta)
    return dict(cdf_exact=prob.fingerprint(result["cdf"]) == meta["raw_cdf_sha256"][name],
                labels_exact=np.array_equal(labels, arrays["bands.u8"][i, j]),
                targets_exact=np.array_equal(control, arrays["controls.f64"][i, j]),
                weights_exact=diagnostic["weight_sha256"] == check["weight_sha256"],
                counts_exact=all(diagnostic[k] == check[k] for k in ("proposed","retained","refined")),
                old_quantiles_exact=prob.fingerprint(result["old_log_cm"]) == entry["identity"]["previous_log_sha256"])


def unit(output, name, context, record_input=None):
    """Keep regenerated numbers separate from the published historical receipts."""
    import probability as prob
    units, meta, records, arrays, unchanged = context
    data, arm, historical = units[name]
    if record_input is not None:
        path = record_input/name
        summary, diagnostic = p.regenerated_receipt(path, name, records[name]["diagnostics"])
        with np.load(path/"archive.npz", allow_pickle=False) as archive:
            result = dict(archive)
        flags = verify_unit(name, result, diagnostic, historical, meta, records, arrays)
        p.check(p.encode(flags) == p.encode(summary["verified"]))
        unchanged()
        return
    p.check(output and output.is_dir() and not output.is_symlink(), "Supply an existing output directory")
    path = output/name
    path.mkdir(mode=0o700)
    try:
        result, diagnostic = prob.evaluate(data, arm, historical, arrays["nodes.f64"][:, :2], 8,
                                           lambda label: print(name, label, flush=True))
        with (path/"archive.npz").open("xb") as fp:
            np.savez_compressed(fp, **result)
        (path/"diagnostics.json").write_bytes(p.encode(diagnostic))
        flags = verify_unit(name, result, diagnostic, historical, meta, records, arrays)
        (path/"comparison.json").write_bytes(p.encode(flags))
        p.verify_comparison(flags, diagnostic, records[name]["diagnostics"])
        unchanged()
        summary = dict(name=name, verified=flags, raw_sha256=p.file_hash(path/"archive.npz"),
                       diagnostics_sha256=p.file_hash(path/"diagnostics.json"))
        (path/"complete.json").write_bytes(p.encode(summary))
    except BaseException as exc:
        (path/"failed.txt").write_text(type(exc).__name__ + "\n", encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = replay.CODE.parents[2]
    parser.add_argument("--engine", required=True, type=Path, help="Snapshot root containing src/")
    parser.add_argument("--driver", type=Path, default=root, help="Driver root containing benchmarks/")
    parser.add_argument("--calibration", type=Path, default=root/env.gate.PATH)
    parser.add_argument("--study", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--case", choices=[f"{b}-{a}" for b in p.BLOCKS for a in p.ARMS])
    mode.add_argument("--check-all", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    p.check(bool(args.case) == bool(args.output), "Use --output only and always with --case")
    study = args.study or args.calibration/"instrument/lattice"
    with tempfile.TemporaryDirectory(prefix="lattice-") as stage:
        context = preflight(study, args.calibration, args.engine, args.driver, Path(stage).resolve())
        print("Verified 51 engine files, 84 reference and 13 supplemental fits, 18 grids and 36 inputs.")
        if args.case:
            unit(args.output, args.case, context)
            print("Verified", args.case)
        if args.check_all:
            p.check(set(context[0]) == {q.name for q in args.check_all.iterdir()})
            for name in context[0]:
                unit(None, name, context, args.check_all)
            print("Verified all 36 matching regenerations.")


if __name__ == "__main__":
    main()
