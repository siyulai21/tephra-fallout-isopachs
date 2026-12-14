"""Fit only the legacy-training arm of the fixed 206-site Helens splits.

The matching full-training arm is the point arm of the separate partial
exposure trial. Both use the same pinned imports, engine and input tables.
See HELENS-PROTOCOL.md. No map, all-site inference or volume integration.
"""
import argparse
import csv
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from benchmarks.wrapped_angular import partial_trial as trial

SLUG = "mount-st-helens-1980"
REVISION = "220e8829c503"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = ROOT / "data/inputs"
OLD = INPUTS / f"{SLUG}-durant-2009-fitting.csv"
NEW = INPUTS / f"{SLUG}-reinspection-fitting.csv"
ARCHIVE = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
CONTROLS = HERE / "additional" / f"{SLUG}-{REVISION}"
PROTOCOL = "8809b1a04481c4035288353d5558017c773e4a2200a23155362f19057a183312"
STUDY = {
    "partial_trial.py": "99009f4920af838e389b68b85f766ce1d77f62badd278f75d23743410a09706e",
    "partial_exposure.py": "1724b0863993ff8146d52f24daee7d5380b06650bc4a5c75c32e791d49a2c626",
}
BASELINE = "1ef2870a1110a0263d50587f681fba3b5b056bec16fd182a613bf0fbd6a0d445"
ADDITIONS = {"geographic-0": 4, "geographic-1": 22, "geographic-2": 26, "geographic-3": 26,
             "quadrants-0": 4, "quadrants-1": 26, "quadrants-3": 16, "distal-0": 26}


def checked(path, expected):
    raw = path.read_bytes()
    if trial.digest(raw) != expected:
        raise ValueError(f"Changed file {path}")
    return raw


def check_engine():
    protocol = HERE / "HELENS-PROTOCOL.md"
    if protocol.exists():
        checked(protocol, PROTOCOL)
    else:
        # Replay can run on a branch that predates the protocol merge.
        blob = "7368588:" + protocol.relative_to(ROOT).as_posix()
        frozen = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT)
        if trial.digest(frozen) != PROTOCOL:
            raise ValueError("Could not recover the signed protocol")
    for path in map(Path, [trial.__file__, trial.partial.__file__]):
        checked(path, STUDY[path.name])
    if trial.engine_sha256() != trial.ENGINE:
        raise ValueError("Use the 5570b366 engine with the 726d1d30 partial-trial files")


def matched_inputs(folder):
    expected = json.loads((CONTROLS / "receipt.json").read_bytes())["additional_cases"][SLUG]
    checked(OLD, BASELINE)
    checked(NEW, expected["input"])
    for name in ("report.json", "partitions.json", "heldout.csv.gz"):
        checked(folder / name, expected[name])
    archive = json.loads((folder / "partitions.json").read_bytes())
    with OLD.open() as source:
        old = list(csv.DictReader(source))
    with NEW.open() as source:
        new = list(csv.DictReader(source))
    if len(old) != 180 or len(new) != 206 or len({r["EvidenceID"] for r in new}) != 206:
        raise ValueError("Unexpected survey identities")
    for row_id, prior in enumerate(old, 2):
        current = new[row_id-2]
        if (prior["Kind"] != "measurement" or current["Reported_lower_limit_cm"]
                or any(prior[key] != current[key] for key in prior)):
            raise ValueError(f"Different field record at {row_id}")
    return archive


def arms(folder):
    check_engine()
    archive = matched_inputs(folder)
    old, _ = trial.read_observations(OLD)
    actual = {}
    for meta, mode, name, train, test in trial.subjects(INPUTS, SLUG):
        if name == "all":
            continue
        signed = archive[name]
        if train.row_ids.tolist() != signed["train"] or test.row_ids.tolist() != signed["test"]:
            raise ValueError(f"Changed released 206 partition {name}")
        keep = np.isin(train.row_ids, old.row_ids)
        if not np.array_equal(keep, ~(train.censored | train.reported_minimum)):
            raise ValueError("The revision has changed the legacy membership")
        restricted = train.subset(keep)
        same = old.subset(np.isin(old.row_ids, train.row_ids))
        for key in vars(same):
            if not np.array_equal(getattr(restricted, key), getattr(same, key), equal_nan=True):
                raise ValueError(f"Legacy {key} changed in {name}")
        actual[name] = int((~keep).sum())
        if actual[name] != ADDITIONS[name]:
            raise ValueError(f"Unexpected additions in {name}")
        yield meta, mode, name, restricted, train, test
    if actual != ADDITIONS or set(actual) != set(archive):
        raise ValueError("Missing split")


def identity(meta, mode, name, train, test, *, reduced):
    info = trial.identity(SLUG, meta, mode, "point", 12, name, train, test)
    if reduced:
        info.update(fixed_mask_protocol=PROTOCOL, legacy_input=BASELINE,
                    legacy_arm_code=trial.digest(Path(__file__).read_bytes()))
    return info


def run(args):
    if args.cpu_seconds:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard != resource.RLIM_INFINITY and args.cpu_seconds > hard:
            raise ValueError("The requested budget exceeds the environment's hard limit")
        resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, hard))
    entries = list(arms(args.archive))
    maximum = 0.
    for meta, mode, name, reduced, full, test in entries:
        info = identity(meta, mode, name, reduced, test, reduced=True)
        path = args.output / (name + ".json.gz")
        if args.plan:
            print(name, len(reduced.xy), len(full.xy), len(test.xy), info["continuation"], flush=True)
            continue
        if path.exists() or args.verify:
            result = trial.load(path, info, test)
            print(name, "verified", result["checks"]["passed"], flush=True)
            continue
        if args.cpu_seconds and time.process_time()+max(60., 2*maximum) >= args.cpu_seconds:
            raise RuntimeError(f"Insufficient CPU budget to start {name}, earlier completions preserved")
        start = time.process_time()
        result = trial.compute(info, meta, reduced, test)
        check_engine()
        if identity(meta, mode, name, reduced, test, reduced=True) != info:
            raise ValueError("Experiment changed during the fit")
        trial.save(path, info, result, test)
        duration = time.process_time() - start
        maximum = max(duration, maximum)
        print(name, result["checks"], f"{duration:.2f} CPU s, {time.process_time():.2f} cumulative", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-seconds", type=int, help="Optional run budget, using the process CPU clock")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true", help="Require and verify existing signed results")
    action.add_argument("--plan", action="store_true", help="Display the two training sizes without fitting")
    run(parser.parse_args())
