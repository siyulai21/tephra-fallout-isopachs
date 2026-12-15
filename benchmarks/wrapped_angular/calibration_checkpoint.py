"""Verify prospective checkpoints without computing or displaying their accuracy against truth."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import stat
from zipfile import ZipFile

import numpy as np

from .calibration_design import ARMS, FIELDS, LATITUDE, MODES, SEEDS
from .calibration_inputs import read
from .calibration_receipts import check_receipt, replay, require
from .calibration_runs import STUDY, digest

# All prospective modes use the same candidate-enabled numerical code at 8d94fc05.
# The runtime is separately required to agree across a single experiment.
SIGNATURE = "697c9890a1c2671d160124b17717ee1a9661892f2f00e79cae7e5c805d869285"
# Only the historical local-direction replay uses 61df518f. All its challengers
# and all prospective fits, including local-direction, use the newer signature.
HISTORICAL_BASE = "249fac6efdab06c482df17f9b8d0b2f156072c84e0a83622cfd0e01edad45e1e"


def check_engine(raw, mode, *, historical=False):
    meta = json.loads(raw)
    require(meta.pop("transport") == mode, "Mislabeled prospective model")
    model = {k: meta[k] for k in ("model_sha256", "numerical_checks_sha256")}
    expected = HISTORICAL_BASE if historical and mode == MODES[0] else SIGNATURE
    require(sha256(json.dumps(model, sort_keys=True).encode()).hexdigest() == expected,
            "Different numerical code from the registered challenge")
    return meta


def regular(path):
    """A dangling link is occupied. Refuse links, devices and directories before reading."""
    try:
        kind = path.lstat().st_mode
    except FileNotFoundError:
        return False
    require(stat.S_ISREG(kind), f"Expected a regular file at {path}")
    return True


def inspect(folder, mode, name, data, xy, signature):
    """The receipt is the completion marker. A lone array may be in flight or interrupted."""
    receipt, archive = (folder / f"{name}.{suffix}" for suffix in ("json", "npz"))
    if not regular(receipt):
        return "partial" if regular(archive) else "pending"
    report = json.loads(receipt.read_text())
    require(regular(archive) and digest(archive) == report["archive_sha256"], f"Damaged arrays at {archive}")
    with np.load(archive, allow_pickle=False) as arrays:
        check_receipt(report, arrays, data, LATITUDE, mode, signature, xy)
        check_forecasts(arrays["log_cm"])
    return "passed" if report["passed"] else "warning"


def check_forecasts(log_cm):
    require(np.isfinite(log_cm).all() and np.all(np.diff(log_cm, axis=0) >= 0.),
            "Invalid thickness quantiles at checkpoint")


def require_restored(root):
    """A failed installation can leave valid-looking mode folders. Reject even a broken link."""
    try:
        (root / ".INCOMPLETE").lstat()
    except FileNotFoundError:
        return
    raise ValueError("Interrupted restore. Use a fresh destination.")


def progress(root, release=False):
    require_restored(root)
    require(not root.is_symlink(), "Expected a separate study folder")
    source = (root if release else STUDY / "synthetic") / "inputs.npz"
    require(regular(source), "Missing trial inputs")
    trials, xy, _ = read(source)
    expected = {name: arm for name, _, _, arm, _ in trials}
    runtime = None
    groups = {(mode, arm): Counter() for mode in MODES for arm in ARMS}
    for mode in MODES:
        folder = root / mode
        if release:
            package = root / f"{mode}.zip"
            require(regular(package), "Missing model bundle")
            with ZipFile(package) as bundle:
                engine = bundle.read("engine.json")
        else:
            require(not folder.is_symlink(), "Expected a separate mode directory")
            names = {p.stem for p in folder.glob("*") if p.suffix in (".npz", ".json") and p.name != "engine.json"}
            require(names <= set(expected), f"Extra fit outputs in {folder}")
            path = folder / "engine.json"
            if not regular(path):
                require(not names, f"Missing engine record at {path}")
                for arm in expected.values():
                    groups[mode, arm]["pending"] += 1
                continue
            engine = path.read_bytes()
        current = check_engine(engine, mode)
        require(runtime is None or runtime == current, "Mixed runtimes across prospective modes")
        runtime = current
        if release:
            series = [(name, data) for name, _, _, _, data in trials]
            for name, report, arrays in replay(package, series, LATITUDE, mode, xy):
                check_forecasts(arrays["log_cm"])
                groups[mode, expected[name]]["passed" if report["passed"] else "warning"] += 1
        else:
            signature = sha256(engine).hexdigest()
            for name, _, _, arm, data in trials:
                state = inspect(folder, mode, name, data, xy, signature)
                groups[mode, arm][state] += 1
    return groups


def require_complete(root, *, release=False):
    """Check all forecasts, identities and fit statuses before revealing any scores."""
    groups = progress(root, release=release)
    totals = sum(groups.values(), Counter())
    done = totals["passed"] + totals["warning"]
    require(done == totals.total() == 252, "Unverified or incomplete prospective experiment")


def show(groups):
    states = ("passed", "warning", "partial", "pending")
    print(f"{'Model':24} {'Survey arm':16}", *(f"{s:>8}" for s in states))
    for (mode, arm), counts in groups.items():
        print(f"{mode:24} {arm:16}", *(f"{counts[s]:8}" for s in states))
    totals = sum(groups.values(), Counter())
    done = totals["passed"] + totals["warning"]
    print(f'{done}/{totals.total()} verified fits, including {totals["warning"]} with numerical warnings.')
    return done == totals.total()


def pending_choice(root, groups):
    """One missing identity in the trial order. This does not reserve work or detect live fits."""
    choice = None
    states = {(mode, arm): Counter() for mode in MODES for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            for shape in FIELDS:
                name = f"{shape}-{seed}-{arm}"
                for mode in MODES:
                    folder = root / mode
                    array, receipt = (folder / f"{name}.{ext}" for ext in ("npz", "json"))
                    if regular(receipt):
                        states[mode, arm]["done"] += 1
                    elif regular(array):
                        states[mode, arm]["partial"] += 1
                    else:
                        states[mode, arm]["pending"] += 1
                        if choice is None:
                            choice = f"--arms {arm} --surveys {name} --modes {mode}"
    for key, count in states.items():
        original = groups[key]
        require(count == Counter(done=original["passed"] + original["warning"],
                                 pending=original["pending"], partial=original["partial"]),
                "Checkpoint changed during the missing-identity check")
    return choice


def main():
    from .calibration_private_cli import private_call

    parser = argparse.ArgumentParser(description=__doc__)
    status = parser.add_mutually_exclusive_group(required=True)
    status.add_argument("--run", type=Path, help="Prospective scratch folder, possibly incomplete")
    status.add_argument("--release", type=Path, help="Finished archive with inputs.npz and all three ZIP files")
    parser.add_argument("--complete", action="store_true", help="Require every fit, including provisional fits")
    parser.add_argument("--next", action="store_true", help="Suggest one missing identity on a quiet --run tree")
    args = parser.parse_args()
    root = args.release or args.run
    if args.next and args.release:
        parser.error("--next requires --run")
    if not root.is_dir():
        parser.error("Missing study folder")
    groups = private_call(parser, progress, root, release=bool(args.release))
    complete = show(groups)
    if args.next:
        choice = private_call(parser, pending_choice, root, groups)
        if choice is not None:
            print("Missing identity only. Check for other workers before assigning:", choice)
        else:
            print("No pending identity without an array or receipt.")
    if args.complete and not complete:
        parser.error("Prospective checkpoint is incomplete")


if __name__ == "__main__":
    main()
