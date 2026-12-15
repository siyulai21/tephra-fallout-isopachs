"""Run the frozen synthetic experiments sequentially and resume matching receipts."""

import argparse
from pathlib import Path

from .calibration_checkpoint import require_restored
from .calibration_design import ARMS, LATITUDE, MODES, cases, probes, verify_design
from .calibration_inputs import read
from .calibration_storage import run_once, setup_run
from .calibration_snapshots import CANDIDATE, check_loaded


def assignments(trials, arms=ARMS, surveys=None):
    """Take a named subset of the fixed arm order without changing any trial inputs."""
    if not arms or not set(arms) <= set(ARMS) or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct registered survey arms")
    ordered = [(name, data) for arm in arms for name, _, _, treatment, data in trials if treatment == arm]
    if surveys is None:
        return ordered
    names = set(surveys)
    if not names or len(names) != len(surveys):
        raise ValueError("Expected distinct survey names")
    missing = names.difference(name for name, _ in ordered)
    if missing:
        raise ValueError(f"Survey outside the selected arms or frozen design: {sorted(missing)}")
    return [(name, data) for name, data in ordered if name in names]


def experiment(output, modes=MODES, arms=ARMS, frozen=None, surveys=None):
    require_restored(output)
    if not modes or not set(modes) <= set(MODES) or len(set(modes)) != len(modes):
        raise ValueError("Choose distinct registered models")
    check_loaded(CANDIDATE)
    if frozen is None:
        verify_design()
        xy, _ = probes()
        trials = list(cases())
    else:
        trials, xy, _ = read(frozen)
    jobs = assignments(trials, arms, surveys)
    signatures = {mode: setup_run(output / mode, mode) for mode in modes}
    for name, data in jobs:
        for mode in modes:
            run_once(output / mode, name, data, LATITUDE, mode, signatures[mode], xy)
    check_loaded(CANDIDATE)


def main():
    from .calibration_private_cli import private_call

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--surveys", nargs="+", help="Only these registered survey names, within the selected arms")
    parser.add_argument("--inputs", type=Path, help="Use the exact archived trial arrays")
    args = parser.parse_args()
    private_call(parser, experiment, args.output, args.modes, args.arms, args.inputs, args.surveys)
    print("Selected trial tasks finished. Verify the worker folder with calibration_checkpoint.")


if __name__ == "__main__":
    main()
