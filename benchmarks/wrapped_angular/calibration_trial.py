"""Run the frozen synthetic experiments sequentially and resume matching receipts."""

import argparse
from pathlib import Path

from .calibration_design import ARMS, LATITUDE, MODES, cases, probes, verify_design
from .calibration_inputs import read
from .calibration_runs import run_once, setup_run


def experiment(output, modes=MODES, arms=ARMS, frozen=None):
    if frozen is None:
        verify_design()
        xy, _ = probes()
        trials = list(cases())
    else:
        trials, xy, _ = read(frozen)
    signatures = {mode: setup_run(output / mode, mode) for mode in modes}
    for arm in arms:
        for name, _, _, treatment, data in trials:
            if treatment != arm:
                continue
            for mode in modes:
                run_once(output / mode, name, data, LATITUDE, mode, signatures[mode], xy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--inputs", type=Path, help="Use the exact archived trial arrays")
    args = parser.parse_args()
    experiment(args.output, args.modes, args.arms, args.inputs)
