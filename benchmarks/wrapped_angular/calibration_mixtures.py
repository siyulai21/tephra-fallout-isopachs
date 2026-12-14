"""Run the registered annular study after validating the analytical controls."""

import argparse
import json
from pathlib import Path
import platform
from time import process_time

import numpy as np
import scipy

from .calibration_mixture_bounds import require
from .calibration_mixture_checks import classification, trace
from .calibration_mixture_inputs import PLAN, controls, roster
from .calibration_mixture_solver import solve
from .calibration_runs import digest, write_json
from .calibration_snapshots import CANDIDATE, EXPECTED, check_loaded


REGISTRATION = "a31aedbb88b2bc0497cf79e8cadfad9219c115c7"


def protocol():
    here = Path(__file__)
    scripts = [here]+[here.with_name(f"calibration_{name}.py") for name in (
        "design", "mixture_bounds", "mixture_inputs", "mixture_checks", "mixture_solver")]
    return dict(protocol=PLAN, registered=REGISTRATION, reference=CANDIDATE, reference_sha256=EXPECTED[CANDIDATE],
                scripts={path.name: digest(path) for path in scripts})


def start(work):
    check_loaded(CANDIDATE)
    tests = controls()
    cases = list(roster(tests["cases"]))
    require(len(cases) == len({name for name, *_ in cases}) == 288, "Incomplete or duplicated problems")
    environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    header = dict(identity=protocol(), tests=tests, environment=environment)
    work.mkdir(parents=True, exist_ok=True)
    file = work/"inputs.json"
    if file.exists():
        require(header == json.loads(file.read_text()), "Changed analytical inputs or engine")
    else:
        write_json(file, header)
    print("Verified", len(cases), "inputs over", len(tests["rings"]), "analytical rings.", flush=True)
    return cases, digest(file)


def run(work):
    cases, identity = start(work)
    signature = protocol()
    for i, (name, header, problem) in enumerate(cases):
        path = work/(name+".json")
        base = dict(key=name, header=header, input_sha256=identity)
        if path.exists():
            result = json.loads(path.read_text())
            require(all(result[k] == v for k, v in base.items()), "Different recovered problem")
            continue
        begin = process_time()
        record = dict(base)
        try:
            record["trace"] = solve(problem)
            check, _ = trace(problem, record["trace"])
            scalar = classification(header, check)
            record["check"] = dict(**check, true_total=scalar)
        except (ArithmeticError, AssertionError, ValueError, RuntimeError) as exc:
            record["failure"] = f"{type(exc).__name__}: {exc}"
        require(protocol() == signature and digest(work/"inputs.json") == identity, "Changed mixture study")
        write_json(path, record)
        print(f"{i+1}/288", name, record.get("failure", "complete"),
              "CPU s", round(process_time()-begin, 3), flush=True)
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--controls", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.controls:
        start(args.work)
    else:
        run(args.work)
