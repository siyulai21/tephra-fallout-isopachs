"""Run the Mount St Helens two-station design under the original partial-section engine."""

import argparse
from pathlib import Path

import numpy as np

from . import partial_trial as trial

CASE = "mount-st-helens-1980"
LAWS = ("point", "threshold", "uniform", "high")
MODULES = {
    "partial_trial.py": "99009f4920af838e389b68b85f766ce1d77f62badd278f75d23743410a09706e",
    "partial_exposure.py": "1724b0863993ff8146d52f24daee7d5380b06650bc4a5c75c32e791d49a2c626",
}
VISITS = {"jd1": (96,), "jd21": (115,), "neither": (), "both": (96, 115)}


def require(assertion, message):
    if not assertion:
        raise ValueError(message)


def sets(rows, geo, outer):
    """Derive the shared training and validation populations before any model evaluation."""
    original = set(rows)
    train, test = map(set, geo)
    baseline, distal = map(set, outer)
    require(len(rows) == len(original) == 206, "Incorrect roster")
    require(
        train.isdisjoint(test)
        and train | test == original
        and baseline.isdisjoint(distal)
        and baseline | distal == original,
        "Unassigned or repeated observations",
    )
    require(train - baseline == {115} and baseline - train == {96}, "Wrong station contrast")
    require(len(train & baseline) == 153 and len(test & distal) == 51, "Unexpected sizes")
    for name, additional in VISITS.items():
        chosen = train & baseline | set(additional)
        yield name, [int(i) for i in rows if i in chosen], [int(i) for i in rows if i in test & distal]


def subjects(folder):
    parts = {
        name: (meta, mode, train, test) for meta, mode, name, train, test in trial.subjects(folder, CASE)
    }
    meta, mode, data, _ = parts["all"]
    require(mode == "crosswind-polar", "Unexpected continuation")

    def split(name):
        return [a.row_ids.tolist() for a in parts[name][-2:]]

    ids = data.row_ids
    for name, train, target in sets(ids.tolist(), split("geographic-3"), split("distal-0")):
        source = data.subset(np.flatnonzero(np.isin(ids, train)))
        held = data.subset(np.flatnonzero(np.isin(ids, target)))
        require(source.row_ids.tolist() == train and held.row_ids.tolist() == target, "Changed ordering")
        require(source.reported_minimum.sum() == 20 and source.interval.sum() == 6, "Changed qualifications")
        require(not (held.reported_minimum | held.interval | held.censored).any(), "Measured beds only")
        yield meta, mode, name, source, held


def run(args):
    script = Path(__file__)
    worker = trial.digest(script.read_bytes())
    require(trial.engine_sha256() == trial.ENGINE, "Use the 5570b366 engine")
    for meta, mode, name, train, target in subjects(args.inputs):
        for law in LAWS:
            if (args.law and args.law != law) or (args.include and args.include != name):
                continue

            def identity():
                state = trial.identity(CASE, meta, mode, law, 12, name, train, target)
                require(state["study"] == MODULES, "Wrong original study code")
                state["worker"] = worker
                return state

            info = identity()
            path = args.output / (name + "-" + law + ".json.gz")
            if args.preflight:
                print(name, law, len(train.xy), len(target.xy), trial.digest(trial.canonical(info)))
                continue
            if args.verify or path.exists():
                result = trial.load(path, info, target)
            else:
                result = trial.compute(info, meta, train, target)
                require(
                    trial.engine_sha256() == trial.ENGINE
                    and info == identity()
                    and trial.digest(script.read_bytes()) == worker,
                    "Changed study code",
                )
                trial.save(path, info, result, target)
            print(name, law, "passed" if result["checks"]["passed"] else "warning", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("data/inputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--law", choices=LAWS)
    parser.add_argument("--include", choices=tuple(VISITS))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--verify", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
