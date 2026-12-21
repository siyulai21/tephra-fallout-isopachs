"""Reconstruct primary tephra fallout and compare model predictions."""

import argparse
from pathlib import Path
import sys

from .core.catalog import datasets, resolve_dataset
from .models import registry, with_transport
from .core.numerics import BACKENDS, REFERENCE, using_numerics
from .models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, DEFAULT_CONTINUATION, LOCAL_MODES, LOCALIZED_MODES, TWO_REACH,
)
from .models.wrapped_angular.packet import FAMILY
from .models.wrapped_angular.reach import TREND


def fit_arguments(parser):
    parser.add_argument("csv", help="Catalogued eruption or an observations CSV")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", help="Report and figure title")
    parser.add_argument("--resume", action="store_true", help="Reuse a verified matching fit and volume receipt")
    parser.add_argument("--numerics", choices=tuple(BACKENDS), default=REFERENCE,
                        help="Numerical implementation of the same model (default: %(default)s)")
    parser.add_argument("--archives", type=Path, help="Audited archive inventory for conditional predictions")
    parser.add_argument("--geometry", choices=(FAMILY,), help=argparse.SUPPRESS)
    parser.add_argument("--transport", "--wrapped-continuation", choices=(CROSSWIND_POLAR, *LOCAL_MODES, TWO_REACH),
                        default=DEFAULT_CONTINUATION, help="Regional transport continuation (default: %(default)s)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    fit_arguments(commands.add_parser("fit", aliases=["global"], help="Fit the whole-Earth fallout model"))
    fit_arguments(commands.add_parser("compare", help="Fit the model under the original output layout"))
    volumes = commands.add_parser("volumes", help="Recalculate four bulk volumes from an existing wrapped fit")
    volumes.add_argument("csv", help="Registered eruption or original observations CSV")
    volumes.add_argument("--fit", required=True, type=Path, help="Directory containing the wrapped posterior")
    volumes.add_argument("--output", type=Path, help="Defaults to volume-methods under the fit")
    models = registry()
    commands.add_parser("methods", help="List prediction models")
    bench = commands.add_parser("benchmark", help="Compare fresh model fits on common buffered holdouts")
    bench.add_argument("--model", choices=tuple(models), action="append",
                       help="Repeat to select models (default all, or wrapped alone with --transport)")
    bench.add_argument("--case", action="append", help="Repeat a catalogue slug (default all eruptions)")
    bench.add_argument("--reference", type=Path, help="Verify split identities against a checkout's eruptions directory")
    bench.add_argument("--output", type=Path, required=True, help="New fold-score CSV")
    view = commands.add_parser("review", help="Compare all-site contours with the published wrapped grid")
    view.add_argument("case", help="Catalogue slug")
    view.add_argument("--model", choices=tuple(models), required=True)
    view.add_argument("--numerics", choices=tuple(BACKENDS), default=REFERENCE,
                      help="Numerical backend for the candidate (use accelerated to match benchmark)")
    view.add_argument("--reference", type=Path, default=Path("eruptions"))
    view.add_argument("--output", type=Path, required=True, help="Parent for a new case directory")
    for command in (bench, view):
        command.add_argument("--transport", choices=(*LOCALIZED_MODES, TREND),
                             help="Experimental transport (transport-trend requires angular-reach)")
    if argv and not argv[0].startswith("-") and argv[0] not in commands.choices:
        argv.insert(0, "compare")
    args = parser.parse_args(argv)
    if args.command in ("benchmark", "review") and args.transport:
        keys = (args.model or [FAMILY]) if args.command == "benchmark" else [args.model]
        try:
            models = {key: with_transport(models[key], args.transport) for key in keys}
        except ValueError as exc:
            parser.error(str(exc))
    if args.command in ("fit", "global", "compare"):
        from .models.wrapped_angular.report import wrapped_dataset

        output = args.output / FAMILY if args.command == "compare" else args.output
        wrapped_dataset(
            resolve_dataset(args.csv), output, name=args.name, resume=args.resume,
            archives=args.archives, continuation=args.transport, numerics=args.numerics,
        )
    elif args.command == "volumes":
        from .thickness_area.estimates import calculate

        output = args.output or args.fit / "volume-methods"
        rows = calculate(resolve_dataset(args.csv), args.fit, output)
        print(rows.loc[rows.principal, ["method", "volume_km3", "screen"]].to_string(index=False))
    elif args.command == "methods":
        for model in models.values():
            print(f"{model.name}  ·  {model.description}")
    elif args.command == "benchmark":
        from .models.benchmark import benchmark

        selected = [models[name] for name in dict.fromkeys(args.model or models)]
        print(benchmark(selected, args.output, args.case, args.reference).to_string())
    elif args.command == "review":
        from .models.review import review

        records = {r["slug"]: r for r in datasets()}
        if args.case not in records:
            parser.error("Unknown eruption slug")
        with using_numerics(args.numerics):
            report = review(records[args.case], models[args.model], args.reference, args.output)
        if "crosswind_support" in report:
            counts = report["crosswind_support"]
            state = "Narrow transport active" if counts["active"] else "Original Angular Reach retained"
            if counts.get("trend_active"):
                state = "Broad transport trend active"
            print(f"{state} with {counts['distal_centres']} distal and {counts['inner_centres']} inner "
                  f"crosswind centres on {counts['bearings']} map bearings")
        for name in ("Published wrapped", models[args.model].name):
            peak = report[name]["grid_peak"]
            print(f"{name} grid peak {peak['cm']:.3g} cm at {peak['radius_km']:.3g} km from vent, "
                  f"{peak['nearest_km']:.3g} km from nearest fitted row")
        print("Diagnostic only. Inspect comparison.png and the survey, gaps and conflicts in support.json.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
