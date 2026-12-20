"""Reconstruct primary tephra fallout with wrapped angular covariance."""

import argparse
from pathlib import Path
import sys

from .core.catalog import resolve_dataset
from .core.numerics import BACKENDS, REFERENCE
from .models.wrapped_angular.geometry import CROSSWIND_POLAR, DEFAULT_CONTINUATION, LOCAL_MODES, SECTOR, TWO_REACH
from .models.wrapped_angular.packet import FAMILY


def fit_arguments(parser):
    parser.add_argument("csv", help="Catalogued eruption or an observations CSV")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", help="Report and figure title")
    parser.add_argument("--resume", action="store_true", help="Reuse a verified matching fit and volume receipt")
    parser.add_argument("--numerics", choices=tuple(BACKENDS), default=REFERENCE,
                        help="Numerical implementation of the same model (default: %(default)s)")
    parser.add_argument("--archives", type=Path, help="Audited archive inventory for conditional predictions")
    parser.add_argument("--geometry", choices=(FAMILY,), help=argparse.SUPPRESS)
    parser.add_argument("--transport", "--wrapped-continuation", choices=(CROSSWIND_POLAR, *LOCAL_MODES, SECTOR, TWO_REACH),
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
    commands.add_parser("methods", help="Show the repository's reconstruction method")
    if argv and not argv[0].startswith("-") and argv[0] not in {"fit", "global", "compare", "volumes", "methods"}:
        argv.insert(0, "compare")
    args = parser.parse_args(argv)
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
        print(f"{FAMILY}  ·  All-site wrapped angular covariance with all-bearing continuation")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
