"""Reconstruct primary tephra fallout and compare model predictions."""

import argparse
from pathlib import Path
import sys

from .core.catalog import datasets, resolve_dataset
from .models import SMOOTH_NARROW, TRANSPORT_TREND, reference_models, registry, with_transport
from .core.numerics import BACKENDS, REFERENCE, using_numerics
from .models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, DEFAULT_CONTINUATION, LOCAL_MODES, LOCALIZED_MODES, NARROW, TWO_REACH,
)
from .models.wrapped_angular.packet import FAMILY
from .models.wrapped_angular.reach import TREND, FAMILY as ANGULAR
from .publication import MODEL, PROTOCOLS, SECONDARY


def fit_arguments(parser):
    parser.add_argument("csv", help="Catalogued eruption or an observations CSV")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", help="Report and figure title")
    parser.add_argument("--resume", action="store_true", help="Reuse a verified matching fit and volume receipt")
    parser.add_argument("--model", choices=(*PROTOCOLS, FAMILY, ANGULAR),
                        help=f"Publication model (default {MODEL}). Second choice {SECONDARY}")
    parser.add_argument("--numerics", choices=tuple(BACKENDS),
                        help="Default accelerated for the primary model, reference for historical wrapped fits")
    parser.add_argument("--archives", type=Path, help="Audited archive inventory for conditional predictions")
    parser.add_argument("--geometry", choices=(FAMILY,), help=argparse.SUPPRESS)
    parser.add_argument("--transport", "--wrapped-continuation", choices=(CROSSWIND_POLAR, *LOCAL_MODES, TWO_REACH, TREND),
                        help="For Angular Reach specify its model explicitly. Bare narrow-transport selects wrapped")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    fit_arguments(commands.add_parser("fit", aliases=["global"], help="Fit the whole-Earth fallout model"))
    fit_arguments(commands.add_parser("compare", help="Fit the model under the original output layout"))
    volumes = commands.add_parser("volumes", help="Recalculate bulk volumes from a verified fit")
    volumes.add_argument("csv", help="Registered eruption or original observations CSV")
    volumes.add_argument("--fit", required=True, type=Path, help="Directory containing the primary or historical fit")
    volumes.add_argument("--output", type=Path, help="Defaults to volume-methods under the fit")
    sections = commands.add_parser("sections", help="Reconstruct registered section and joint SPS fields")
    sections.add_argument("slug", help="Eruption slug in the catalogue")
    sections.add_argument("--known-beds", action="store_true", default=True,
                          help="Account for sparse beds in joint SPS (included by default)")
    sections.add_argument("--axial-support", choices=("geometry", "conditioned", "weighted", "directional"),
                          help="Experiment with directional support for segmented extrapolation")
    sections.add_argument("--output", type=Path, required=True, help="Empty or new directory")
    joint = commands.add_parser("joint", help="Develop a joint field from a phase register")
    joint.add_argument("source", help="Slug with registered phases_file or source phase CSV")
    joint.add_argument("--phases", required=True, nargs="+", help="Disjoint phase names in the target")
    joint.add_argument("--exclude", action="append", default=[], help="Omit an alternative EvidenceID")
    joint.add_argument("--minimum-section", action="append", default=[],
                       help="Use unresolved disjoint beds once as an audited whole-deposit minimum")
    joint.add_argument("--undifferentiated-as-total", action=argparse.BooleanOptionalAction, default=True,
                       help="Use standalone undifferentiated beds as totals by default. "
                            "Preserve bounds. Exclude known partial beds first")
    joint.add_argument("--latent-phase", metavar="NAME",
                       help="Infer one additional fallout package through the same sum constraints")
    joint.add_argument("--sequence-fit", type=Path, help="Verified whole-sequence fit for sparse phases")
    joint.add_argument("--sequence-input", help="Matching whole-sequence slug or survey CSV")
    joint.add_argument("--fixed-total", action="store_true",
                       help="Always partition the sequence fit, even with sufficient phase data")
    joint.add_argument("--ghost", help="Name in --phases lacking direct readings, given a 10%% prior share")
    joint.add_argument("--from-sections", action="store_true",
                       help="Fit one sequence constraint per disjoint SectionID, then estimate its shares")
    joint.add_argument("--phase-shapes", action="store_true",
                       help="Use Regional Reach with --from-sections and calibrate independent "
                            "phase shapes. Leave unsupported units unmapped")
    joint.add_argument("--phase-flanks", action="store_true",
                       help="Guard phase shapes against unsupported lateral spread after calibration")
    joint.add_argument("--phase-transport", action="store_true",
                       help="Allow smooth changes of dispersal direction with distance on supported "
                            "phase and excess fields. Requires --phase-shapes and --phase-flanks")
    joint.add_argument("--phase-core", action="store_true",
                       help="Test a broader crest on well sampled narrow plumes with --phase-transport")
    joint.add_argument("--excess-continuation", action="store_true",
                       help="Add a tail sensitivity to --unresolved-ash with --phase-transport")
    joint.add_argument("--unresolved-ash", action="store_true",
                       help="Allow a remainder and compare two conditional unassigned fallout fits "
                            "with --phase-shapes. Does not establish a source mechanism")
    flank = joint.add_mutually_exclusive_group()
    flank.add_argument("--crosswind", action="store_true",
                       help="Apply experimental crosswind thinning when fitting new fields")
    flank.add_argument("--regional-flanks", action="store_true",
                       help="Use stronger supported flank thinning for new fields and split lobes")
    joint.add_argument("--proximal-shares", action="store_true",
                       help="Allow a local near-vent contrast when partitioning a fixed total")
    joint.add_argument("--split-lobes", nargs=4, metavar=("UNIT", "BISECTOR_DEG", "CW", "CCW"),
                       help="Test two hypothetical lobes through a single pooled observation operator")
    joint.add_argument("--output", required=True, type=Path)
    active = registry()
    models = registry(*reference_models())
    commands.add_parser("methods", help="List prediction models")
    bench = commands.add_parser("benchmark", help="Compare fresh model fits on common buffered holdouts")
    bench.add_argument("--model", choices=tuple(models), action="append",
                       help="Repeat to select methods or references (default the active methods)")
    bench.add_argument("--case", action="append", help="Repeat a catalogue slug (default all eruptions)")
    bench.add_argument("--reference", type=Path, help="Verify split identities against a checkout's eruptions directory")
    bench.add_argument("--output", type=Path, required=True, help="New fold-score CSV")
    view = commands.add_parser("review", help="Compare all-site contours with a reference field")
    view.add_argument("case", help="Catalogue slug")
    view.add_argument("--model", choices=tuple(models), required=True)
    view.add_argument("--numerics", choices=tuple(BACKENDS), default="accelerated",
                      help="Numerical backend for the candidate (use accelerated to match benchmark)")
    view.add_argument("--baseline", choices=(*PROTOCOLS, FAMILY, ANGULAR), default=MODEL,
                      help="Signed catalogue grid or original Angular Reach (default %(default)s)")
    view.add_argument("--reference", type=Path, default=Path("eruptions"))
    view.add_argument("--output", type=Path, required=True, help="Parent for a new case directory")
    for command in (bench, view):
        command.add_argument("--transport", choices=(*LOCALIZED_MODES, TREND),
                             help="Transport override for a base model (transport-trend requires angular-reach)")
    if argv and not argv[0].startswith("-") and argv[0] not in commands.choices:
        argv.insert(0, "compare")
    args = parser.parse_args(argv)
    if args.command in ("benchmark", "review") and args.transport:
        keys = (args.model or [ANGULAR if args.transport == TREND else FAMILY]) if args.command == "benchmark" else [args.model]
        try:
            models = {key: with_transport(models[key], args.transport) for key in keys}
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "sections":
        from .joint_sps.export import export
        try:
            result = export(args.slug, args.output, known_beds=args.known_beds,
                            axial_support=args.axial_support)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        if args.axial_support:
            print(f"Experimental axial support ({args.axial_support})")
        if sparse := result["update"].get("joint", {}).get("sparse"):
            print(sparse["scope"])
        for key, volume in result["volumes_km3"].items():
            print(f"{key}  {volume:.6g} km³")
        return
    if args.command == "joint":
        from .models.joint_review import run
        with using_numerics("accelerated"):
            try:
                result = run(args.source, args.phases, args.output, exclude=args.exclude,
                             minimum_sections=args.minimum_section,
                             undifferentiated_as_total=args.undifferentiated_as_total,
                             latent_phase=args.latent_phase, sequence_fit=args.sequence_fit,
                             sequence_input=args.sequence_input, fixed_total=args.fixed_total,
                             ghost=args.ghost, from_sections=args.from_sections, use_crosswind=args.crosswind,
                             split_lobes=args.split_lobes, regional=args.regional_flanks,
                             proximal=args.proximal_shares, phase_shapes=args.phase_shapes,
                             phase_flanks=args.phase_flanks, unresolved_ash=args.unresolved_ash,
                             phase_transport=args.phase_transport, phase_core=args.phase_core,
                             excess_continuation=args.excess_continuation)
            except (ValueError, FileNotFoundError) as exc:
                parser.error(str(exc))
        if "budget" in result:
            v = result["budget"]
            if "comparison" in result:
                print("Sensitivity only. Original phase predictions are retained alongside "
                      "scenario_phase_log10_cm. Use sequence_log10_cm for totals.")
            print(f"Development sequence {v['sequence_km3']:.5g} km³. "
                  f"Mapped phases {sum(v['mapped_km3'].values()):.5g} km³. "
                  f"Unmapped {len(result['withheld'])}. Inspect the difference in {args.output}")
            return
        if result.get("partition"):
            print("Using fixed sequence fractions.", result["partition"]["reason"])
        assumed = result.get("section_fit", {}).get("assumed", result["assumed_totals"])
        print(f"Development sum {result['total_km3']:.5g} km³. "
              f"Assumed {len(assumed)} total(s). "
              f"Unassigned to phases {len(result['unresolved'])}. Inspect every phase in {args.output}")
        return
    if args.command in ("fit", "global", "compare"):
        from .models.wrapped_angular.report import wrapped_dataset

        from .publication.packet import fit_dataset

        if args.model == ANGULAR and args.transport not in (TREND, NARROW):
            parser.error("Use review for plain angular-reach, or choose transport-trend or narrow-transport")
        if args.model in PROTOCOLS:
            method = args.model
        elif args.transport == TREND:
            method = TRANSPORT_TREND
        elif args.model == ANGULAR and args.transport == NARROW:
            method = SMOOTH_NARROW
        else:
            method = MODEL
        angular = (args.model in (*PROTOCOLS, ANGULAR) or args.transport == TREND or
                   (args.command != "compare" and not (args.geometry or args.transport or args.model)))
        mode = {TRANSPORT_TREND: TREND, SMOOTH_NARROW: NARROW}.get(method)
        if angular and (args.geometry or args.model == FAMILY or args.transport not in (None, mode)):
            parser.error("Conflicting primary and wrapped model options")
        folder = method if angular else FAMILY
        output = args.output / folder if args.command == "compare" else args.output
        common = dict(name=args.name, resume=args.resume, archives=args.archives)
        path = resolve_dataset(args.csv)
        if angular:
            fit_dataset(path, output, method=method, numerics=args.numerics or "accelerated", **common)
        else:
            if (output / "artifacts.json").is_file():
                from .visualization.deposit import read_json
                if read_json(output / "artifacts.json")["identity"].get("model") in PROTOCOLS:
                    parser.error("Preserve the Angular Reach edition and use a fresh wrapped destination")
            wrapped_dataset(path, output, continuation=args.transport or DEFAULT_CONTINUATION,
                            numerics=args.numerics or REFERENCE, **common)
    elif args.command == "volumes":
        from .visualization.deposit import read_json

        if read_json(args.fit / "artifacts.json")["identity"].get("model") in PROTOCOLS:
            from .publication.packet import calculate
        else:
            from .thickness_area.estimates import calculate

        output = args.output or args.fit / "volume-methods"
        rows = calculate(resolve_dataset(args.csv), args.fit, output)
        selected = rows.get("selected_band", rows.principal)
        print(rows.loc[selected, ["method", "volume_km3", "screen", "principal"]].to_string(index=False))
    elif args.command == "methods":
        for model in active.values():
            print(f"{model.name}  ·  {model.description}")
    elif args.command == "benchmark":
        from .models.benchmark import benchmark

        defaults = models if args.transport else (MODEL, SECONDARY)
        selected = [models[name] for name in dict.fromkeys(args.model or defaults)]
        print(benchmark(selected, args.output, args.case, args.reference).to_string())
    elif args.command == "review":
        from .models.review import review

        records = {r["slug"]: r for r in datasets()}
        if args.case not in records:
            parser.error("Unknown eruption slug")
        with using_numerics(args.numerics):
            report = review(records[args.case], models[args.model], args.reference, args.output, baseline=args.baseline)
        counts = report.get("crosswind_support")
        if counts and "bands" in counts:
            state = "active" if counts["gradual_transport"] else "inactive"
            print(f"{len(counts['bands'])} supported crosswind bands. Gradual transport {state}.")
        elif counts:
            state = "Narrow transport active" if counts["active"] else "Original Angular Reach retained"
            if counts.get("trend_active"):
                state = "Broad transport trend active"
            print(f"{state} with {counts['distal_centres']} distal and {counts['inner_centres']} inner "
                  f"crosswind centres on {counts['bearings']} map bearings")
        if report["candidate_checks_passed"] is False:
            print("Warning: candidate failed numerical checks.")
        for name in (report["baseline"], models[args.model].name):
            if report[name]["geological_screen"]["disposition"] == "withhold":
                print(f"Withhold {name} pending review of geological_screen in support.json")
            peak = report[name]["grid_peak"]
            print(f"{name} grid peak {peak['cm']:.3g} cm at {peak['radius_km']:.3g} km from vent, "
                  f"{peak['nearest_km']:.3g} km from nearest fitted row")
        print("Diagnostic only. Inspect comparison.png and the survey, gaps and conflicts in support.json.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
