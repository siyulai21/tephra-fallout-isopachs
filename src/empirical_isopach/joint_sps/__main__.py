"""Reproduce a joint development comparison without touching published products."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.catalog import data_directory, datasets
from ..core.phases import read_phases
from . import review, validation
from .fit import assemble
from .surveys import folds, scenarios
from .templates import EXCESS, packages, prepare


def unit_count(model):
    return 0 if model is None else len(set(model.owners) - {EXCESS})


def compare(table, options, *, testing=False, named_reach=False):
    """Share native named maps only. Each tail law learns its own excess."""
    prepared = prepare(table, resolution=(161, 240) if testing else (289, 480), **options)
    sections, _, reference, named, _ = prepared
    for law in (("segmented",) if named_reach else ("segmented", "terminal")):
        free, model = (assemble(table, *prepared, segmented=law == "segmented", named_reach=named_reach)
                       if named else (None, None))
        yield law, sections, model.reference if model else reference, free, model


def evaluate(table, options, case, *, named_reach=False):
    for fold, mask in folds(table):
        train, test = table.select(~mask), table.select(mask)
        for law, _, ref, free, model in compare(train, options, testing=True, named_reach=named_reach):
            for row in validation.records(test, ref, free, model):
                yield dict(**case, law=law, fold=fold, design=fold.split("-")[0],
                           training_packages=unit_count(model), **row)


def export(folder, case, result, maps):
    law, sections, ref, free, model = result
    key = dict(**case, law=law)
    row = dict(**key, packages=unit_count(model), sections=len(sections.ids),
               reference_km3=ref.volume() if ref else None)
    if model is None:
        return dict(**row, status="no resolved named map"), [], []
    row.update(free_km3=free.volume_km3, joint_km3=model.volume_km3,
               prior_km3=model.prior_km3, prior_factor=model.factor,
               named_km3=model.named_km3, excess_km3=model.volumes.get(EXCESS),
               positives=model.positives, omitted=" ".join(model.omitted),
               status=model.reason or "conditional excess", **review.check(model))
    if model.named_reach is not None:
        row.update(named_geometry=model.named_reach["status"], named_gain=model.named_reach["gain"])
    components = []
    for c, a in zip(model.components, model.offsets, strict=True):
        t = c.terminal
        components.append(dict(
            **key, component=c.name, owner=c.owner,
            positions=len(np.unique(c.observations.xy, axis=0)), screen=t["screen"],
            ranks=t["ranks"], anchor_cm=np.exp(a)*t["outer_cm"], rate=t["rate_per_km"],
            native=c.direct_km3, continued=c.volume(), free=free.volumes[c.name],
            joint=c.volume(a), tail_fraction=t["distal_km3"]/t["volume_km3"],
            quadrature=review.quadrature(c, a), scale=np.exp(a)))
    geometry, fields = [], {}
    for label, native, grid, sites in review.maps(model, sections):
        for version, field in (("forward", grid), ("native", native)):
            if field is None:
                continue
            if maps:
                fields[f"{version}_{label}"] = field.log10_cm
            for score in review.inspect(field, sites):
                geometry.append(dict(**key, component=label, version=version, **score))
    if maps:
        path = folder / f"{case['slug']}-{case['scenario']}-{law}.npz"
        first = model.components[0].field
        np.savez_compressed(path, radii=first.radii, axis=first.axis, **fields)
    return row, components, geometry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", choices=["all"] + [d["slug"] for d in datasets()])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate", action="store_true", help="Repeat the location holdouts")
    parser.add_argument("--maps", action="store_true", help="Include log10 cm polar arrays")
    parser.add_argument("--named-reach", action="store_true",
                        help="Test the conditional named-phase update with segmented tails only")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    cases, parts, geometry, heldout, usage = [], [], [], [], []
    for record in datasets():
        slug = record["slug"]
        if args.slug not in (slug, "all") or not record.get("phases_file"):
            continue
        table = read_phases(data_directory() / record["phases_file"])
        if not packages(table):
            cases.append(dict(slug=slug, sha256=table.sha256, status="no supported package"))
            continue
        for tag, options in scenarios(slug).items():
            case = dict(slug=slug, scenario=tag, sha256=table.sha256)
            fits = list(compare(table, options, named_reach=args.named_reach))
            model = fits[0][-1]
            role = ("sensitivity" if tag == "historical" else
                    "primary" if unit_count(model) >= 2 else "supplement")
            case["role"] = role
            if not model or (not args.named_reach and unit_count(model) < 2 and EXCESS not in model.owners):
                cases.append(dict(**case, status="fewer than two mapped components"))
                continue
            for result in fits:
                row, details, metrics = export(args.output, case, result, args.maps)
                if result[-1] is not None:
                    for reading in validation.evidence(table, result[1], result[-1]):
                        usage.append(dict(**case, law=result[0], **reading))
                cases.append(row)
                parts.extend(details)
                geometry.extend(metrics)
            if args.validate:
                heldout.extend(evaluate(table, options, case, named_reach=args.named_reach))
    for name, rows in (("cases", cases), ("components", parts), ("geometry", geometry),
                       ("heldout", heldout), ("evidence", usage)):
        if rows:
            pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)
    if heldout:
        frame = pd.DataFrame(heldout)
        for name, by in (("scores", []), ("case-scores", ["slug", "scenario"])):
            summary = validation.summary(frame, ["law", "role", *by, "design"])
            summary.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
