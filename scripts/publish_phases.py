"""Publish conditional SPS decompositions for independently mappable phase packages."""

import argparse
import csv
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from scripts.build_catalogue import ROOT, DATA, contours
from scripts.phase_catalogue import publication_reference
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.phases import read_phases
from src.empirical_isopach.core.projection import make_laea_transform
from src.empirical_isopach.joint_sps import fit, review, templates, validation
from src.empirical_isopach.joint_sps.surveys import folds, scenarios
from src.empirical_isopach.models.review import support
from src.empirical_isopach.thickness_area.terminal import SEGMENTED
from src.empirical_isopach.visualization.contour_limits import inner_contour, near_levels, outer_contour
from src.empirical_isopach.visualization.deposit_maps import colours, observation_bands

LAYERS = ROOT / "docs/phases"
EXCESS = templates.EXCESS


def scores(table, options):
    """Withhold positions before any support, reference or excess decisions."""
    rows = []
    for fold, mask in folds(table):
        train = table.select(~mask)
        prepared = templates.prepare(train, resolution=(161, 240), **options)
        free, model = fit.assemble(train, *prepared) if prepared[3] else (None, None)
        ref = model.reference if model else prepared[2]
        for row in validation.records(table.select(mask), ref, free, model):
            rows.append(dict(design=fold.split("-")[0], **row))
    return validation.summary(pd.DataFrame(rows), ["design"])


def field_layer(grid, data, inverse):
    outer = outer_contour(grid, data)
    inner = inner_contour(grid, data, outer)
    levels = near_levels(grid, outer["level_cm"], inner["level_cm"])
    colors = colours(len(levels) + int(np.log2(2*outer["level_cm"])))
    bands = observation_bands(levels, colors[len(colors)-len(levels):])
    lines = [dict(cm=float(cm), paths=paths) for cm, paths in contours(grid, levels, inverse)]
    checks = {}
    for name, tested in (("geometry", levels), ("thin_geometry", [.1, .25, .5])):
        g = support(grid, data, {}, list(tested))["geometry"]
        flags = g["by_scale"]["2pct"]
        checks[name] = dict(levels=g["levels"], resolved=g["resolved_levels"], loops=g["loops"],
                            inward=flags["inward_45"]["bends"], outward=flags["outward_90"]["bends"])
    return dict(lines=lines, observation_bands=bands, bends=checks, enclosed=outer["inside"],
                stations=outer["accepted_rows"])


def records(path, table, sections, model):
    """Keep original qualifiers and source strings, including every co-located reading."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    trace = {r["evidence"]: r for r in validation.evidence(table, sections, model)}
    lookup = {int(r): sid for r, sid in zip(sections.data.row_ids, sections.ids, strict=True)}
    residual = {}
    for comp in model.components:
        if comp.name == EXCESS:
            d = comp.observations
            for i, row_id in enumerate(d.row_ids):
                lower, upper = validation._target(d, i)[1:]
                residual[lookup[int(row_id)]] = [float(np.exp(lower)), float(np.exp(upper))]
    columns = list(rows[0])
    for row in rows:
        info = trace[row["EvidenceID"].strip()]
        for field in ("source_row", "operator", "mapped", "section_use"):
            row[field] = info[field]
    # Keep initial residuals separate from fitted contributions. The web
    # layer shows observed section endpoints and the final predictions.
    reach = {}
    if model.reach is not None:
        complete = np.array(sections.completeness) == "complete"
        xy = sections.data.xy[complete]
        named = np.exp(model.log_total(xy, named_only=True))
        extra = np.exp(model.log_components(xy)[:, -1])
        reach = dict(reach=model.reach, section_fit={
            sid: [float(a), float(b)] for sid, a, b in
            zip(np.asarray(sections.ids)[complete], named, extra, strict=True)})
    return dict(**reach, columns=columns + ["source_row", "operator", "mapped", "section_use"],
                readings=[list(r.values()) for r in rows], residual=residual)


def build(record, table, sections, model, frame):
    """Each component contributes once. Pooled lobes and group totals are derived views."""
    slug = record["slug"]
    inverse = make_laea_transform(*table.vent)[1]
    path = DATA / record["phases_file"]
    if sha256(path.read_bytes()).hexdigest() != table.sha256:
        raise ValueError(f"Changed phase register for {slug}")
    evidence = records(path, table, sections, model)
    components = {}
    for c, a in zip(model.components, model.offsets, strict=True):
        band = c.terminal
        if not band.get("segmented"):
            raise ValueError(f"Expected segmented thinning for {slug} {c.name}")
        volume = c.volume(a)
        check = review.quadrature(c, a)
        if not np.isclose(check, volume, rtol=1.e-4, atol=0):
            raise ValueError(f"Area and spatial integrals disagree for {slug} {c.name}")
        components[c.name] = dict(owner=c.owner, km3=volume, anchor_cm=band["outer_cm"]*np.exp(a),
                                  tail_km3=band["distal_km3"]*np.exp(a), screen=band["screen"],
                                  rate=band["rate_per_km"], quadrature_km3=check)
    layers = {}
    for key, _, grid, data in review.maps(model, sections):
        if key == "Survey":
            continue
        if key == "Joint":
            names = list(components)
        elif key == "Subtotal":
            names = [n for n in components if n != EXCESS]
        elif key in components:
            names = [key]
        else:
            names = [n for n in components if components[n]["owner"] == key]
            data = templates.packages(table)[key]
        layer = field_layer(grid, data, inverse)
        layer.update(members=names, km3=sum(components[n]["km3"] for n in names),
                     tail_km3=sum(components[n]["tail_km3"] for n in names))
        layers[key] = layer
    cols = ["design", "scope", "kind", "eligible", "available", "joint", "joint_bias", "native", "survey"]
    paired = json.loads(frame[cols].to_json(orient="records", double_precision=10))
    return dict(slug=slug, method=SEGMENTED, sha256=table.sha256, components=components,
                layers=layers, scores=paired, positives=model.positives, omitted=model.omitted,
                reference_km3=model.prior_km3, prior_factor=model.factor,
                section_reference_km3=model.reference.volume() if model.reference else None,
                reference_source="catalogue" if publication_reference(record) is not None else "sections",
                **evidence)


def write(result):
    LAYERS.mkdir(exist_ok=True)
    path = LAYERS / (result["slug"] + ".json")
    data = json.dumps(result, allow_nan=False, ensure_ascii=False, separators=(",", ":"),
                      default=lambda n: n.item()).encode() + b"\n"
    if len(data) >= 2_000_000:
        raise ValueError(f"Layer exceeds publication size limit for {path}")
    path.write_bytes(data)
    print(path.stem, len(data), flush=True)


def publish(record):
    slug = record["slug"]
    if not record.get("phases_file"):
        return
    t = read_phases(DATA / record["phases_file"])
    # The first scenario is the preferred nomenclature. Never include two
    # possibly overlapping historical classifications in one reconstruction.
    options = next(iter(scenarios(slug).values()))
    if len(templates.packages(t, exclude=options.get("exclude", ()))) < 1:
        return
    prepared = templates.prepare(t, resolution=(289, 480), **options)
    if len({c.owner for c in prepared[3]}) < 1:
        return
    _, model = fit.assemble(t, *prepared, published_km3=publication_reference(record))
    write(build(record, t, prepared[0], model, scores(t, options)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", nargs="*", help="Registered slugs. Omit to fit all eligible eruptions.")
    args = parser.parse_args()
    registry = {r["slug"]: r for r in datasets()}
    for slug in args.slug or sorted(registry):
        publish(registry[slug])


if __name__ == "__main__":
    main()
