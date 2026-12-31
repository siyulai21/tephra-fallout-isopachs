"""Publish single-field and joint SPS from the same section evidence."""

import argparse
import csv
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from scripts import visual_review
from scripts.build_catalogue import ROOT, DATA, contours
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.phases import read_phases
from src.empirical_isopach.core.projection import make_laea_transform
from src.empirical_isopach.joint_sps import evidence, review, templates, validation
from src.empirical_isopach.joint_sps.evidence import JOINT_POLICY, POLICY
from src.empirical_isopach.joint_sps.surveys import folds, primary
from src.empirical_isopach.models.review import geometry_summary, support
from src.empirical_isopach.publication.segmented import SegmentedMap
from src.empirical_isopach.thickness_area.terminal import SEGMENTED
from src.empirical_isopach.visualization.contour_limits import inner_contour, near_levels
from src.empirical_isopach.visualization.deposit_maps import colours, observation_bands

LAYERS = ROOT / "docs/phases"
SINGLES = ROOT / "docs/sections"
EXCESS = templates.EXCESS


def scores(table, options):
    """Withhold positions before any support, reference or excess decisions."""
    rows = []
    for fold, mask in folds(table):
        train = table.select(~mask)
        _, single, base, model, _ = evidence.reconstruct(train, resolution=(161, 240), **options)
        ref = single.components[0] if single else None
        for row in validation.records(table.select(mask), ref, base, model):
            rows.append(dict(design=fold.split("-")[0], **row))
    return summarize(pd.DataFrame(rows))


def summarize(frame):
    """Distinguish the native profile from the segmented publication map."""
    df = frame.copy()
    for suffix in ("", "_error"):
        df["profile"+suffix] = df.get("survey"+suffix)
        df["survey"+suffix] = df.get("survey_tail"+suffix)
    paired = validation.summary(df, ["design"])
    singles = []
    for (design, kind), part in df[df.scope == "section"].groupby(["design", "kind"]):
        new = part.reindex(columns=["survey_error"]).iloc[:, 0].dropna()
        before = part.reindex(columns=["profile_error"]).iloc[:, 0].loc[new.index]
        singles.append(dict(design=design, kind=kind, eligible=len(part), available=len(new),
                            single=new.abs().mean() if len(new) else None,
                            profile=before.abs().mean() if len(new) else None))
    return singles, paired


def atlas_outer_contour(grid, data):
    """Use the thickest doubling level covering 95% of mapped rows, down to 0.5 cm."""
    mapped = grid.central(data.xy) if hasattr(grid, "central") else grid.at_xy(*data.xy.T)
    if not len(mapped) or not np.isfinite(mapped).all():
        raise ValueError("Every Atlas observation needs a finite modeled thickness")
    # At most one row in twenty may fall outside, including for small samples.
    cutoff = np.sort(mapped)[len(mapped) // 20]
    exponent = int(np.floor((cutoff + 1e-12) / np.log10(2.)))
    level = 2. ** max(-1, exponent)
    inside = np.count_nonzero(mapped >= np.log10(level) - 1e-12)
    return dict(level_cm=level, inside=int(inside), accepted_rows=len(mapped),
                mapped_log10_cm=mapped.tolist())


def field_layer(grid, data, inverse, *, layer, reviews):
    outer = atlas_outer_contour(grid, data)
    inner = inner_contour(grid, data, outer)
    levels = near_levels(grid, outer["level_cm"], inner["level_cm"])
    colors = colours(len(levels) + int(np.log2(2*outer["level_cm"])))
    bands = observation_bands(levels, colors[len(colors)-len(levels):])
    lines = [dict(cm=float(cm), paths=paths) for cm, paths in contours(grid, levels, inverse, fine_lines=isinstance(grid, SegmentedMap))]
    thin = [.1, .25, .5]
    report = support(grid, data, {}, sorted(set(levels).union(thin)))
    if reviews is not None:
        reviews[layer] = visual_review.collect(report, levels)
    checks = {}
    for name, tested in (("geometry", levels), ("thin_geometry", thin)):
        g = geometry_summary([r for r in report["contours"] if r["level_cm"] in tested])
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
    amounts = np.exp(model.log_components(sections.data.xy))
    return dict(**reach, fitted=dict(zip(sections.ids, amounts.tolist(), strict=True)),
                component_order=[c.name for c in model.components], columns=columns + ["source_row", "operator", "mapped", "section_use"],
                readings=[list(r.values()) for r in rows], residual=residual)


def build(record, table, sections, model, frame, decision, *, reviews=None):
    """Each component contributes once. Pooled lobes and group totals are derived views."""
    slug = record["slug"]
    inverse = make_laea_transform(*table.vent)[1]
    path = DATA / record["phases_file"]
    if sha256(path.read_bytes()).hexdigest() != table.sha256:
        raise ValueError(f"Changed phase register for {slug}")
    evidence = records(path, table, sections, model)
    components, maps = {}, {}
    for c, a in zip(model.components, model.offsets, strict=True):
        band = c.terminal
        if not band.get("segmented"):
            raise ValueError(f"Expected segmented thinning for {slug} {c.name}")
        volume = c.volume(a)
        check = review.quadrature(c, a)
        if not np.isclose(check, volume, rtol=1.e-4, atol=0):
            raise ValueError(f"Area and spatial integrals disagree for {slug} {c.name}")
        maps[c.name] = SegmentedMap.from_component(c, a)
        components[c.name] = dict(owner=c.owner, outer_sqrt_area_km=band["outer_sqrt_area_km"], km3=volume, anchor_cm=band["outer_cm"]*np.exp(a),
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
            grid = maps[key]
            names = [key]
        else:
            names = [n for n in components if components[n]["owner"] == key]
            data = templates.packages(table)[key]
        layer = field_layer(grid, data, inverse, layer=key, reviews=reviews)
        layer.update(members=names, km3=sum(components[n]["km3"] for n in names),
                     tail_km3=sum(components[n]["tail_km3"] for n in names))
        layers[key] = layer
    cols = ["design", "scope", "kind", "eligible", "available", "joint", "joint_bias", "native", "survey", "free"]
    paired = json.loads(frame[cols].to_json(orient="records", double_precision=10))
    return dict(slug=slug, observation_model=JOINT_POLICY, method=SEGMENTED,
                sha256=table.sha256, components=components,
                layers=layers, scores=paired, positives=model.positives, omitted=model.omitted,
                reference_km3=model.prior_km3, prior_factor=model.factor,
                section_reference_km3=model.prior_km3, update=decision,
                reference_source="catalogue" if model.prior_km3 is not None else "sections",
                **evidence)


def write(result, directory):
    directory.mkdir(exist_ok=True)
    path = directory / (result["slug"] + ".json")
    data = json.dumps(result, allow_nan=False, ensure_ascii=False, separators=(",", ":"),
                      default=lambda n: n.item()).encode() + b"\n"
    if len(data) >= 2_000_000:
        raise ValueError(f"Layer exceeds publication size limit for {path}")
    path.write_bytes(data)
    print(path.stem, len(data), flush=True)


def single_layer(record, table, sections, single, checks, decision, *, reviews=None):
    """One marker per usable section. The row IDs point to every constituent bed."""
    c, = single.components
    offset, = single.offsets
    d = sections.data
    inverse = make_laea_transform(*table.vent)[1]
    result = field_layer(SegmentedMap.from_component(c, offset), d, inverse, layer="Single", reviews=reviews)
    volume = single.volume_km3
    integral = review.quadrature(c, offset)
    if not np.isclose(integral, volume, rtol=1.e-4, atol=0):
        raise ValueError(f"Single field integral disagrees for {record['slug']}")
    path = DATA / record["phases_file"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = {r["EvidenceID"].strip(): r for r in csv.DictReader(stream)}
    if sha256(path.read_bytes()).hexdigest() != table.sha256:
        raise ValueError(f"Stale section input for {record['slug']}")
    numbers = {r.evidence: i for r, i in zip(table.readings, table.data.row_ids, strict=True)}
    rows = []
    kinds = dict(measured="measurement", minimum="lower_limit", upper="upper_limit", range="interval")
    for i, value in enumerate(np.exp(single.log_total(d.xy))):
        ids = sections.evidence[i]
        r = source[ids[0]]
        kind, lo, hi = validation._target(d, i)
        rows.append(dict(site_id=sections.ids[i], site_name=r["Site"], lon=float(r["Lon"]),
                         lat=float(r["Lat"]), qualifier=kinds[kind], thickness_cm=np.exp(d.log_value[i]),
                         lower_cm=np.exp(lo) if np.isfinite(lo) else None,
                         upper_cm=np.exp(hi) if np.isfinite(hi) else None, fitted_cm=value,
                         completeness=sections.completeness[i], evidence=" | ".join(ids),
                         source_rows=" | ".join(str(numbers[k]) for k in ids)))
    band = c.terminal
    return dict(result, slug=record["slug"], sha256=table.sha256, method=SEGMENTED, rows=rows,
                scores=checks, update=decision, observation_model=POLICY,
                km3=volume, quadrature_km3=integral, unbounded=sections.unbounded,
                tail_km3=band["distal_km3"]*np.exp(offset), anchor_cm=band["outer_cm"]*np.exp(offset),
                screen=band["screen"], rate=band["rate_per_km"], outer_sqrt_area_km=band["outer_sqrt_area_km"])


def publish(record):
    slug = record["slug"]
    t = read_phases(DATA / record["phases_file"])
    # The first scenario is the preferred nomenclature. Never include two
    # overlapping historical classifications in the same reconstruction.
    options = primary(slug)
    sections, single, _, model, decisions = evidence.reconstruct(t, **options)
    if not single:
        raise ValueError(f"No supported whole-section field for {slug}")
    checks, paired = scores(t, options)
    if not model and (LAYERS / (slug + ".json")).exists():
        raise ValueError(f"Existing phase map lost support for {slug}. Review the register before replacing it.")
    reviews = {}
    write(single_layer(record, t, sections, single, checks, decisions["single"], reviews=reviews), SINGLES)
    if model:
        write(build(record, t, sections, model, paired, decisions["joint"], reviews=reviews), LAYERS)
    from scripts.build_atlas_fits import write_overlays
    write_overlays(slug, t, single, model)
    visual_review.write(record, reviews)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", nargs="*", help="Registered slugs. Omit to fit all eligible eruptions.")
    parser.add_argument("--check-review", action="store_true",
                        help="Check local visual decisions for the specified slugs without fitting.")
    args = parser.parse_args()
    if args.check_review and not args.slug:
        parser.error("--check-review needs at least one slug")
    registry = {r["slug"]: r for r in datasets()}
    for slug in args.slug or sorted(registry):
        if args.check_review:
            visual_review.check(registry[slug])
        else:
            publish(registry[slug])


if __name__ == "__main__":
    main()
