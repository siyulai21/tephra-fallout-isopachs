"""Export the primary whole-section and component fields without the web atlas."""
import csv
import json

import numpy as np

from ..core.catalog import data_directory, datasets
from ..core.phases import read_phases
from ..thickness_area.terminal import SEGMENTED
from ..visualization.deposit_field import write_map_grid
from .evidence import POLICY, reconstruct
from .surveys import scenarios
from .templates import EXCESS


def export(slug, output, *, known_beds=False):
    record = next((r for r in datasets() if r["slug"] == slug), None)
    if not record or not record.get("phases_file"):
        raise ValueError(f"No registered phase evidence for {slug}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use a new or empty output directory")
    table = read_phases(data_directory() / record["phases_file"])
    options = next(iter(scenarios(slug).values()))
    sections, single, base, joint, decisions = reconstruct(table, **options)
    if known_beds:
        from . import known
        from .surveys import distinct_beds
        if not joint:
            raise ValueError("The sparse-bed experiment needs a supported joint reconstruction")
        joint, beds, status = known.complete(table, sections, base, joint,
                                            exclude=options.get("exclude", ()),
                                            confirmed=distinct_beds(slug))
        decisions = dict(control=decisions, sparse=known.description(joint, beds, status))
    if not single:
        raise ValueError(f"No supported single field for {slug}")
    output.mkdir(exist_ok=True, parents=True)
    grids = {"Single": single.total_grid()}
    volumes = {"Single": single.volume_km3}
    xy = sections.data.xy
    fitted = {"Single": np.exp(single.log_total(xy))}
    if joint:
        grids.update(joint.grids())
        volumes.update(joint.volumes)
        fitted.update(zip(joint.volumes, np.exp(joint.log_components(xy)).T, strict=True))
        if EXCESS in joint.owners:
            grids["Subtotal"] = joint.total_grid(named_only=True)
            volumes["Subtotal"] = joint.named_km3
            fitted["Subtotal"] = np.exp(joint.log_total(xy, named_only=True))
        grids["Joint"] = joint.total_grid()
        volumes["Joint"] = joint.volume_km3
        fitted["Joint"] = np.exp(joint.log_total(xy))
    files = {}
    for number, (key, grid) in enumerate(grids.items()):
        name = f"field-{number:02}.npz"
        write_map_grid(output / name, grid, {"input_sha256": table.sha256}, {"field": key})
        files[key] = name
    with (output / "sections.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["SectionID", "SectionCompleteness", "lower_cm", "upper_cm",
                         *(f"{label}_cm" for label in fitted)])
        d = sections.data
        for i, sid in enumerate(sections.ids):
            lower = "" if d.censored[i] and not d.interval[i] else np.exp(d.log_value[i])
            upper = "" if d.reported_minimum[i] else np.exp(
                d.interval_log_upper[i] if d.interval[i] else d.log_value[i])
            writer.writerow([sid, sections.completeness[i], lower, upper, *(col[i] for col in fitted.values())])
    report = dict(slug=slug, observation_model=POLICY + ("+known-dev" if known_beds else ""), phase_sha256=table.sha256, vent=table.vent, method=SEGMENTED,
                  fields=files, volumes_km3=volumes, update=decisions,
                  additive_components=list(joint.volumes) if joint else [], unbounded=sections.unbounded)
    (output / "fields.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return report
