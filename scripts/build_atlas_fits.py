"""Rebuild Atlas fit overlays after publishing sections and phases.

Standalone repair only. The phase publisher writes these directly at fit time.
"""
import json
import sys
import zlib
from hashlib import sha256

import numpy as np

from scripts.publish_phases import (DATA, ROOT, SINGLES, LAYERS, SegmentedMap,
                                    contours, datasets, evidence, make_laea_transform,
                                    read_phases, primary)
from src.empirical_isopach.thickness_area.contours import superlevels
from src.empirical_isopach.publication.segmented import target_root

FITS = ROOT / "docs/fits"


def encode_path(path):
    """Encoded polyline, lossless at the atlas grid’s five decimal places."""
    chars = []
    previous = [0, 0]
    for lon, lat in path:
        for i, value in enumerate((lat, lon)):
            coordinate = round(value * 100000)
            delta = coordinate - previous[i]
            previous[i] = coordinate
            code = 2 * delta if delta >= 0 else -2 * delta - 1
            while code >= 32:
                chars.append(chr((code & 31) + 95))
                code >>= 5
            chars.append(chr(code + 63))
    return "".join(chars)


def profile(component, offset, published, inverse):
    grid = SegmentedMap.from_component(component, offset)
    band = grid.estimate
    anchor = band["outer_cm"]
    for actual, key in [(anchor, "anchor_cm"), (grid.start, "outer_sqrt_area_km"),
                        (grid.rate, "rate"), (component.volume(offset), "km3")]:
        if not np.isclose(actual, published[key], rtol=1e-7, atol=0):
            raise ValueError(f"Stale fit for {component.name} {key}")
    # Short bands use a model-derived inner point instead of a second rank.
    levels = list(anchor * 2**(np.arange(band["ranks"])/4))
    if band["screen"] == "conditional sparse pool":
        # No surveyed interval supports this slope. Use an interior model
        # level to draw the fitted line, never label it as a data bracket.
        peak = grid.native.log10_cm.max() * np.log(10.)
        levels = [anchor, anchor * np.exp(min(.5 * (peak - np.log(anchor)), np.log(2.)))]
    if len(levels) == 1:
        levels.append(band["inner_cm"] * np.exp(offset))
    roots = list(np.sqrt(superlevels(grid.native, levels)[0]))
    count = len(levels)
    for i in range(1, 4):
        cm = anchor / 4**i
        x = target_root(cm, band)
        # Area may still be below the Earth cap when one long lobe
        # reaches the antipodal rim. Only offer closed outlines in the
        # interactive selector. This affects optional overlays only.
        threshold = grid.native_cm(cm) if x < grid.stop else None
        if not threshold or np.log10(threshold) <= np.max(grid.native.log10_cm[-1]):
            break
        levels.append(cm)
        roots.append(x)
    if len(levels) == count:
        raise ValueError(f"No closed extrapolation outline for {component.name}")
    lines = []
    for cm, x in zip(levels, roots, strict=True):
        paths = next(contours(grid, [cm], inverse))[1]
        lines.append([round(float(x), 8), float(cm), [encode_path(path) for path in paths]])
    return dict(count=count, lines=lines)


def prediction_field(log_cm, levels, roots):
    """Pack the native field before applying the published area transformation.

    Mixed differences compress smooth regions while retaining every grid node.
    Quantize ln(cm) to 0.0005. Retain the area ranks at metre precision.
    """
    z = np.rint(log_cm * 2000).astype(np.int64)
    delta = np.diff(np.diff(z, axis=1, prepend=0), axis=0, prepend=0)
    # The log-level spacing is uniform in log1p(drop) in continuation.project.
    extent = np.log1p(levels[-1] - levels[0])
    expected = levels[-1] - np.expm1(np.linspace(extent, 0., len(levels)))
    if not np.allclose(expected, levels, atol=1e-10, rtol=1e-10):
        raise ValueError("Unexpected area rank spacing")
    ranks = np.rint(roots * 10000).astype(np.int64)
    return dict(delta=delta.ravel().tolist(), extent=extent,
                ranks=np.diff(ranks, prepend=0).tolist())


def write_predictions(slug, vent, radii, fields):
    """One on-demand compressed JSON per eruption. The enclosing fit pins its hash."""
    packet = dict(vent=list(vent), radii=radii.tolist(), fields=fields)
    raw = zlib.compress(json.dumps(packet, allow_nan=False, separators=(",", ":")).encode())
    if len(raw) >= 2_000_000:
        raise ValueError(f"Oversize prediction grid {slug}")
    (FITS / f"{slug}.bin").write_bytes(raw)
    return sha256(raw).hexdigest()


def build(record):
    slug = record["slug"]
    table = read_phases(DATA / record["phases_file"])
    _, single, _, joint, _ = evidence.reconstruct(table, **primary(slug))
    write_overlays(slug, table, single, joint)


def write_overlays(slug, table, single, joint):
    """Serialize the exact models used for the section and phase maps."""
    FITS.mkdir(exist_ok=True)
    inverse = make_laea_transform(*table.vent)[1]
    result, fields = {}, {}
    radii = single.components[0].field.radii
    for model, folder in [(single, SINGLES), (joint, LAYERS)]:
        if not model:
            continue
        data = (folder / f"{slug}.json").read_bytes()
        published = json.loads(data)
        if published["sha256"] != table.sha256:
            raise ValueError(slug)
        result[folder.name] = sha256(data).hexdigest()
        for component, offset in zip(model.components, model.offsets, strict=True):
            key = "Single" if folder == SINGLES else component.name
            meta = published if folder == SINGLES else published["components"][key]
            result[key] = profile(component, offset, meta, inverse)
            grid = SegmentedMap.from_component(component, offset)
            if not np.array_equal(grid.radii, radii):
                raise ValueError(f"Incompatible polar grids for {slug}")
            fields[key] = prediction_field(grid.native.log10_cm * np.log(10.), grid.log_levels, grid.roots)
    result["prediction_digest"] = write_predictions(slug, table.vent, radii, fields)
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > 2_000_000:
        raise ValueError(f"Oversize fit {slug}")
    (FITS / f"{slug}.json").write_bytes(raw)
    print(slug, len(raw), flush=True)


if __name__ == "__main__":
    FITS.mkdir(exist_ok=True)
    for record in datasets():
        if len(sys.argv) == 1 or record["slug"] in sys.argv[1:]:
            build(record)
