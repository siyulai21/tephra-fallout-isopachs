"""Rebuild Atlas fit overlays after publishing sections and phases.

Run python -m scripts.build_atlas_fits [slug ...] before build_catalogue.
"""
import json
import sys
from hashlib import sha256

import numpy as np

from scripts.publish_phases import (DATA, ROOT, SINGLES, LAYERS, SegmentedMap,
                                    contours, datasets, evidence, make_laea_transform,
                                    read_phases, scenarios)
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
    if len(levels) == 1:
        levels.append(band["inner_cm"] * np.exp(offset))
    roots = list(np.sqrt(superlevels(grid.native, levels)[0]))
    count = len(levels)
    for i in range(1, 4):
        cm = anchor / 4**i
        x = target_root(cm, band)
        if x >= grid.stop or not grid.native_cm(cm):
            break
        levels.append(cm)
        roots.append(x)
    lines = []
    for cm, x in zip(levels, roots, strict=True):
        try:
            paths = next(contours(grid, [cm], inverse))[1]
        except ValueError as exc:
            if not str(exc).startswith("Open median contour"):
                raise
            paths = []  # No closed outline across the antipodal rim.
        lines.append([round(float(x), 8), float(cm), [encode_path(path) for path in paths]])
    return dict(count=count, lines=lines)


def build(record):
    slug = record["slug"]
    table = read_phases(DATA / record["phases_file"])
    _, single, _, joint, _ = evidence.reconstruct(table, **next(iter(scenarios(slug).values())))
    inverse = make_laea_transform(*table.vent)[1]
    result = {}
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
