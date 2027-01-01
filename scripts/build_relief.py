"""Render the atlas DEM in Web Mercator, using the same local shorelines as the plates."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.visualization import shorelines as coast
from src.empirical_isopach.visualization.relief import isopach_terrain

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/terrain"
RADIUS = 6378.137


def render(vent, span, size, name, images):
    # Pixel centres in spherical Web Mercator. Approximate ground distances
    # at the vent affect illumination and DEM selection only.
    world = vent is None
    lon, lat = use = vent or (0., 0.)
    centre = np.arcsinh(np.tan(np.radians(lat)))
    half = np.pi if world else span / (2 * RADIUS * np.cos(np.radians(lat)))
    axis = (np.arange(size) + .5) / size - .5
    east = lon + np.degrees(2 * half * axis)
    north = np.degrees(np.arctan(np.sinh(centre - 2 * half * axis)))
    tier = "i" if span > 1000 else "h" if span > 150 else "f"
    image = np.empty((size, size, 3), np.uint8)
    # Bound peak memory on the global background.
    for start in range(0, size, 256 if world else size):
        sl = slice(start, start + (256 if world else size))
        x, y = np.meshgrid(east, north[sl])
        mask = coast.geographic_mask(x, y, tier, la_palma=coast.la_palma_vent(use),
                                     calbuco=coast.calbuco_vent(use), st_vincent=coast.st_vincent_vent(use))
        rgb, dem = isopach_terrain(x, y, mask, axis * span, -axis[sl] * span)
        image[sl] = np.rint(rgb * 255).astype(np.uint8)
    pic = Image.fromarray(image)
    if not world:
        fade = np.clip((.5 - abs(axis)) * 18, 0, 1)
        pic.putalpha(Image.fromarray((255 * np.minimum.outer(fade, fade)).astype(np.uint8)))
    buffer = BytesIO()
    pic.save(buffer, format="WEBP", quality=84, method=4)
    data = buffer.getvalue()
    if len(data) > 2_000_000:
        raise ValueError(f"Reduce terrain image size for {name}")
    digest = sha256(data).hexdigest()
    images[digest] = data
    bounds = [[np.degrees(np.arctan(np.sinh(centre + sign * half))),
               lon + sign * np.degrees(half)] for sign in (-1, 1)]
    return dict(name=name, bounds=np.round(bounds, 7).tolist(), source=dem["source"],
                arcseconds=dem["arcseconds"], sha256=digest)


def publish_tiles(info, images, previous):
    # Read shared tiles before replacing any owner during a partial rebuild.
    owners = {}
    for slug, layers in sorted(info.items()):
        for tile in layers:
            digest, name = tile["sha256"], tile["name"]
            if digest not in images:
                data = (DEST / f"{name}.webp").read_bytes()
                if sha256(data).hexdigest() != digest:
                    raise ValueError(f"Corrupt terrain tile {name}")
                images[digest] = data
            target = "world" if slug == "world" else f"{slug}-{name.rsplit('-', 1)[1]}"
            tile["name"] = owners.setdefault(digest, target)
    for digest, name in owners.items():
        path = DEST / f"{name}.webp"
        if not path.exists() or path.read_bytes() != images[digest]:
            path.write_bytes(images[digest])
    (DEST / "index.json").write_text(json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    retired = previous.difference(owners.values())
    for path in DEST.glob("*.webp"):
        if path.stem in retired:
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", nargs="*", help="Only update these vents, or world")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    index = DEST / "index.json"
    info = json.loads(index.read_text()) if index.exists() else {}
    previous = {t["name"] for layers in info.values() for t in layers}
    images, rendered = {}, {}
    if not args.slug or "world" in args.slug:
        info["world"] = [render(None, 2 * np.pi * RADIUS, 3072, "world", images)]
    for r in sorted(datasets(), key=lambda d: d["slug"]):
        slug = r["slug"]
        if args.slug and slug not in args.slug:
            continue
        vent = tuple(read_observations(r["path"])[1]["vent_lonlat"])
        if vent not in rendered:
            rendered[vent] = [render(vent, span, 896, f"{slug}-{span}", images) for span in (3900, 560, 76)]
        info[slug] = [tile.copy() for tile in rendered[vent]]
        print(slug, flush=True)
    publish_tiles(info, images, previous)


if __name__ == "__main__":
    main()
