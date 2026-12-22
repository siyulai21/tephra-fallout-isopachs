"""Rebuild the scale-matched elevation crops from their signed GeoTIFFs."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.build_observation_relief import digest, raster
from src.empirical_isopach.visualization.relief import ASSETS


def rebuild(source_dir, manifest, output=None, *, assets=ASSETS):
    receipt = json.loads(manifest.read_text())
    for source in receipt["sources"]:
        path = source_dir / source["file"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"Elevation source checksum differs: {path.name}")
    with TemporaryDirectory() as temporary:
        crop = Path(temporary) / "elevation.tif"
        for tile in receipt["tiles"]:
            west, south, east, north = tile["bounds"]
            spacing = tile["arcseconds"] / 3600
            width, height = round((east - west) / spacing), round((north - south) / spacing)
            subprocess.run(
                ["gdalwarp", "-q", "-overwrite", "-s_srs", "EPSG:4326", "-t_srs", "EPSG:4326",
                 "-novshift", "-r", "bilinear", "-te", *map(str, tile["bounds"]),
                 "-ts", str(width), str(height), "-ot", "Float32", "-dstnodata", "0",
                 *(source_dir / name for name in tile["sources"]), crop],
                check=True,
            )
            elevation = raster(crop)
            if elevation.shape != (height, width):
                raise ValueError(f"Elevation crop shape differs: {tile['file']}")
            path = assets / tile["file"]
            np.savez_compressed(path, **{tile["key"]: elevation})
            tile["sha256"] = digest(path)
    (output or assets / "isopach-sources.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=ASSETS / "isopach-sources.json")
    parser.add_argument("--output", type=Path, help="Write a regional source inventory to this path")
    parser.add_argument("--assets", type=Path, default=ASSETS, help="Directory for the rebuilt terrain crops")
    args = parser.parse_args()
    rebuild(args.source_dir, args.manifest, args.output, assets=args.assets)
