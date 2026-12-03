"""Rebuild the signed NOAA and Copernicus crops used by the two European observation atlases."""
import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np

from benchmarks.build_observation_relief import digest, raster
from src.empirical_isopach.visualization.relief import ASSETS, european_inventory


def rebuild(source_dir):
    receipt = european_inventory()
    for source in receipt["sources"]:
        if digest(source_dir / source["file"]) != source["sha256"]:
            raise ValueError(f"Source raster changed: {source['file']}")
    archives = defaultdict(dict)
    with TemporaryDirectory() as tmp:
        crop = Path(tmp) / "crop.tif"
        for t in receipt["tiles"]:
            west, south, east, north = t["bounds"]
            spacing = t["arcseconds"] / 3600
            nx, ny = round((east - west) / spacing), round((north - south) / spacing)
            subprocess.run(["gdalwarp", "-q", "-overwrite", "-s_srs", "EPSG:4326", "-t_srs", "EPSG:4326",
                            "-novshift", "-r", "bilinear", "-te", *map(str, t["bounds"]),
                            "-ts", str(nx), str(ny), "-ot", "Float32", "-dstnodata", "0",
                            *(source_dir / name for name in t["sources"]), crop], check=True)
            archives[t["file"]][t["key"]] = raster(crop)
    for archive, arrays in archives.items():
        np.savez_compressed(ASSETS / archive, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    rebuild(parser.parse_args().source_dir)
