"""Recover compact Crater Peak terrain and GNIS extracts from public originals.

Supply the USGS n62w153 and n62w152 TIFFs and Alaska DomesticNames archive together.
The default field replay uses the already extracted subset, with no network access.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

SOURCE = Path(__file__).resolve().parents[1] / "data/sources/spurr-1992"
GNIS = "f955feecacd4e62edb1b86f55cf490daba3c70c4433b191e5136f567483322ff"
N62W153 = "a4f9d7b1752fda8d090e412d6c10bc545ed2825c5b85e9ea39d6a48ee934e525"
N62W152 = "b9d8536d0d8e05a5477008b816390f00e0ffdf021d2711b2433efb91053c5715"
# Pixel corners at integer arcseconds, half-open, measured east from 153° W
# and south from 62° N. The parent 3612 x 3612 DEM has a six-pixel margin.
WEST, EAST, NORTH, SOUTH = 2520, 4392, 1980, 2880
PLACES = {
    "Anchorage", "Talkeetna", "Skwentna", "Valdez", "Cordova", "Palmer", "Willow",
    "Yakutat", "Petersburg", "Haines", "Sitka", "Hope", "Wasilla", "Juneau", "Moose Pass",
    "Manley Hot Springs", "Tanana", "Lake Minchumina", "Kantishna", "Denali Park", "Glennallen",
}


def verify_original(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source edition changed at {path}")


def names(path):
    verify_original(path, GNIS)
    cols = ["feature_id", "feature_name", "feature_class", "map_name", "prim_lat_dec",
            "prim_long_dec", "source_lat_dec", "source_long_dec"]
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        rows = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter="|")
        for r in rows:
            name, kind = r["feature_name"], r["feature_class"]
            if ((name in PLACES and kind == "Populated Place")
                    or (name == "Finger Lake" and kind == "Lake")
                    or r["feature_id"] in {"1414068", "1412728", "1414051", "1412855", "1412242", "1406375"}):
                writer.writerow(r)
    return target.getvalue().encode()


def crop(path, digest, longitude, start, end):
    verify_original(path, digest)
    with Image.open(path) as im:
        if im.mode != "F" or im.size != (3612, 3612):
            raise ValueError("Not the one arcsecond n62w153 elevation grid")
        np.testing.assert_allclose(im.tag_v2[33922][3:5], [longitude-6/3600, 62+6/3600], atol=1e-9, rtol=0)
        np.testing.assert_allclose(im.tag_v2[33550][:2], [1/3600]*2, atol=1e-12, rtol=0)
        return np.array(im.crop((start+6, NORTH+6, end+6, SOUTH+6)), dtype="<f4")


def terrain(west, east):
    data = np.column_stack((crop(west, N62W153, -153, WEST, 3600),
                            crop(east, N62W152, -152, 0, EAST-3600)))
    buf = io.BytesIO()
    np.save(buf, data, allow_pickle=False)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("west", type=Path)
    parser.add_argument("east", type=Path)
    parser.add_argument("gnis", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for filename, content in [("gnis.csv", names(args.gnis)), ("spurr-elevation.npy", terrain(args.west, args.east))]:
        path = SOURCE / filename
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Different extract at {path}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
