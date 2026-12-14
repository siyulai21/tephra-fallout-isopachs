"""Verify the public Katla 1918 preservation supplement, place names and Figure 1.

A separate source check uses PyMuPDF and Pillow. The offline analysis reads the
retained region and seven selected geometries without requiring the full paper.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import warnings

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/katla-1918"
SUPPLEMENT = "https://ars.els-cdn.com/content/image/1-s2.0-S0341816223001169-"
WFS = "https://gis.lmi.is/geoserver/ows?"
FILES = {
    "k1918-mmc1.csv": (SUPPLEMENT+"mmc1.csv", "48616387f39548de987a654d8ad15386c459528a55e1ea610e8699ab769fe78d"),
    "k1918-mmc2.csv": (SUPPLEMENT+"mmc2.csv", "c02cc69f33018b785df9868d270dfbb96243ef977bb964ae88bdc730ea4d93c6"),
    "ncl2026burial.pdf": ("https://ndownloader.figshare.com/files/70062498",
                          "96937dd9bb362cfaeef09f708fa5e01120261c76a968f5d50196c61812fb9577"),
}
WFS_SHA = {
    "punktar": "b576889875e1ed9b26ad2840b79ba562f036b533caf5754a4701af294470a409",
    "linur": "c3bb3cce7650496b3775f41a807bf0c209bb443b496e7faa8c533b54081b4320",
    "flakar": "ce1636663746aacc97526a45857cbcf07093f7b6e89349795b0337b45700fa43",
}
for layer, expected in WFS_SHA.items():
    params = dict(service="WFS", request="GetFeature", version="2.0.0", typeNames="IS_50V:ornefni_"+layer,
                  srsName="EPSG:3057", outputFormat="application/json", bbox="512000,356000,539000,377500,EPSG:3057")
    FILES[f"is50v-{layer}.json"] = (WFS+urllib.parse.urlencode(params), expected)
TRANSCRIPT = {
    "tables.csv": "899b106ca8f528fb050c1b021a12002f573c25cbef2764d22e26999bd6829711",
    "figure-1.csv": "6845007919559efc2740e7f1cd8f172cb88ad30b4c8a81cf478c1ba2a5b93194",
}
FIGURE_SIZE = 2126, 1390
FIGURE_RGB = "60405fb37d227e8a466f8faceb00e22d79fe96e4425d9bfdbc8c61e45071c083"
PLACE_SHA = "33cd912631cc3c8c7ee8ec947d7d0b59f06a90b7c5359938ced95cf69283d5f1"
REGION_RGB = "670f2e3720b48c02533e9987b39c731870eef4cf11113968d0795205ba4f7317"
REGION = 1060, 40, 2050, 720  # upper-left included, lower-right excluded


def digest(raw):
    return sha256(raw).hexdigest()


def checked(data, expected, key):
    if digest(data) != expected:
        raise ValueError(f"Review changed source {key} ({digest(data)})")
    return data


def transcript(key):
    raw = checked((SOURCE / key).read_bytes(), TRANSCRIPT[key], key)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def retrieve(folder, fetch):
    cache = {}
    for name, (url, expected) in FILES.items():
        path = folder / name
        if not path.exists() and fetch:
            headers = {"User-Agent": "Tephra-isopachs research/1.0 (+https://github.com/siyulai21/tephra-fallout-isopachs)"}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                raw = response.read()
            if name.endswith(".json"):
                json.loads(raw)
            else:
                checked(raw, expected, name)
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        data = path.read_bytes()
        # GeoServer adds a response time. The extracted feature check remains exact.
        if name.endswith(".json") and digest(data) != expected:
            warnings.warn(f"Different live WFS response {name} ({digest(data)}). Checking selected records.")
        else:
            checked(data, expected, name)
        cache[name] = data
    return cache


def select_places(cache):
    identifiers = [fid for row in transcript("figure-1.csv") for fid in row["place_feature_ids"].split("|")]
    if len(identifiers) != len(set(identifiers)) or len(identifiers) != 7:
        raise ValueError("Expected seven distinct geographical features")
    selected = {}
    for layer in WFS_SHA:
        source = json.loads(cache[f"is50v-{layer}.json"])
        if source["crs"]["properties"]["name"] != "urn:ogc:def:crs:EPSG::3057":
            raise ValueError("WFS coordinates must be ISN93 / Lambert 1993")
        for feature in source["features"]:
            key = feature["id"]
            if key not in identifiers:
                continue
            if key in selected or not key.startswith(f"ornefni_{layer}."):
                raise ValueError("Duplicate or mismatched IS 50V feature")
            fields = ("uuid", "ornefni", "nafnberi", "dagsuppfaerslu")
            selected[key] = dict(geometry=feature["geometry"], **{k: feature["properties"][k] for k in fields})
    if set(selected) != set(identifiers):
        raise ValueError("A public place-name feature is missing")
    result = dict(crs="EPSG:3057", features=selected)
    return (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()


def extract_region(raw):
    import fitz
    from PIL import Image

    with fitz.open(stream=raw, filetype="pdf") as article:
        if article[2].get_images()[0][:5] != (40, 0, *FIGURE_SIZE, 8):
            raise ValueError("Figure 1 image changed")
        rgb = checked(article.xref_stream(40), FIGURE_RGB, "Figure 1")
    native = Image.frombytes("RGB", FIGURE_SIZE, rgb)
    return native.crop(REGION)


def verify_sources(folder, *, fetch=False, write=False):
    from PIL import Image

    cache = retrieve(folder, fetch)
    chosen = checked(select_places(cache), PLACE_SHA, "IS 50V selection")
    region = extract_region(cache["ncl2026burial.pdf"])
    checked(region.tobytes(), REGION_RGB, "Figure 1 region")
    raw = {name: data for name, data in cache.items() if name.endswith(".csv")}
    target = SOURCE / "is50v-selected.json"
    crop = SOURCE / "figure-1-sites.png"
    if write:
        target.write_bytes(chosen)
        region.save(crop)
        for name, data in raw.items():
            with (SOURCE / (name+".gz")).open("wb") as f:
                with gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as archive:
                    archive.write(data)
    if target.read_bytes() != chosen:
        raise ValueError("Selected IS 50V features changed")
    with Image.open(crop) as old:
        if old.mode != region.mode or old.size != region.size or old.tobytes() != region.tobytes():
            raise ValueError("The retained Figure 1 region must contain the exact source RGB samples")
    for name, data in raw.items():
        if gzip.decompress((SOURCE / (name+".gz")).read_bytes()) != data:
            raise ValueError(f"Supplement changed {name}")
    print("Verified both supplementary files, all seven name features, and the source RGB samples")
    print("IS 50V subset", digest(chosen))
    print("Figure 1 region RGB", digest(region.tobytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--fetch", action="store_true", help="Download only missing public sources")
    cli.add_argument("--write", action="store_true", help="Replace source copies after checking originals")
    args = cli.parse_args()
    verify_sources(args.cache, fetch=args.fetch, write=args.write)
