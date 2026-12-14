"""Rebuild La Palma's post-eruption land mask from the IGN municipal polygons."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import shapely
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/tajogaite-2021"
PACK = SOURCE / "ign-units-2026.zip"
MASK = SOURCE / "la-palma-ign-2026.geojson.gz"
ENDPOINT = "https://www.ign.es/wfs-inspire/unidades-administrativas?"
# WFS response bytes, December 2026. Reject silent substitutions on this live service.
MUNICIPALITIES = {
    "34053838007": ("Barlovento", "78e7be3b60888d40eedf4b4cdc7a585fcf3a6b150df8750e6383273a12b26f5d"),
    "34053838008": ("Breña Alta", "1eea3de197a00d8117967c7b70a91284b638ca30b4e4698d2ba0072f3ae2a3b8"),
    "34053838009": ("Breña Baja", "184cc03f92ae74462cc097d160217b4324e410b1b7f6bc45fde5d622bf18feb9"),
    "34053838014": ("Fuencaliente de la Palma", "e93e9c44c5b9ee55f34826cab148176df80f1dd9b1f989695483458c1f0ea946"),
    "34053838016": ("Garafía", "ad9fa230ee4aa47e74a33175fd6238e4d05d811e5e2dcc2ee005135d4e3153dd"),
    "34053838024": ("Los Llanos de Aridane", "84f98ff65c0a70647b9e5fe7c171ab8b9986d823cd4a4bc77d4739a93ee50442"),
    "34053838027": ("El Paso", "71c4916ca7afcc6bb754512cb890bdf765ee129f0b661c03400c51e513d11d4f"),
    "34053838029": ("Puntagorda", "33eafb84237b59ef9813397ac0bf805768bbb34db6d429ca766cb22d6027206e"),
    "34053838030": ("Puntallana", "a833070ec904f0e5d7d7bc76fabe2bf476b0547c4de0fee721fd3b6274fbb8cb"),
    "34053838033": ("San Andrés y Sauces", "6053b4dad8a32676659cef4f40bdc903c9b5fb63424d0a905fbbaf182d0e8114"),
    "34053838037": ("Santa Cruz de la Palma", "154cb7cc3c564e1b9e3d518f37125f7b6388be0d1eda3024e8321fb98ee62b29"),
    "34053838045": ("Tazacorte", "3283d5153f170ff0bf2991d2bda5743c74d7b5e9ba230a3d6a79f3adbb29573d"),
    "34053838047": ("Tijarafe", "08b061ef2576c6ea830c8bed785bbe6f97b578d87efabbbc6a20ba2d1e14d596"),
    "34053838053": ("Villa de Mazo", "97ff9749cd6dc41de6359a5b42ea1a8e55adfd81142b9ea38ec6bf36ab1c5b36"),
}


def url(code):
    return ENDPOINT + urlencode(dict(service="WFS", request="GetFeature", version="2.0.0",
        resourceId=f"AU_ADMINISTRATIVEUNIT_{code}", outputFormat="application/geo+json"))


def check(code, payload):
    name, digest = MUNICIPALITIES[code]
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"IGN response changed for {name}. Use the pinned copy for this edition.")
    (row,) = json.loads(payload)["features"]
    properties = row["properties"]
    if properties["nationalCode"] != code or row["id"] != f"AU_ADMINISTRATIVEUNIT_{code}":
        raise ValueError(f"Unexpected municipality for {name}")
    polygon = shape(row["geometry"])
    if polygon.geom_type != "MultiPolygon" or not polygon.is_valid:
        raise ValueError(f"Invalid geometry for {name}")
    return polygon


def repack(cache, download=False):
    cache.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for code in MUNICIPALITIES:
            file = cache / f"ign-{int(code[-3:])}.geojson"
            if download and not file.exists():
                with urlopen(url(code), timeout=90) as response:
                    payload = response.read()
                check(code, payload)
                file.write_bytes(payload)
            data = file.read_bytes()
            check(code, data)
            member = ZipInfo(f"{code}.geojson")
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            z.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def geometry(pack=PACK):
    with ZipFile(pack) as z:
        if z.namelist() != [f"{code}.geojson" for code in MUNICIPALITIES]:
            raise ValueError("Expected all fourteen La Palma municipalities")
        units = [check(code, z.read(f"{code}.geojson")) for code in MUNICIPALITIES]
    merged = shapely.normalize(shapely.union_all(units))
    if merged.geom_type != "MultiPolygon" or not merged.is_valid or len(merged.geoms) != 137:
        raise ValueError("Check the municipal union and offshore islets")
    # GeoJSON decimal degrees, preserving the full nine-place source grid.
    parts = [[[[round(x, 9), round(y, 9)] for x, y in ring] for ring in part]
             for part in mapping(merged)["coordinates"]]
    features = {"type": "MultiPolygon", "coordinates": parts}
    restored = shape(features)
    if not restored.is_valid or not shapely.equals_exact(merged, restored, tolerance=1e-9):
        raise ValueError("Coordinate serialization changed the shoreline")
    return (json.dumps(features, separators=(",", ":")) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Check all WFS files in this folder and rebuild the source pack")
    parser.add_argument("--download", action="store_true", help="Fetch missing WFS responses into --cache")
    parser.add_argument("--verify", action="store_true", help="Compare without rewriting the tracked files")
    args = parser.parse_args()
    if args.download and args.cache is None:
        parser.error("--download requires --cache")
    if args.cache:
        raw = repack(args.cache, args.download)
        if args.verify:
            # Each member's original bytes are signed independently of the ZIP compressor.
            if geometry(io.BytesIO(raw)) != geometry():
                raise ValueError("Current and preserved IGN geometry differ")
        else:
            PACK.write_bytes(raw)
    geo = geometry()
    if args.verify:
        if gzip.decompress(MASK.read_bytes()) != geo:
            raise ValueError("La Palma shoreline differs")
    else:
        with MASK.open("wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as z:
            z.write(geo)
    print(f"14 IGN municipalities, 137 polygons, GeoJSON SHA-256 {sha256(geo).hexdigest()}")


if __name__ == "__main__":
    main()
