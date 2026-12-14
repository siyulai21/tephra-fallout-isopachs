"""PATICE cross-format checks for positional specificity at six regional sites.

Compare the 11 preselected Terrestrial rows to the original projected point
file, field calculations and reliability ratings. Keep the database local.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import dist
from pathlib import Path
import re
from struct import unpack_from
from xml.etree import ElementTree as et
from zipfile import ZipFile

from pyproj import CRS, Transformer

from benchmarks import andes_reclus_patice as pt
from benchmarks import andes_reclus_stern as s


HASHES = {
    "dbf": "3878c0305ea7acf69d2734c9338fef133f880840de0b1ad1fa3e2adcf4029e01",
    "shp": "93887c1d7ed47afa91d164072948ac1978706a938ea08d1dc3864f99f667f0ee",
    "prj": "5fe2418b950fed3d596d4092ed07b817045dfebd3c990a94cb555ebede91cd47",
    "shp.xml": "31a0b281448c968558b6bb518db19a5e83df126b166608c6425c2f2e3eb96a78",
}
ROOT = "Supplementary data/Shapefiles/Chronology/Radiocarbon."
OUTPUT = "position-lineage.json"


def original(path):
    with ZipFile(path) as wrapper:
        encoded = wrapper.read("Supplementary data.zip")
    if sha256(encoded).hexdigest() != pt.NESTED:
        raise ValueError("Use the original nested archive")
    with ZipFile(BytesIO(encoded)) as z:
        files = {ext: z.read(ROOT+ext) for ext in HASHES}
    if {k: sha256(b).hexdigest() for k, b in files.items()} != HASHES:
        raise ValueError("Changed PATICE point archive")
    return files


def coordinates(shp, count):
    if (len(shp) != 100+28*count or unpack_from(">i", shp)[0] != 9994
            or unpack_from(">i", shp, 24)[0]*2 != len(shp)
            or unpack_from("<ii", shp, 28) != (1000, 1)):
        raise ValueError("Expected simple point shapefile")
    for i in range(count):
        offset = 100+28*i
        kind, x, y = unpack_from("<idd", shp, offset+8)
        if kind != 1 or unpack_from(">ii", shp, offset) != (i+1, 10):
            raise ValueError("Broken record order")
        yield x, y


def points(dbf, shp):
    count, start, width = unpack_from("<IHH", dbf, 4)
    if ((count, start, width) != (903, 993, 1380) or len(dbf) != start+width*count+1
            or dbf[start-1] != 13 or dbf[-1] != 26):
        raise ValueError("Expected original PATICE DBF structure")
    fields = [(dbf[j:j+11].rstrip(b"\0").decode(), dbf[j+16]) for j in range(32, start-1, 32)]
    if len({a for a, _ in fields}) != len(fields) or sum(w for _, w in fields) != width-1:
        raise ValueError("Invalid field layout")
    for i, xy in enumerate(coordinates(shp, count)):
        k = start+i*width
        if dbf[k] != 32:
            raise ValueError("Deleted record")
        k += 1
        row = {}
        for name, size in fields:
            row[name] = dbf[k:k+size].strip()
            k += size
        yield xy, row


def lineage(xml):
    # ArcGIS history may describe a selection or a whole layer. It does not
    # record the affected row IDs here. Do not infer either scope.
    actions = [node.text or "" for node in et.fromstring(xml).iter("Process")]
    return [i+1 for i, t in enumerate(actions) if t.startswith("CalculateField ")
            and "Altitude_masl [GDEM_Altitude]" in t]


def compare(files, terrestrial):
    crs = CRS.from_wkt(files["prj"].decode())
    if crs.to_epsg() != 32718:
        raise ValueError("Unexpected PATICE UTM frame")
    project = Transformer.from_crs(4326, crs, always_xy=True)
    targets = {int(terrestrial[i]["A"]): i for i in range(592, 603)}
    recovered, errors, ratings = {}, [], Counter()
    for xy, a in points(files["dbf"], files["shp"]):
        tag = int(float(a["Unique_ID"]))
        if tag not in targets:
            continue
        k = targets[tag]
        r = terrestrial[k]
        if (k in recovered or a["SampleID"].decode() != r["C"] or a["Sample_Sit"].decode() != r["F"]
                or r["F"] != "See publication" or a["Reference"].decode() != r["E"]
                or a["Site_Numbe"].decode() != r["D"]):
            raise ValueError("Broken identifier correspondence")
        for field, cell in (("Lat", "J"), ("Long", "K"), ("Reportd_C1", "O"),
                            ("Altitude_m", "X"), ("AgeReliabi", "AA")):
            if float(a[field]) != float(r[cell]):
                raise ValueError(f"Different {field}, row {k}")
        if float(r["Y"]) != float(r["X"]):
            raise ValueError("Unexpected GDEM difference")
        errors.append(dist(xy, project.transform(float(r["K"]), float(r["J"]))))
        recovered[k] = xy
        ratings[int(r["AA"])] += 1
    if len(recovered) != 11 or max(errors) > .001:
        raise ValueError("Check UTM rounding or missing samples")
    repeated = {}
    distinct = []
    for i, j in ((592, 593), (594, 595), (597, 598), (599, 600), (601, 602)):
        repeated[f"{i}-{j}"] = recovered[i] == recovered[j]
        if re.search(r"PS[0-9A-Z]+", terrestrial[i]["L"])[0] != re.search(
                r"PS[0-9A-Z]+", terrestrial[j]["L"])[0]:
            distinct.append(f"{i}-{j}")
    return dict(records=len(recovered), positions=len(set(recovered.values())),
                identical_projected_positions=repeated,
                pairs_with_distinct_first_core_labels=distinct,
                matching_GDEM_altitudes=len(errors),
                altitude_from_GDEM_operations_one_based=lineage(files["shp.xml"]),
                operation_scope_known=False, reliability_counts={str(k): v for k, v in sorted(ratings.items())},
                PD_BT3_and_AT4_ratings=[int(terrestrial[i]["AA"]) for i in (599, 600)],
                max_UTM_delta_m=round(max(errors), 8), epsg=32718, sha256=HASHES)


def run(archive, *, write=False):
    terrestrial, tephra = pt.extract(archive)
    pt.check(terrestrial, tephra)
    record = compare(original(archive), terrestrial)
    s.compare({OUTPUT: s.dc.json_bytes(record)}, write)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="Public PATICE v2 ZIP")
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
    print("Verified geographic and sample identities for all 11 basal-age records.")
