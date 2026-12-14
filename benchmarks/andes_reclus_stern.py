"""Registered source, site and coordinate comparisons for Stern et al. (2011).

Locate the twelve printed stations, every relevant alternative and all
predeclared Pantano Dumestre easting tests. Use independent road linework and
named settlement references only as checks. Keep provider workbooks local.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from pyproj import Transformer
import shapely
from shapely.ops import transform

from benchmarks import andes_reclus_del_carlo as dc
from benchmarks import andes_reclus_patice as patice
from benchmarks import andes_reclus_terrain as terrain


SRC = terrain.SRC / "stern"
OUT = terrain.OUT / "stern"
PLAN = terrain.SRC / "S11-CHECK.md"
SIGNED = "e687f21553288db462975ef9cf2c1bc220851ea416ec3b215dedd82d415ce118"
GEOD = dc.boom.GEOD
SITES = ("JA", "AQ", "DH", "CV", "ESA", "DL", "LD", "VB", "LA", "PD", "SE", "PC")
OTHER = ("JA-19", "DL-text", "LA-P", "LD-P", "VB-P", "LP-P", "PD-P", "SE-P")
CENTRES = ("PN", "PN-INE")
PRIMARY = (*SITES, *OTHER)


@lru_cache(maxsize=4)
def geographic(code):
    return Transformer.from_crs(code, 4326, always_xy=True)


@dataclass(frozen=True)
class Site:
    key: str
    station: str
    locator: str
    grid: int
    x: float
    y: float
    elevation: int | None

    @property
    def xy(self):
        return geographic(self.grid).transform(self.x, self.y)


def anchors():
    if terrain.digest(PLAN) != SIGNED:
        raise ValueError("Recheck location protocol")
    sites = {}
    for r in dc.read_csv(terrain.SRC/"S11-T1.csv"):
        key = r["station"]
        sites[key] = Site(key, key, "S11 Table 1", 32718, int(r["east_m"]),
                          int(r["north_m"]), int(r["elevation_m"]))
    for r in dc.read_csv(SRC/"anchors.csv"):
        key = r["key"]
        sites[key] = Site(key, r["station"], r["source"]+" "+r["locator"],
                          int(r["grid"]), float(r["x"]), float(r["y"]),
                          int(r["elevation_m"]) if r["elevation_m"] else None)
    if tuple(sites) != PRIMARY + CENTRES:
        raise ValueError("Site ledger changed")
    a, b = sites["JA"], sites["JA-19"]
    if a.grid != 32718 or b.grid != 32719 or (a.x, a.y) != (b.x, b.y):
        raise ValueError("Juni Aike must vary zone alone")
    return sites


def displace(a, b):
    az, _, length = GEOD.inv(*a, *b)
    return length, az % 360


def alterations(code="667387"):
    """Every one-character change and unequal adjacent swap, including zero prefix."""
    all_edits = defaultdict(list)
    for k, x in enumerate(code):
        for y in "0123456789":
            if x != y:
                all_edits[code[:k]+y+code[k+1:]].append(f"digit {k+1} to {y}")
        if k + 1 < len(code) and x != code[k+1]:
            all_edits[code[:k]+code[k:k+2][::-1]+code[k+2:]].append(f"swap {k+1} {k+2}")
    return all_edits


def digit_checks(sites):
    """Keep even the rejected or distant alternatives for external review."""
    original, target = sites["PD"], sites["PD-P"]
    candidates, rows = {}, []
    for code, edits in sorted(alterations(str(original.x)).items()):
        s = Site(f"PD-{code}", "PD", " / ".join(edits), original.grid,
                 int(code), original.y, original.elevation)
        metres = displace(s.xy, target.xy)[0]
        if metres <= 20_000:
            candidates[s.key] = s
        rows.append(dict(easting=code, change=s.locator, northing=s.y,
                         distance_to_PATICE_m=round(metres, 2), within_20km=int(metres <= 20_000)))
    return candidates, rows


def locations(sites):
    origin = dc.boom.origins()["Reclus"]
    result = []
    for k, site in sites.items():
        xy = site.xy
        d, az = displace(origin, xy)
        parent = sites.get(site.station)
        delta = displace(parent.xy, xy)[0] if parent else None
        result.append(dict(key=k, reference=site.locator,
                           station=site.station, longitude=round(xy[0], 9), latitude=round(xy[1], 9),
                           reported_m=site.elevation, offset_from_T1_m=round(delta, 2) if k not in SITES
                           and site.station in SITES else "", GSHHG=terrain.mask(*xy),
                           distance_km=round(d/1000, 3), bearing_deg=round(az, 3)))
    return result


def inventory(path, sites):
    """Report sample counts at public source positions. Archive coordinates stay local."""
    plate = {r["sample"]: r for r in dc.read_csv(terrain.SRC/"S11-T2.csv")}
    keyed = {r["sample"]: r for r in dc.boom.records(path)
             if r["authors"] == "Stern et al., 2011" and r["event"] == ("Reclus", "R1")}
    if set(keyed) != set(plate):
        raise ValueError("Inspect S11 labels")
    keys = list(PRIMARY) + ["LG"]
    rows = []
    for tag in keys:
        site = sites.get(tag)
        members = [keyed[name] for name, r in plate.items()
                   if r["station"] == (site.station if site else tag)]
        flags = [r for r in members if "Position_Issue" in r["code"]]
        positioned = [r for r in members if r not in flags]
        if positioned and not site:
            raise ValueError("Unexpected source position for Lago Grey")
        offsets = [displace(site.xy, tuple(map(float, r["pos"])))[0] for r in positioned]
        rows.append(dict(key=tag, analyses=len(members), flagged=len(flags),
                         positions=len({r["pos"] for r in positioned}),
                         within_1cm=sum(d <= .01 for d in offsets),
                         within_10m=sum(d <= 10 for d in offsets)))
    return rows


def compiled(path, sites):
    """Verify six public compilation positions and group the related basal observations."""
    terrestrial, tephra = patice.extract(path)
    patice.check(terrestrial, tephra)
    crosswalk = dc.read_csv(terrain.SRC/"S11-T2.csv")
    result = []
    seen = set()
    for tag, (lo, hi) in zip(OTHER[2:], ((592, 593), (594, 595), (596, 596),
                                           (597, 598), (599, 600), (601, 602)), strict=True):
        station = sites[tag]
        codes = {r["sample"].split()[0] for r in crosswalk if r["station"] == station.station}
        for i in range(lo, hi+1):
            row = terrestrial[i]
            x, y, h = map(float, (row["K"], row["J"], row["X"]))
            if ((x, y) != station.xy or h != station.elevation or float(row["Y"]) != h or
                    row["C"] in seen):
                raise ValueError(f"Check PATICE Terrestrial row {i}")
            seen.add(row["C"])
            labels = re.findall(r"PS[0-9A-Z]+", row["L"])
            if len(labels) != 2:
                raise ValueError("Unexpected basal core description")
            same_code = any(k in codes for k in labels)
            result.append(dict(key=tag, row=i, label_disagreement=int(labels[0] != labels[1]),
                               same_label_T2=int(same_code),
                               same_series_T2=int(any(k[:6] == labels[0][:6] for k in codes)),
                               altitude_equals_GDEM=int(h == float(row["Y"]))))
    match = terrestrial[599]
    if (match["C"] != "CAMS 129006" or match["S"] != "Wood"
            or (int(match["O"]), int(match["P"])) != (12895, 45)
            or "382-383 cm" not in match["L"] or "PS0607BT3" not in match["L"]):
        raise ValueError("Changed PD evidence")
    return result


def nearby_roads(directory, sites):
    """Compare planar UTM and site-centred equidistant projections."""
    rows = []
    for src in dc.read_csv(SRC/"roads.csv"):
        key = src["key"]
        path = directory / src["file"]
        if terrain.digest(path) != src["sha256"]:
            raise ValueError(f"Check changed ArcGIS response {key}")
        body = json.loads(path.read_bytes())
        if (body["crs"]["properties"]["name"] != "EPSG:4326" or
                body.get("properties", {}).get("exceededTransferLimit")):
            raise ValueError("Check transfer bounds or projection")
        if key == "PN-INE":
            entry, = (f for f in body["features"] if f["properties"]["ObjectId"] == 36)
            if (entry["properties"]["localidad"] != "Puerto Natales" or
                    tuple(entry["geometry"]["coordinates"]) != sites[key].xy):
                raise ValueError("Changed INE reference")
            continue
        mop = key == "MOP"
        fields, value, idcol = ("rol", "Ruta 9 N", "ObjectId") if mop else ("NOMBRE_VIA", "9", "FID")
        targets = ("DL", "DL-text", "ESA") if mop else (
            ("DL", "DL-text") if key == "INE-DL" else ("ESA",))
        for name in targets:
            lon, lat = sites[name].xy
            polar = f"+proj=aeqd +lon_0={lon} +lat_0={lat} +ellps=WGS84 +units=m +type=crs"
            for projection, spec in (("UTM18S", 32718), ("local", polar)):
                project = Transformer.from_crs(4326, spec, always_xy=True).transform
                p = shapely.Point(*project(lon, lat))
                lines = []
                for f in body["features"]:
                    if f["properties"][fields] != value:
                        continue
                    geometry = transform(project, shapely.geometry.shape(f["geometry"]))
                    lines.append((p.distance(geometry), f["properties"][idcol]))
                if not lines:
                    raise ValueError("Missing Route 9")
                metres, feature = min(lines)
                rows.append(dict(key=name, source=key, mapped_features=len(lines), projection=projection,
                                 nearest_id=feature, distance_m=round(metres, 2)))
    return rows


def compare(files, write):
    for name, body in files.items():
        path = OUT/name
        if write:
            path.write_bytes(body)
        elif path.read_bytes() != body:
            raise ValueError(f"Recheck {path}")


def run(*, directory=None, archive=None, boom=None, write=False):
    sites = anchors()
    variants, edits = digit_checks(sites)
    tables = {"locations.csv": locations(sites), "edits.csv": edits}
    if directory is not None:
        tables["roads.csv"] = nearby_roads(directory, sites)
    if archive is not None:
        tables["core-identity.csv"] = compiled(archive, sites)
    if boom is not None:
        tables["compiler.csv"] = inventory(boom, sites)
    if write and len(tables) != 5:
        raise ValueError("Provide all three data sources")
    compare({name: dc.tab(rows) for name, rows in tables.items()}, write)
    return len(sites), len(variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Directory with original ArcGIS responses")
    parser.add_argument("--archive", type=Path, help="PATICE full public ZIP")
    parser.add_argument("--boom", type=Path, help="Pinned BOOM CSV")
    parser.add_argument("--write", action="store_true")
    print("Checked site positions and edited eastings", run(**vars(parser.parse_args())))
