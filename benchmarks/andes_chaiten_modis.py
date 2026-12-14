"""Recover candidate MODIS overpass times and test a scale for viewing parallax."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image
from scipy.optimize import minimize_scalar

from benchmarks import andes_chaiten_weather as weather
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes, read_csv

SOURCE = weather.SOURCE
OUT = weather.OUT.parent / "modis"
ORBIT_KM = 705.
RADIUS_KM = 6371.
NAME = {"Terra": "MOD", "Aqua": "MYD"}


def images(root=None, *, strict=False):
    """Check the 72 distinct daily WMS controls. An image is not an acquisition time."""
    result = {}
    for key, r in weather.sources().items():
        if r["collection"] != "GIBS":
            continue
        args = parse_qs(urlsplit(r["url"]).query)
        date = datetime.fromisoformat(args["TIME"][0]).date()
        platform = Path(r["file"]).stem.split("-")[-1]
        expected = f"MODIS_{platform}_CorrectedReflectance_TrueColor"
        if (platform not in NAME or args["LAYERS"] != [expected] or args["SRS"] != ["EPSG:4326"]
                or args["BBOX"] != ["-75,-44.2,-70,-41.2"] or args["WIDTH"] != ["1344"]
                or args["HEIGHT"] != ["1080"] or r["file"] != f"{date}-{platform}.png"):
            raise ValueError("Changed satellite product or image registration")
        if root:
            with Image.open(weather.data_path(root, key, strict=strict)) as im:
                if im.size != (1344, 1080) or im.format != "PNG":
                    raise ValueError("Invalid GIBS response")
                im.verify()
        result[str(date), platform] = key
    if (set(result) != {(str(day), name) for day in weather.DAYS for name in NAME}
            or len(set(result.values())) != 72):
        raise ValueError("Missing or duplicated MODIS dates")
    return result


def granules(root, platform, product, strict):
    """Read NASA Common Metadata Repository UMM-G granules matching the target bounding box."""
    file = "g1"+product
    request = parse_qs(urlsplit(weather.sources()[file]["url"]).query)
    if (request["bounding_box"] != ["-72.83,-42.88,-72.63,-42.48"] or request["version"] != ["6.1"]
            or request["temporal"] != ["2008-05-01T00:00:00Z,2008-06-06T00:00:00Z"]):
        raise ValueError("Different MODIS search")
    raw = json.loads(weather.data_path(root, file, strict=strict).read_bytes())
    if raw["hits"] != len(raw["items"]):
        raise ValueError("Missing granule page")
    acquired = {}
    for item in raw["items"]:
        u = item["umm"]
        d = u["DataGranule"]
        if d["DayNightFlag"] == "Night":
            continue
        if d["DayNightFlag"] != "Day" or u["Platforms"][0]["ShortName"] != platform:
            raise ValueError("Unexpected acquisition")
        collection = u["CollectionReference"]
        if collection["ShortName"] != product or collection["Version"] != "6.1":
            raise ValueError("Changed MODIS collection")
        dates = u["TemporalExtent"]["RangeDateTime"]
        start, end = [datetime.fromisoformat(dates[f+"DateTime"].replace("Z", "+00:00"))
                      for f in ("Beginning", "Ending")]
        if start in acquired or (end-start).total_seconds() != 300:
            raise ValueError("Repeated or nonstandard granule period")
        geometry = u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
        poly, = geometry["GPolygons"]
        p = poly["Boundary"]["Points"]
        ring = [(q["Longitude"], q["Latitude"]) for q in p]
        if len(ring) != 5 or ring[0] != ring[-1]:
            raise ValueError("Expected four footprint corners and closure")
        identifier, = [k["Identifier"] for k in d["Identifiers"] if k["IdentifierType"] == "ProducerGranuleId"]
        if not identifier.startswith(product+start.strftime(".A%Y%j.%H%M.061.")):
            raise ValueError("Granule identifier and timestamp disagree")
        acquired[start] = end, ring[:4], identifier
    return acquired


def pair(root, *, strict=False):
    registry = images(root, strict=strict)
    for platform, prefix in NAME.items():
        geometry = granules(root, platform, prefix+"03", strict)
        radiance = granules(root, platform, prefix+"02QKM", strict)
        if not geometry.keys() == radiance.keys():
            raise ValueError("Geolocation and radiance footprints have different acquisition dates")
        for t in sorted(geometry):
            end, ring, geo_id = geometry[t]
            other, corners, rad_id = radiance[t]
            if end != other or ring != corners:
                raise ValueError("Mismatched MODIS corners or acquisition times")
            points = {axis+str(k): value for k, p in enumerate(ring)
                      for axis, value in zip(("lon", "lat"), p, strict=True)}
            yield dict(image_id=registry[str(t.date()), platform], platform=platform,
                       start_utc=t.strftime("%Y-%m-%dT%H:%MZ"), end_utc=end.strftime("%Y-%m-%dT%H:%MZ"),
                       geolocation=geo_id, radiance=rad_id, **points)


def near_track(point, ring):
    """Approximate center line from the two broad scan-edge WGS84 midpoints."""
    endpoints = []
    for i in (0, 2):
        a, b = ring[i:i+2]
        if not 2000 < GEOD.inv(*a, *b)[2]/1000 < 2600:
            raise ValueError("Review the cross-track edge assumption")
        endpoints.append(GEOD.npts(*a, *b, 1)[0])
    p, q = endpoints
    bearing, _, length = GEOD.inv(*p, *q)
    if not 1700 < length/1000 < 2300:
        raise ValueError("Check along-track extent")

    def sample(d):
        subpoint = GEOD.fwd(*p, bearing, d)[:2]
        angle, _, distance = GEOD.inv(*point, *subpoint)
        return (distance/1000, angle % 360)

    def objective(d):
        return sample(d)[0]

    res = minimize_scalar(objective, method="bounded", bounds=(0, length), options={"xatol": .05})
    if not res.success:
        raise ValueError("Failed to locate nearest orbit point")
    at = min([0., res.x, length], key=objective)
    distance, angle = sample(at)
    return distance, angle, bool(at < 100 or at > length-100)


def parallax(distance_km, feature_km):
    """Angle at ground to a nominal satellite and ground offset for an elevated target."""
    r, s = RADIUS_KM, RADIUS_KM+ORBIT_KM
    a = distance_km/r
    zenith = math.atan2(s*math.sin(a), s*math.cos(a)-r)
    if not 0 <= zenith < math.pi/2:
        raise ValueError("Outside the geometric horizon")
    radial = r*math.cos(zenith)
    line = math.sqrt(radial**2+2*r*feature_km+feature_km**2)-radial
    offset = r*math.atan2(line*math.sin(zenith), r+line*math.cos(zenith))
    return math.degrees(zenith), offset


GRANULES = "9a95ea405585315906040f8fe178fe3d35b609d046546884e17ef5d143f802c6"
SCENES = "7b18fddc18fb12b6cd176e518145b8c22310497de74dc86fd8c9d931d97de105"


def offsets(rows):
    """The CMR footprint is a broad search filter, not the WMS pixel provenance."""
    counts = Counter(r["image_id"] for r in rows)
    for r in rows:
        ring = [(float(r["lon"+str(i)]), float(r["lat"+str(i)])) for i in range(4)]
        for name, point in (("vent", VENT), ("village", weather.VILLAGE)):
            distance, azimuth, edge = near_track(point, ring)
            zenith, _ = parallax(distance, 1.)
            shift = {f"shift_{h}km": round(parallax(distance, h)[1], 4) for h in (1, 4, 7)}
            yield dict(image_id=r["image_id"], platform=r["platform"], start_utc=r["start_utc"],
                       end_utc=r["end_utc"], candidates=counts[r["image_id"]], target=name,
                       at_segment_end=int(edge), to_track_km=round(distance, 3),
                       toward_track_deg=round(azimuth, 3), zenith_deg=round(zenith, 3),
                       **shift,
                       shift_4km_minus100=round(parallax(max(0, distance-100.), 4.)[1], 4),
                       shift_4km_plus100=round(parallax(distance+100., 4.)[1], 4))


def evaluate(registry, rows, scenes):
    expected = registry
    hits = {(r["date_utc"], r["platform"]) for r in scenes}
    if (len(hits) != len(scenes) or hits != set(expected) or not all(
            s["sector"] in ("clear", "partial", "blocked") and s["reading"].strip() and s["apparent"].strip()
            for s in scenes)):
        raise ValueError("Incomplete manual scene inventory")
    ids = Counter(r["image_id"] for r in rows)
    if set(ids) != set(registry.values()):
        raise ValueError("Incomplete radiance or geolocation coverage")
    counts = {}
    for platform in NAME:
        suffix = NAME[platform]
        reads = [s for s in scenes if s["platform"] == platform]
        selected = [r for r in rows if r["platform"] == platform]
        for r in selected:
            t = datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(r["end_utc"].replace("Z", "+00:00"))
            if (registry[str(t.date()), platform] != r["image_id"]
                    or (end-t).total_seconds() != 300 or t.minute % 5 != 0
                    or any(not r[field].startswith(suffix+code+t.strftime(".A%Y%j.%H%M.061."))
                           for field, code in (("geolocation", "03"), ("radiance", "02QKM")))):
                raise ValueError("Acquisition date, granule or platform mismatch")
        n = Counter(ids[expected[s["date_utc"], platform]] for s in reads)
        counts[platform] = dict(daytime_granules=len(selected), candidates_per_scene=dict(sorted(n.items())),
                                visible_sector=dict(sorted(Counter(s["sector"] for s in reads).items())))
    return counts


def build(root=None, *, strict=False):
    sources = {SOURCE/"scenes.csv": SCENES, SOURCE/"granules.csv": GRANULES}
    if strict and not root:
        raise ValueError("Supply original GIBS and CMR responses for strict verification")
    for path, digest in sources.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed source {path.name}")
    granule_path = SOURCE/"granules.csv"
    if root and weather.csv_data(pair(root, strict=strict)) != granule_path.read_bytes():
        raise ValueError("Changed public MODIS granule inventory")
    rows = read_csv(granule_path)
    scenes = read_csv(SOURCE/"scenes.csv")
    stats = evaluate(images(), rows, scenes)
    geometry = list(offsets(rows))
    body = weather.csv_data(geometry)
    stats["parallax"] = dict(nominal_orbit_km=ORBIT_KM, radius_km=RADIUS_KM,
                             endpoint_count=sum(r["at_segment_end"] for r in geometry),
                             comparisons=len(geometry), sha256=sha256(body).hexdigest())
    return {"offsets.csv": body, "coverage.json": json_bytes(stats)}


def run(root=None, *, strict=False, verify=False, folder=OUT):
    for name, body in build(root, strict=strict).items():
        target = folder / name
        if verify:
            if target.read_bytes() != body:
                raise ValueError(f"Changed MODIS summary {name}")
        else:
            folder.mkdir(exist_ok=True, parents=True)
            target.write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.originals, strict=args.strict, verify=args.verify, folder=args.output)
