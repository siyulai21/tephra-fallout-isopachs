"""Optional online rebuild of the small source extracts for Tajogaite.

Uses GDAL Python bindings and pyproj. The ordinary field audit runs offline and
has no GDAL dependency. The large upstream raster stays in an ignored cache.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/tajogaite-2021"
SHORE = ROOT / "src/empirical_isopach/assets/shorelines/shore-13.zip"
SHORE_HASH = "9d21afdc24ab1ae267e901510b2b06d539a94d91d186c5e1b4218c4cf1110ccd"
VENT = (-17.8647, 28.6126)
ASH_HASH = "bc1084d04d4bcddbe2a5a0fcf5a83eec489c19998d0637851f20bca9f4673f5b"
IGN_HASH = "bab2b6fb9733fc41fe374eca58bf7c69d042d6c62f279bdb6b75ebf50d694576"
REMOTE = {
    "cop30m.tif": (
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N28_00_W018_00_DEM/"
        "Copernicus_DSM_COG_10_N28_00_W018_00_DEM.tif",
        "1db0ade007bd132c0e07035d9060e35192c577c9acbd41c5a2ffc44c10719109"),
    "ezcover18.tif": (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
        "ESA_WorldCover_10m_2021_v200_N27W018_Map.tif",
        "2fea9e0606f99d4c0cae23faccab35173cd0693b64d13a48ac3505aae6339ade"),
    "shatto.zip": (
        "https://zenodo.org/api/records/8338991/files/ash-idw.zip/content",
        "8f26880e292957d5d745d7e5d22f2c80a7dd66ae13d066a678ff02ef38052ee5"),
    "bon23data.xlsx": (
        "https://ndownloader.figshare.com/files/40550567",
        "328af7a3f846ec650ea0317d837fdfc6fbccd860606bae059fa199bdc60656dc"),
    "romero-s2.xlsx": (
        "https://ars.els-cdn.com/content/image/1-s2.0-S0377027322001731-mmc2.xlsx",
        "d0285ad63012ed32992125dc7e4956a98da13a18e387c1a0af0baa1ac4bd221b"),
    "lava13.zip": (
        "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR546/"
        "EMSR546_AOI01_GRA_MONIT13_r1_RTP01_v1_vector.zip",
        "7cca0fc41f2bc5ec0cbab6ecd48af69b9c81aa38c682cc6078b9d03ddf731822"),
    "lava18.zip": (
        "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR546/"
        "EMSR546_AOI01_GRA_MONIT18_r1_RTP01_v1_vector.zip",
        "06afbed69e6b659d2ae51abffb0ab4278028ecf9a2e4057b706f16dbee19f92e"),
    "bon-Table3.pdf": (
        "https://ndownloader.figshare.com/files/40550600",
        "51234dbc671792cf2bbea9dc3048e6d66df78b533bc16367e52641a0ab27a834"),
    "bon-Table6.pdf": (
        "https://ndownloader.figshare.com/files/40550609",
        "ebb5ba60c918f21b63446721014a2f340d006e355b6a1ebd6407d0c7bb26acd2"),
    "lava.zip": (
        "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR546/"
        "EMSR546_AOI01_GRA_MONIT63_r1_RTP01_v1_vector.zip",
        "148a05c6e205b87c31716d59659a53ebd6e8ca89d8731e57052e3c2fcb50ae26"),
}


def check(path, expected):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 at {path}")
    return path


def upstream(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in REMOTE.items():
        dest = directory / name
        if not dest.exists() and download:
            with TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / name
                with urlopen(url, timeout=180) as response, staged.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=2**20)
                check(staged, digest).rename(dest)
        else:
            check(dest, digest)
    raster = directory / "ash.tif"
    if not raster.exists():
        with TemporaryDirectory(dir=directory) as tmp, ZipFile(directory / "shatto.zip") as z:
            staged = Path(tmp) / raster.name
            with z.open("ash-idw-2m.tif") as stream, staged.open("wb") as output:
                shutil.copyfileobj(stream, output, length=2**20)
            check(staged, ASH_HASH).rename(raster)
    else:
        check(raster, ASH_HASH)


def extracts(directory, name, members):
    """Copy selected uncompressed members verbatim into a deterministic ZIP."""
    result = io.BytesIO()
    with ZipFile(directory / name) as source, ZipFile(result, "w") as out:
        for member in members:
            entry = ZipInfo(member)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, source.read(member))
    return result.getvalue()


def specimen_copy(original):
    """Remove the Office editor's absolute folder only. Preserve all worksheet bytes."""
    identity = REMOTE["bon23data.xlsx"][1]
    source = check(original, identity)
    stream = io.BytesIO()
    members = {}
    workbook = "xl/workbook.xml"
    pattern = (rb'<mc:AlternateContent xmlns:mc="[^"]+"><mc:Choice Requires="x15">'
               rb'<x15ac:absPath url="[^"]+" xmlns:x15ac="[^"]+"/></mc:Choice></mc:AlternateContent>')
    with ZipFile(source) as before, ZipFile(stream, "w") as after:
        names = before.namelist()
        if (len(names) != len(set(names)) or workbook not in names
                or sum(s.startswith("xl/worksheets/") for s in names) != 14):
            raise ValueError("Unexpected workbook structure")
        for name in names:
            data = before.read(name)
            if name == workbook:
                data, count = re.subn(pattern, b"", data)
                if count != 1 or b"absPath" in data:
                    raise ValueError("Unexpected Office editor metadata")
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            after.writestr(entry, data)
    copy = stream.getvalue()
    with ZipFile(source) as before, ZipFile(io.BytesIO(copy)) as after:
        if before.namelist() != after.namelist():
            raise ValueError("Workbook members differ")
        for name in names:
            a, b = before.read(name), after.read(name)
            if (a != b) != (name == workbook):
                raise ValueError(f"Unexpected change to {name}")
            members[name] = sha256(b).hexdigest()
        old = sha256(before.read(workbook)).hexdigest()
    note = dict(doi="10.3389/feart.2023.1166073.s001", upstream_sha256=identity,
                copy_sha256=sha256(copy).hexdigest(),
                removed="xl/workbook.xml mc:AlternateContent/mc:Choice containing only x15ac:absPath (editor folder)",
                old_workbook_xml_sha256=old,
                preservation="Every other member identical after decompression. ZIP timestamps and permissions normalized.",
                uncompressed_member_sha256=members)
    return {"bonadonna-gsd.xlsx": copy,
            "bonadonna-gsd-changes.json": (json.dumps(note, indent=2) + "\n").encode()}


def survey_extras(directory):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as bundle:
        for step, filename in [(13, "lava13.zip"), (18, "lava18.zip"), (63, "lava.zip")]:
            name = f"EMSR546_AOI01_GRA_MONIT{step}_observedEventA_r1_v1.json"
            with ZipFile(directory / filename) as original:
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                bundle.writestr(entry, original.read(name))
    return {"emsr546-areas.zip": stream.getvalue(),
            "bonadonna-trays.pdf": (directory / "bon-Table3.pdf").read_bytes(),
            "bonadonna-fragmentation.pdf": (directory / "bon-Table6.pdf").read_bytes()}


def csv_bytes(columns, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def copernicus(zip_path, crs):
    """The final rapid map has eleven vents and one lava polygon. Ignore other layers."""
    from osgeo import ogr, osr

    def source(kind):
        file = f"EMSR546_AOI01_GRA_MONIT63_observedEvent{kind}_r1_v1.shp"
        dataset = ogr.Open(f"/vsizip/{zip_path.resolve()}/{file}")
        layer = dataset.GetLayer(0)
        if layer.GetSpatialRef().GetAuthorityCode(None) != "4326":
            raise ValueError("Unexpected Copernicus coordinates")
        for feature in layer:
            yield feature.GetFID(), feature["obj_desc"], feature.GetGeometryRef().Clone()

    points = [(i, desc, f"{pt.GetX():.9f}", f"{pt.GetY():.9f}") for i, desc, pt in source("P")]
    if len(points) != 11 or {p[1] for p in points} != {"Vent"}:
        raise ValueError("Expected only the eleven mapped vents")
    ((_, desc, lava),) = source("A")
    if desc != "Lava flow":
        raise ValueError("Check the final monitored flow outline")
    geographic = osr.SpatialReference()
    geographic.ImportFromEPSG(4326)
    geographic.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    lava.Transform(osr.CoordinateTransformation(geographic, crs))
    # The MONIT63 ring self-touches near 215927.4 E, 3170267.8 N. Split
    # the touching ring with GEOS and ensure projected area is conserved.
    area = lava.GetArea()
    lava = lava.MakeValid()
    if not lava.IsValid() or abs(lava.GetArea() - area) > .01:
        raise ValueError("Repair changed the published footprint")
    return csv_bytes(("ogr_fid", "obj_desc", "longitude", "latitude"), points), lava


def island():
    """Decode the project's GSHHG 2.3.7 polygon surrounding the eruption."""
    import numpy as np
    from osgeo import ogr
    from pyproj import Transformer

    project = Transformer.from_crs(4326, 32628, always_xy=True)
    with ZipFile(check(SHORE, SHORE_HASH)) as z, np.load(io.BytesIO(z.read("f/16/11/1"))) as data:
        coords = np.cumsum(data["delta"], axis=0, dtype=np.int64) * 1e-6
        rings, polygons = data["rings"], data["polygons"]
    for first, end in zip(polygons[:-1], polygons[1:]):
        outer = coords[rings[first]:rings[first + 1]]
        if np.all(outer.min(axis=0) < VENT) and np.all(outer.max(axis=0) > VENT):
            shape = ogr.Geometry(ogr.wkbPolygon)
            for i in range(first, end):
                ring = ogr.Geometry(ogr.wkbLinearRing)
                xy = project.transform(*coords[rings[i]:rings[i + 1]].T)
                for x, y in zip(*xy):
                    ring.AddPoint_2D(x, y)
                shape.AddGeometry(ring)
            if not shape.IsValid() or not 680e6 < shape.GetArea() < 740e6:
                raise ValueError("Unexpected shoreline geometry")
            return shape
    raise ValueError("La Palma polygon missing")


def centre_mask(ds, geometry, row, height):
    """Rasterise the polygon at the original pixel centres in a short row strip."""
    from osgeo import gdal, ogr

    source = ogr.GetDriverByName("Memory").CreateDataSource("")
    layer = source.CreateLayer("feature", ds.GetSpatialRef(), geometry.GetGeometryType())
    obj = ogr.Feature(layer.GetLayerDefn())
    obj.SetGeometry(geometry)
    layer.CreateFeature(obj)
    out = gdal.GetDriverByName("MEM").Create("", ds.RasterXSize, height, 1, gdal.GDT_Byte)
    out.SetProjection(ds.GetProjection())
    gt = list(ds.GetGeoTransform())
    gt[3] += row * gt[5]
    out.SetGeoTransform(gt)
    gdal.RasterizeLayer(out, [1], layer, burn_values=[1])
    return out.ReadAsArray().astype(bool)


def ign_geometry(crs):
    from osgeo import ogr, osr

    raw = gzip.decompress((SOURCE / "la-palma-ign-2026.geojson.gz").read_bytes())
    if sha256(raw).hexdigest() != IGN_HASH:
        raise ValueError("Unexpected IGN shoreline")
    shoreline = ogr.CreateGeometryFromJson(raw.decode())
    geo = osr.SpatialReference()
    geo.ImportFromEPSG(4326)
    geo.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    shoreline.Transform(osr.CoordinateTransformation(geo, crs))
    if not shoreline.IsValid():
        raise ValueError("Invalid projected IGN shoreline")
    return shoreline


def delta_check(ds, lava, shoreline, elevation):
    """Check the western deltas against the older DEM mask at the IDW cell centres."""
    import math
    from osgeo import gdal

    xmin, xmax, ymin, ymax = lava.GetEnvelope()
    gt = ds.GetGeoTransform()
    c = math.floor((xmin - gt[0]) / 2)
    r = math.floor((gt[3] - ymax) / 2)
    w = math.ceil((xmax - gt[0]) / 2) - c
    h = math.ceil((gt[3] - ymin) / 2) - r
    bbox = (gt[0] + 2*c, gt[3] - 2*(r+h), gt[0] + 2*(c+w), gt[3] - 2*r)
    tile = gdal.Warp("", elevation, format="MEM", dstSRS="EPSG:32628", outputBounds=bbox,
                     width=w, height=h, resampleAlg="near", errorThreshold=0.)
    flow = centre_mask(tile, lava, 0, h)
    post = centre_mask(tile, shoreline, 0, h)
    new = flow & (tile.ReadAsArray() == 0)
    covered = ds.ReadAsArray(c, r, w, h) != ds.GetRasterBand(1).GetNoDataValue()
    return dict(flow_m2=4 * int(flow.sum()), flow_outside_ign_m2=4 * int((flow & ~post).sum()),
                flow_on_zero_elevation_m2=4 * int(new.sum()),
                of_which_inside_ign_m2=4 * int((new & post).sum()),
                of_which_idw_valid_m2=4 * int((new & covered).sum()))


def raster_check(ds, lava, land, ign, elevation):
    """Integrate the released grid, including zeros and excluding its actual NoData sentinel."""
    import numpy as np
    from pyproj import Proj, Transformer

    w, h, gt = ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()
    band = ds.GetRasterBand(1)
    nd = band.GetNoDataValue()
    if (w, h) != (14417, 22780) or gt[1:3] != (2., 0.) or gt[4:] != (0., -2.) or nd > -1e38:
        raise ValueError("Unexpected IDW grid or missing data convention")
    x = gt[0] + 2 * (np.arange(w) + .5)
    projection = Proj(32628)
    inverse = Transformer.from_crs(32628, 4326, always_xy=True)
    vx, vy = projection(*VENT)
    stats = {}
    min_scale, max_scale = float("inf"), 0.
    # Estimate geodetic area at every column centre, halfway down each 512 m strip.
    for j in range(0, h, 256):
        n = min(256, h - j)
        values = band.ReadAsArray(0, j, w, n)
        valid = values != nd
        if not valid.any():
            continue
        if np.any(values[valid] < 0) or not np.isfinite(values[valid]).all():
            raise ValueError("Unexpected non-physical raster value")
        y = gt[3] - 2 * (j + np.arange(n) + .5)
        lon, lat = inverse.transform(x, np.full(w, y.mean()))
        scale = 1. / projection.get_factors(lon, lat).areal_scale
        min_scale, max_scale = min(min_scale, scale.min()), max(max_scale, scale.max())
        shore = centre_mask(ds, land, j, n)
        flow = centre_mask(ds, lava, j, n)
        modern = centre_mask(ds, ign, j, n)
        near = (x - vx)**2 + (y[:, None] - vy)**2 <= 500**2
        masks = {
            "valid": valid,
            "positive": values > 0,
            "inside_gshhg": valid & shore,
            "outside_gshhg": valid & ~shore,
            "inside_ign": valid & modern,
            "outside_ign": valid & ~modern,
            "inside_emsr546": valid & flow,
            "outside_emsr546": valid & ~flow,
            "within_500m": valid & near,
            "outside_union_of_flow_and_500m_disk": valid & ~(near | flow),
        }
        for key, mask in masks.items():
            acc = stats.setdefault(key, [0, 0., 0., 0., 0.])
            count = mask.sum(axis=0)
            totals = values.sum(axis=0, where=mask, dtype=np.float64)
            acc[0] += int(count.sum())
            acc[1] += float(totals.sum())
            acc[2] += float(count @ scale)
            acc[3] += float(totals @ scale)
            acc[4] = max(acc[4], float(values.max(where=mask, initial=0)))
    masks = {}
    for name, (count, total, cells, scaled, peak) in stats.items():
        masks[name] = dict(cells=count, projected_m2=4 * count, projected_m3=round(total * .04, 3),
                           estimated_m2=round(cells * 4), estimated_m3=round(scaled * .04),
                           max_cm=round(peak, 6))
    return dict(crs="EPSG:32628", columns=w, rows=h, geotransform=gt, nodata=nd, origin_lonlat=VENT,
                lava_polygon_m2=round(lava.GetArea()), island_polygon_m2=round(land.GetArea()),
                ground_per_projected_m2=[round(float(min_scale), 8), round(float(max_scale), 8)],
                ign_polygon_m2=round(ign.GetArea()), deltas=delta_check(ds, lava, ign, elevation), masks=masks)


def samples(ds, points, flow, land, ign, elevation, cover):
    """Nearest pixel containing the point. Never use this value as an observation."""
    from osgeo import gdal, ogr

    from pyproj import Transformer

    to_degrees = Transformer.from_crs(32628, 4326, always_xy=True)

    def cell(dataset, lon, lat):
        c, r = map(int, gdal.ApplyGeoTransform(gdal.InvGeoTransform(dataset.GetGeoTransform()), lon, lat))
        return float(dataset.ReadAsArray(c, r, 1, 1)[0, 0])

    src = ogr.Open(f"/vsizip/{points.resolve()}/ash-points/ash-points.shp")
    layer = src.GetLayer(0)
    if layer.GetSpatialRef().GetAuthorityCode(None) != "32628":
        raise ValueError("Unexpected source projection")
    inv = gdal.InvGeoTransform(ds.GetGeoTransform())
    rows = []
    for f in layer:
        pt = f.GetGeometryRef()
        col, row = map(int, gdal.ApplyGeoTransform(inv, pt.GetX(), pt.GetY()))
        value = float(ds.GetRasterBand(1).ReadAsArray(col, row, 1, 1)[0, 0])
        if value < 0:
            raise ValueError("No data at a source coordinate")
        coords = to_degrees.transform(pt.GetX(), pt.GetY())
        rows.append((f.GetFID() + 1, col, row, f"{value:.9g}", int(flow.Intersects(pt)),
                     int(ign.Intersects(pt)), f"{land.Distance(pt):.1f}", f"{cell(elevation, *coords):.1f}",
                     int(cell(cover, *coords))))
    return csv_bytes(("fid", "col_0", "row_0", "raster_cm", "inside_emsr546", "inside_ign",
                      "outside_gshhg_m", "glo30_m", "worldcover_2021"), rows)


def build(directory):
    from osgeo import gdal, ogr

    gdal.UseExceptions()
    ogr.UseExceptions()
    gdal.SetCacheMax(64 * 2**20)
    ds = gdal.Open(str(directory / "ash.tif"))
    if ds.GetSpatialRef().GetAuthorityCode(None) != "32628":
        raise ValueError("Expected WGS 84 / UTM zone 28N")
    vents, lava = copernicus(directory / "lava.zip", ds.GetSpatialRef())
    land, ign = island(), ign_geometry(ds.GetSpatialRef())
    elevation = gdal.Open(str(directory / "cop30m.tif"))
    cover = gdal.Open(str(directory / "ezcover18.tif"))
    if any(x.GetSpatialRef().GetAuthorityCode(None) != "4326" for x in (elevation, cover)):
        raise ValueError("Expected geographic DEM and land cover tiles")
    files = {
        **survey_extras(directory),
        "ash-points.zip": extracts(directory, "shatto.zip", [
            f"ash-points/ash-points.{suffix}" for suffix in ("cpg", "dbf", "prj", "qmd", "shp", "shx")]),
        "romero-lu.zip": extracts(directory, "romero-s2.xlsx", [
            "xl/workbook.xml", "xl/sharedStrings.xml", "xl/worksheets/sheet1.xml", "xl/worksheets/sheet2.xml"]),
        **specimen_copy(directory / "bon23data.xlsx"),
        "emsr546-vents.csv": vents,
        "idw-cells.csv": samples(ds, directory / "shatto.zip", lava, land, ign, elevation, cover),
        "idw-footprint.json": (json.dumps(raster_check(ds, lava, land, ign, elevation), indent=2) + "\n").encode(),
    }
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Cache for the large original downloads")
    parser.add_argument("--download", action="store_true", help="Retrieve missing public upstream files")
    parser.add_argument("--verify", action="store_true", help="Compare to the tracked extracts without writing")
    args = parser.parse_args()
    upstream(args.directory, args.download)
    files = build(args.directory)
    if args.verify:
        for name, payload in files.items():
            if (SOURCE / name).read_bytes() != payload:
                raise ValueError(f"Source derivative differs at {name}")
    else:
        SOURCE.mkdir(parents=True, exist_ok=True)
        for name, payload in files.items():
            (SOURCE / name).write_bytes(payload)
    print(f"{len(files)} Tajogaite source extracts {'verified' if args.verify else 'written'}")


if __name__ == "__main__":
    main()
