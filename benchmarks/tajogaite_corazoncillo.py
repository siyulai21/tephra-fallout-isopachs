"""Recover three late Corazoncillo section curves and inspect site support.

The primary survey is unchanged. Figure 3a is the native data panel from
Biass et al. (2024), CC BY 4.0, 10.1007/s00445-023-01700-w. The article
itself and the geocoded source views remain in a local verification cache.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zlib

import numpy as np
from PIL import Image
from pyproj import Transformer

from benchmarks import tajogaite_idw as idw
from benchmarks.tajogaite_partition import AUDIT, FITTING, VENT
from benchmarks.tajogaite_recording import GEOD, read as read_csv
from benchmarks.tajogaite_sources import ASH_HASH, check

PROJECT = Transformer.from_crs(4326, 32628, always_xy=True)
PANEL = AUDIT / "figures" / "biass-fig3a.png"
OUTPUT = AUDIT / "biass-sections.json"
VIEW = AUDIT / "biass-support.json"
# Three approximate circle centres in Fig. 1c. North is towards the top.
ANCHORS = {"LP5": (1543, 499), "LP68": (1593, 351), "LP75": (1503, 301)}
# Name, roof notes and dates transcribed from Biass et al. Online Resource 1.
# The paper's DSLP18 observation is *adjacent* to the surveyed structure.
PROPERTIES = {
    "DSLP-6": (10, "2022-05-17", -17.882672, 28.609499, "58", "roof of structure II"),
    "DSLP-8": (14, "2022-05-18", -17.881182, 28.608810, "50–60", "flat concrete roofs"),
    "DSLP-18": (33, "2022-05-17", -17.882365, 28.608551, "", "property near road cut"),
}
# Fig. 3a terminal segments. Colour separation uses one channel difference per curve.
# Search windows reflect slope and vertical position on the original grid.
BANDS = {"LP5": (-.50, 61), "LP68": (-.64, 90), "LP75": (-.40, 163)}


def sources():
    names = {"impacts.pdf", "impactsM1.pdf", "cor-2021.jpg", "cor-2024.jpg"}
    archive = {}
    for row in read_csv(AUDIT / "literature.csv"):
        file = row["inspection"].split()[0]
        if file in names:
            if file in archive or not row["url"].startswith("https://"):
                raise ValueError("Unexpected Corazoncillo source")
            archive[file] = row
    if set(archive) != names:
        raise ValueError("Missing original source")
    return archive


def native(cache, download):
    """Retrieve and verify the two original articles and historical site checks."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, info in sources().items():
        path = cache / name
        if not path.exists() and download:
            with urlopen(info["url"], timeout=120) as response:
                raw = response.read()
            if sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Source hash changed at {name}")
            path.write_bytes(raw)
        check(path, info["sha256"])
    article = (cache / "impacts.pdf").read_bytes()

    def array(start, size, height, width):
        stream = zlib.decompress(article[start:start+size])
        return np.frombuffer(stream, dtype=np.uint8).reshape(height, width, 3)

    # Flate image XObjects 50 and 120 in the pinned publisher PDF.
    layout = array(463649, 6296594, 2144, 2032)
    chart = array(7200035, 629250, 1917, 1299)[:600]
    points = {}
    for code, (x, y) in ANCHORS.items():
        r, g, b = layout[y-11:y+11, x-11:x+11].transpose(2, 0, 1)
        v, u = np.where((r > 200) & (g < 100) & (b < 50))
        if not 250 <= len(v) < 275:
            raise ValueError("Revisit the orange outcrop circles")
        points[code] = dict(x=round(float(u.mean())+x-11, 4), y=round(float(v.mean())+y-11, 4),
                            pixels=len(u))
    # White interior and bounding dark strokes of the 250 m bar.
    bar = np.flatnonzero(layout[690, 1180:1370].sum(axis=1) > 700) + 1180
    if not np.array_equal(bar, np.arange(1196, 1351)):
        raise ValueError("Review the 250 m scale")
    return chart, points


def axes(chart):
    # Five thickness ticks. Use the centre of the tick ink, not OCR text position.
    shade = 255. - chart[:, 156:165].mean(axis=(1, 2))
    pixels = []
    for y in (17, 155, 294, 433, 571):
        rows = np.arange(y-4, y+5)
        pixels.append(float(np.average(rows, weights=shade[rows])))
    levels = np.arange(80., -1., -20.)
    convert = np.polyfit(pixels, levels, 1)
    if abs(np.polyval(convert, pixels)-levels).max() > .05:
        raise ValueError("Ambiguous thickness calibration")
    return pixels, convert


def trace(chart, code, convert):
    r, g, b = chart[:, 850:920].astype(float).transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    x += 850
    slope, approximate = BANDS[code]
    near = abs(y-(slope*(x-907) + approximate)) < 9
    colour = {"LP5": g-r, "LP68": r-g, "LP75": g-b}[code]
    intensity = np.where(near, np.maximum(colour, 0.), 0.)
    mass = intensity.sum(axis=0)
    # The final straight segment meets a butt-ended cap. Recover the x position
    # by dividing the integrated terminal colour by the per-column colour.
    results = []
    for first in (857, 868, 881):
        full = np.arange(first, 902)-850
        centre = ((intensity*y).sum(axis=0)[full] / mass[full])
        line = np.polyfit(x[0, full], centre, 1)
        error = abs(np.polyval(line, x[0, full]) - centre).max()
        end = first-.5 + mass[first-850:].sum()/mass[full].mean()
        final = np.polyval(line, end)
        depth = np.polyval(convert, final)
        if not (907. < end < 908. and error < .10 and np.isfinite(depth)):
            raise ValueError(f"Check thickness and overlap for {code}")
        results.append(dict(first_column=first, slope=round(float(line[0]), 5),
                            max_deviation_px=round(float(error), 3), x=round(float(end), 3),
                            y=round(float(final), 3), cm=round(float(depth), 3)))
    # Bracket reading error with earlier columns and centre of the full ink.
    # These numerical comparisons do not quantify field uncertainty.
    thick = (intensity[:, 55:59] > 40)
    marked = np.where(thick)[0]
    extent = np.polyval(convert, [marked.max()+.5, marked.min()-.5])
    return dict(terminal_runs=results, last_ink_cm=extent.round(2).tolist(),
                approximate_cm=round(float(np.mean([p["cm"] for p in results])), 1))


def reconstructed(xy):
    """Why do the raster and field section totals differ? Use the tested source weighting."""
    left, dx, _, top, _, dy = idw.FOOTPRINT["geotransform"]
    labels = list(xy)
    east = np.array([xy[k]["easting"] for k in labels])
    north = np.array([xy[k]["northing"] for k in labels])
    j = np.floor((east-left)/dx).astype(int)
    i = np.floor((north-top)/dy).astype(int)
    centres = np.column_stack((left+(j+.5)*dx, top+(i+.5)*dy))
    model = idw.locations()
    pred, d, ids, w = idw.interpolate(centres, model)
    refilled, _, _, _ = idw.interpolate(centres, idw.locations(omit_dsm=True))
    dsm = model[2][ids] > 415
    terms = w * model[1][ids] * dsm
    out = {}
    for index, name in enumerate(labels):
        out[name] = dict(
            idw_row_0=int(i[index]), idw_col_0=int(j[index]),
            recovered_cm=round(float(np.float32(pred[index])), 3),
            nearest_m=round(float(d[index, 0]), 1),
            neighbour_ids=[f"S{q:03}" for q in model[2][ids[index]]],
            dsm_neighbours=int(dsm[index].sum()),
            dsm_weight=round(float(np.sum(w[index] * dsm[index])), 5),
            dsm_contribution_cm=round(float(terms[index].sum()), 3),
            refilled_without_dsm_cm=round(float(refilled[index]), 3))
    return out


def identify(positions):
    rows = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    if any(rows[k]["kind"] for k in ANCHORS):
        raise ValueError("These external comparisons are now fitted")

    def lonlat(k):
        return float(rows[k]["longitude"]), float(rows[k]["latitude"])

    def local(k):
        return np.array(PROJECT.transform(*lonlat(k)))

    def xy(k):
        return np.array([positions[k]["x"], -positions[k]["y"]])

    # Use only the two positions anchored by workbook records. Check LP75,
    # the close neighbour LP17 and sensitivity to graphical scale convention.
    known = ["LP5", "LP68"]
    observed = np.linalg.norm(local("LP5")-local("LP68")) / np.linalg.norm(xy("LP5")-xy("LP68"))
    maps = []
    for width in (155., 157., 159.):
        scale = 250. / width
        offset = np.mean([local(k)-xy(k)*scale for k in known], axis=0)

        def delta(symbol, site):
            return round(float(np.linalg.norm(xy(symbol)*scale + offset - local(site))), 2)
        maps.append(dict(bar_px=width, lp5_m=delta("LP5", "LP5"), lp68_m=delta("LP68", "LP68"),
                         predicted_lp75_m=delta("LP75", "LP75"), alternative_lp17_m=delta("LP75", "LP17")))
    if not all(row["predicted_lp75_m"] < 5 < row["alternative_lp17_m"] for row in maps):
        raise ValueError("Reconsider LP75 and LP17")
    links = {}
    for source, (page, date, lon, lat, cm, type_) in PROPERTIES.items():
        distances = {k: round(GEOD.inv(lon, lat, *lonlat(k))[2], 2) for k in (*ANCHORS, "LP17")}
        links[source] = dict(page=page, date=date, longitude=lon, latitude=lat,
                             reported_cm=cm, location=type_, separations_m=distances)
    orthophoto = {}
    for code in ANCHORS:
        e, n = local(code)
        orthophoto[code] = dict(easting=round(float(e), 2), northing=round(float(n), 2),
                                x=round(float((e-217700)*2-.5), 2),
                                y=round(float((3168400-n)*2-.5), 2))
    return dict(fig1_m_per_px=round(float(observed), 4), location_checks=maps,
                properties=links, pnoa_2021_2024=orthophoto, source_interpolation=reconstructed(orthophoto))


def build(cache=None, download=False):
    outputs = {}
    if cache:
        chart, positions = native(cache, download)
        if PANEL.exists():
            if not np.array_equal(chart, np.asarray(Image.open(PANEL))):
                raise ValueError("Biass chart pixels or source have changed")
        else:
            stream = io.BytesIO()
            Image.fromarray(chart).save(stream, format="PNG", optimize=True)
            outputs[PANEL] = stream.getvalue()
    else:
        chart = np.asarray(Image.open(PANEL))
        positions = json.loads(OUTPUT.read_text())["fig1_circle_centres"]
    if chart.shape != (600, 1299, 3):
        raise ValueError("Unexpected chart crop")
    ticks, convert = axes(chart)
    rows = {k: trace(chart, k, convert) for k in ANCHORS}
    layers = {"H": 8.5, "G": 1 + 3.5, "E_F": 3.5, "D": [2., 3.],
              "Cfine": 2.5, "Ccoarse": 6., "B": 12., "A": 22.}
    totals = [sum(v[i] if isinstance(v, list) else v for v in layers.values()) for i in (0, 1)]
    result = dict(source_sha256={k: r["sha256"] for k, r in sources().items()},
                  panel_rgb_sha256=sha256(chart.tobytes()).hexdigest(),
                  ticks_px=np.round(ticks, 4).tolist(), cm_per_px=round(float(-convert[0]), 6),
                  section_readings=rows, fig1_circle_centres=positions, **identify(positions),
                  dslp6_layers_cm=layers, dslp6_component_sum_cm=totals)
    outputs[OUTPUT] = (json.dumps(result, indent=2)+"\n").encode()
    return outputs


def support(folder, cache):
    """Keep direct pointwise posterior checks separate from raster samples."""
    from osgeo import gdal
    gdal.UseExceptions()
    archive = folder / "archive-probes.json"
    report = json.loads((folder / "report.json").read_text())
    data = json.loads(archive.read_text())
    inventory = AUDIT / "archive-sites.json"
    if (report["input_sha256"] != sha256(FITTING.read_bytes()).hexdigest()
            or report["artifacts_sha256"][archive.name] != sha256(archive.read_bytes()).hexdigest()
            or data["inventory_sha256"] != sha256(inventory.read_bytes()).hexdigest()):
        raise ValueError("Mismatched wrapped results")
    wrapped = {r["id"]: r for r in data["sites"]}
    coords = {r["id"]: r for r in json.loads(inventory.read_text())["sites"]}
    dataset = gdal.Open(str(check(cache / "ash.tif", ASH_HASH)))
    left, dx, _, top, _, dy = dataset.GetGeoTransform()
    predictions = {}
    for key in ANCHORS:
        lon, lat = coords[key]["longitude"], coords[key]["latitude"]
        e, n = PROJECT.transform(lon, lat)
        j, i = int(np.floor((e-left)/dx)), int(np.floor((n-top)/dy))
        array = dataset.ReadAsArray(j-5, i-5, 11, 11)
        if (wrapped[key]["coincident_row_ids"] or array.min() < 0 or
                np.linalg.norm([lon-VENT[0], lat-VENT[1]]) >= .025):
            raise ValueError("Unexpected location or support")
        predictions[key] = dict(q025_50_975_primary_cm=np.round(wrapped[key]["latent_cm"], 4).tolist(),
                                idw_row_0=i, idw_col_0=j, centre_cm=round(float(array[5, 5]), 3),
                                min_22m_cm=round(float(array.min()), 3), max_22m_cm=round(float(array.max()), 3))
    result = dict(archive_predictions_sha256=report["artifacts_sha256"][archive.name],
                  inventory_sha256=data["inventory_sha256"], fitting_sha256=report["input_sha256"],
                  raster_sha256=ASH_HASH, checks=predictions)
    return (json.dumps(result, indent=2)+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--folder", type=Path, help="Also compare existing predictions and the source raster with GDAL")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not args.cache and (args.download or args.folder or not args.verify):
        parser.error("Either use --verify or give a local cache for reconstruction")
    files = build(args.cache, args.download)
    if args.folder:
        files[VIEW] = support(args.folder, args.cache)
    for path, raw in files.items():
        if args.verify:
            if path.read_bytes() != raw:
                raise ValueError(f"Revisit {path.name}")
        else:
            path.write_bytes(raw)
