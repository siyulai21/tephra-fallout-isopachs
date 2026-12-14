"""Resolve six mapped forest plots and a twelve-plot image table against the station data.

This supplementary crosswalk never contributes additional likelihood rows.
The optional --cache stage recovers independent terrain checks from GLO-30.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zlib

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate
from scipy.optimize import least_squares

from benchmarks.tajogaite_sources import ROOT, REMOTE, SOURCE, VENT, ASH_HASH, check

AUDIT = ROOT / "data/audits/tajogaite-2021"
FIG = AUDIT / "figures/medina-fig1.jpg"
PDF_HASH = "051f7ea768baab5922529062b2e4d65457b3da59a3bac683be260de376258139"
FIG_HASH = "c620a07e702f5ae51a451fa6a93dd741dbef7e21d90d1390780d663c91bfba92"
GUERRERO_PDF = "83b84200ad726bd5324046b17c2973c703fd4da99197c37ab9ae5c8e540450be"
GUERRERO_RGB = "7dc62949b97712b5ec8cc468c304317e4e8af75aa02dbd73bb09b1c6ee0463e1"
GEOD = Geod(ellps="WGS84")
PROJECT = Transformer.from_crs(4326, 32628, always_xy=True)
# Pixel indices in Medina et al. Fig. 1 in MONIT63 observedEventP order.
GREEN = [(521,682), (513,676), (507,683), (474,657), (481,663), (451,640),
         (484,653), (458,645), (513,661), (493,694), (495,674)]
# Study plot, blue symbol seed, text in Fig. 1, treatment category in Tables 1
# and 3, distance in §2.2 and most plausible correspondence if established.
BLUE = [
    ("M01", 616, 556, "49,5 cm.", 45, 1.5, ""),
    ("M02", 574, 617, "75 cm.", 75, .75, ""),
    ("M03", 518, 702, ">150 cm.", 150, .15, ""),
    ("M04", 590, 885, "12 cm.", 10, 2., "S338"),
    ("M05", 588, 1132, "6 cm.", 5, 4., "S343"),
    ("M06", 638, 1402, "1 cm.", 1, 7., "S346"),
]
# Guerrero-Campos et al. (2025), Fig. 1, original 2008 by 1419 pixel image.
# No coordinate transfer from this oblique rendering. CR1 is partially hidden.
FOREST = [
    ("CR1", "Crater 1", 801, 340, "0.0", "> 150", ""),
    ("CR2", "Crater 2", 799.5, 352.5, "0.1", "> 150", ""),
    ("CR3", "Crater 3", 799.5, 376.5, "0.4", "> 150", ""),
    ("VS", "Volcán de San Juan", 915.5, 462.5, "1.5", "17", ""),
    ("LE", "Llano de Los Ejes", 858.5, 522.5, "1.8", "12", "S338"),
    ("HS", "Hoyo de La Sima", 834.5, 581, "2.3", "10", "S335"),
    ("LC", "Los Campanarios", 767, 615.5, "2.8", "20", "S339"),
    ("FC1", "Fuencaliente 1", 830, 687, "3.2", "7", "S342"),
    ("FC2", "Fuencaliente 2", 825.5, 780, "4.0", "6", "S343"),
    ("FC3", "Fuencaliente 3", 822.5, 877.5, "4.7", "4", "S344"),
    ("FC4", "Fuencaliente 4", 833.5, 974.5, "5.5", "2", "S345"),
    ("FC5", "Fuencaliente 5", 856.5, 1124, "6.5", "1", "S346"),
]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def serial(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def colour_centres():
    image = np.array(Image.open(check(FIG, FIG_HASH)))
    if image.shape != (1450, 2079, 3):
        raise ValueError("Select the full embedded JPEG")
    r, g, b = image.transpose(2, 0, 1)

    def centre(x, y, mask, half):
        v, u = np.where(mask[y-half:y+half+1, x-half:x+half+1])
        if len(u) < 10:
            raise ValueError("Review colour or symbol")
        return (x + u.mean() - half, y + v.mean() - half)

    green = (r > 118) & (g > 190) & (b < 65)
    blue = (r < 62) & (g < 180) & (b > 182)
    return (np.array([centre(x, y, green, 3) for x, y in GREEN]),
            np.array([centre(x, y, blue, 8) for _, x, y, *_ in BLUE]))


def axes(px, metres):
    return np.array([np.polyfit(px[:, i], metres[:, i], 1) for i in (0, 1)])


def project(fit, xy):
    return fit[:, 1] + fit[:, 0] * xy


def controls(green):
    vents = read(SOURCE / "emsr546-vents.csv")
    if [int(s["ogr_fid"]) for s in vents] != list(range(11)):
        raise ValueError("Check the Copernicus crosswalk")
    craters = np.array([PROJECT.transform(float(s["longitude"]), float(s["latitude"])) for s in vents])
    initial = axes(green, craters)
    rows = []
    for i, (uv, en) in enumerate(zip(green, craters, strict=True)):
        omit = np.arange(len(green)) != i
        check_fit = axes(green[omit], craters[omit])
        rows.append(dict(ogr_fid=i, x_pixel=f"{uv[0]:.3f}", y_pixel=f"{uv[1]:.3f}",
                         east_m=f"{en[0]:.2f}", north_m=f"{en[1]:.2f}",
                         in_sample_m=f"{np.linalg.norm(project(initial, uv) - en):.2f}",
                         leave_one_out_m=f"{np.linalg.norm(project(check_fit, uv) - en):.2f}"))
    return initial, rows


def terrain(folder, initial):
    """Independently align the mapped relief to GLO-30 on nonoverlapping tiles."""
    from osgeo import gdal
    gdal.UseExceptions()
    elev = gdal.Open(str(check(folder / "cop30m.tif", REMOTE["cop30m.tif"][1])))
    im = np.asarray(Image.open(FIG)).mean(2)
    (m, a), (q, b) = initial
    # The local DEM follows source x=-30...1169, y=480...1499.
    bound = (a - 30.5*m, b + 1499.5*q, a + 1169.5*m, b + 479.5*q)
    ref = gdal.Warp("", elev, format="MEM", outputBounds=bound, width=1200, height=1020,
                    dstSRS="EPSG:32628", resampleAlg="cubic", errorThreshold=0.)
    gy, gx = np.gradient(ref.ReadAsArray(), -q, m)
    hill = (1 + (gy + gx)/np.sqrt(2)) / np.sqrt(1 + gx**2 + gy**2)

    def contrast(v):
        log = np.log(np.maximum(v, 30))
        hp = gaussian_filter(log, 2) - gaussian_filter(log, 8)
        return np.clip(hp / (.012 + np.sqrt(gaussian_filter(hp**2, 12))), -2, 2)

    plate, dem = contrast(im), contrast(hill*170)
    results = []
    for y in range(610, 1405, 188):
        for x in range(100, 1130, 195):
            u, v = x + 30, y - 480
            sample = plate[y-79:y+79, x-79:x+79]
            target = dem[v-96:v+96, u-96:u+96]
            cross = correlate(target, sample, mode="valid", method="fft")
            squares = correlate(target**2, np.ones_like(sample), mode="valid", method="fft")
            scores = cross / np.sqrt(squares * np.sum(sample**2))
            j, i = np.unravel_index(np.argmax(scores), scores.shape)
            results.append(dict(x_pixel=x, y_pixel=y, delta_col=int(i)-17, delta_row=int(j)-17,
                                ncc=f"{scores[j,i]:.3f}"))
    return results


def secondary(tiles, initial):
    flagged = [r for r in tiles if float(r["ncc"]) >= .50 and max(abs(int(r[k])) for k in
               ("delta_col", "delta_row")) < 17]
    xy = np.array([(int(r["x_pixel"]), int(r["y_pixel"])) for r in flagged])
    offsets = np.array([(int(r["delta_col"]), int(r["delta_row"])) for r in flagged])
    if not (len(tiles) == 30 and len(xy) >= 18):
        raise ValueError("Revisit the terrain registration")
    return axes(xy, project(initial, xy + offsets)), len(flagged)


def candidate_plots(fit, initial, blue):
    sites = read(AUDIT / "shatto-points.csv")
    coords = np.array([(float(s["utm28n_east_m"]), float(s["utm28n_north_m"])) for s in sites])
    result = []
    for pixel, (label, _, _, text, group, radius, peer) in zip(blue, BLUE, strict=True):
        location = project(fit, pixel)
        pos = PROJECT.transform(*location, direction="INVERSE")
        azimuth, _, distance = GEOD.inv(*VENT, *pos)
        d = np.linalg.norm(coords-location, axis=1)
        nearby = int(np.argmin(d[:415]))
        if peer and (sites[nearby]["id"] != peer or sites[nearby]["ash_field"] != text.split()[0]):
            raise ValueError("Recheck overlap with the Shatto field records")
        item = dict(id=label, marker_x=f"{pixel[0]:.2f}", marker_y=f"{pixel[1]:.2f}", printed=text,
                    category_cm=group, nominal_km=radius,
                    easting=f"{location[0]:.1f}", northing=f"{location[1]:.1f}",
                    longitude=f"{pos[0]:.6f}", latitude=f"{pos[1]:.6f}",
                    bearing_deg=f"{azimuth%360:.1f}", range_m=f"{distance:.1f}",
                    registration_change_m=f"{np.linalg.norm(location-project(initial,pixel)):.1f}",
                    nearest_field=sites[nearby]["id"], nearest_field_m=f"{d[nearby]:.1f}",
                    nearest_field_cm=sites[nearby]["ash_field"], nearest_all=sites[np.argmin(d)]["id"],
                    nearest_all_m=f"{min(d):.1f}", possible_repeat=peer)
        result.append(item)
    return result


def other_transect():
    field = {r["id"]:r for r in read(AUDIT / "shatto-points.csv")}
    distances = {r["id"]:r["distance_m"] for r in read(AUDIT / "placement.csv")}
    rows = []
    for i, (code, name, x, y, radius, label, peer) in enumerate(FOREST):
        if peer and label != field[peer]["ash_field"]:
            raise ValueError("Possible plot match disagrees in depth")
        offset = round(float(distances[peer]) - float(radius)*1000, 1) if peer else ""
        rows.append(dict(id=code, plot=name, image_x=x, image_y=y, table_row=i+1, printed_km=radius,
                         printed_cm=label, possible_repeat=peer, radius_difference_m=offset))
    return rows


def linkage(plots, plots6):
    """Examine an alternative distance datum, conditional on eight proposed links.

    Frame is WGS84 UTM 28N in metres. Residuals use ellipsoidal ranges. These
    are consistency checks of candidate matches and supply no new positions.
    """
    field = {r["id"]: r for r in read(AUDIT / "shatto-points.csv")}

    def point(row):
        return [float(row["utm28n_east_m"]), float(row["utm28n_north_m"])]
    integer = [k for k, row in field.items()
               if all(abs(z - round(z)) < 1e-6 for z in point(row))]
    if integer != [f"S{i:03}" for i in range(331, 347)]:
        raise ValueError("Revisit Shatto positioning strata")
    candidates = [row for row in plots if row["possible_repeat"]]
    keys = [r["possible_repeat"] for r in candidates]
    locations = np.array([point(field[k]) for k in keys])
    printed = np.array([float(r["printed_km"])*1000. for r in candidates])
    xy = np.array([(r["image_x"], r["image_y"]) for r in candidates])
    fit = axes(xy, locations)
    discrepancy = np.linalg.norm(project(fit, xy) - locations, axis=1)
    origin = np.array(PROJECT.transform(*VENT))
    lon, lat = PROJECT.transform(*locations.T, direction="INVERSE")

    def errors(offset):
        u, v = PROJECT.transform(*(origin + offset), direction="INVERSE")
        return GEOD.inv(np.full(len(lon), u), np.full(len(lat), v), lon, lat)[2] - printed

    def rounded(array):
        return np.round(array, 1).tolist()

    proposed = least_squares(errors, [0., 0.], diff_step=1e-5)
    if not proposed.success:
        raise ValueError("Revisit the assumed forest-plot matches")
    omitted = []
    for i in range(len(candidates)):
        q = least_squares(lambda v: np.delete(errors(v), i), proposed.x, diff_step=1e-5)
        if not q.success:
            raise ValueError("Check forest radius inversion")
        omitted.append(errors(q.x)[i])
    m03 = next(r for r in plots6 if r["id"] == "M03")
    m03xy = np.array([float(m03["easting"]), float(m03["northing"])])
    craters = read(SOURCE / "emsr546-vents.csv")
    near = {r["ogr_fid"]: np.array(PROJECT.transform(
                float(r["longitude"]), float(r["latitude"]))) - origin for r in craters}

    def rms(x):
        return round(float(np.mean(np.square(errors(x)))**.5), 1)
    base = errors(np.zeros(2))
    residual = base - base.mean()
    return dict(
        integer_utm_block=integer, plot_order=[r["id"] for r in candidates], proposed_matches=keys,
        image_axes_residual_m=rounded(discrepancy),
        effective_origin_residual_m=rounded(base), effective_origin_rmse_m=rms(np.zeros(2)),
        constant_distance_offset_m=round(float(base.mean()), 1), after_constant_offset_m=rounded(residual),
        monitor63_origin_rmse_m={key: rms(delta) for key, delta in near.items()},
        m03_origin_residual_m=rounded(errors(m03xy-origin)), m03_rmse_m=rms(m03xy-origin),
        fitted_utm_shift_m=rounded(proposed.x), fitted_origin_residual_m=rounded(errors(proposed.x)),
        fitted_origin_rmse_m=rms(proposed.x), leave_one_out_residual_m=rounded(np.array(omitted)))


def check_guerrero(path):
    """Check the private native figure in memory. No derived image is published."""
    source = check(path, GUERRERO_PDF).read_bytes()
    # Object 84 in the publisher PDF. Raw ICC colour bytes before rendering.
    data = zlib.decompress(source[56974:56974+4695987])
    if sha256(data).hexdigest() != GUERRERO_RGB:
        raise ValueError("Guerrero-Campos Fig. 1 stream differs")
    r, g, b = np.frombuffer(data, dtype=np.uint8).reshape(1419, 2008, 3).transpose(2, 0, 1)
    yellow = (r > 175) & (g > 175) & (b < 110)
    for code, _, x, y, *_ in FOREST:
        i, j = int(x), int(y)
        if yellow[j-6:j+7, i-6:i+7].sum() < 35:
            raise ValueError(f"Check the location of {code}")


def comparison_grid(folder, locations):
    from osgeo import gdal
    gdal.UseExceptions()
    tif = gdal.Open(str(check(folder / "ash.tif", ASH_HASH)))
    inverse = gdal.InvGeoTransform(tif.GetGeoTransform())
    rows = []
    for site in locations:
        col, row = (int(v) for v in gdal.ApplyGeoTransform(inverse, float(site["easting"]), float(site["northing"])))
        # The central pixel and neighbouring 41 x 41 cells diagnose only
        # compatibility with the released interpolation and positional scale.
        values = tif.ReadAsArray(col-20, row-20, 41, 41)
        if values.min() < 0:
            raise ValueError("Check IDW support near the study plot")
        rows.append(dict(id=site["id"], col_0=col, row_0=row, centre_cm=f"{values[20,20]:.2f}",
                         min_82m_cm=f"{values.min():.2f}", max_82m_cm=f"{values.max():.2f}"))
    return rows


def build(cache=None):
    green, blue = colour_centres()
    initial, craters = controls(green)
    terrain_path = AUDIT / "medina-terrain.csv"
    tiles = terrain(cache, initial) if cache else read(terrain_path)
    if len(tiles) != 30:
        raise ValueError("Incomplete terrain comparison")
    fit, n = secondary(tiles, initial)
    locations = candidate_plots(fit, initial, blue)
    compare_path = AUDIT / "medina-idw.csv"
    cells = comparison_grid(cache, locations) if cache else read(compare_path)
    if [r["id"] for r in cells] != [r["id"] for r in locations]:
        raise ValueError("Review the plot field crosswalk")
    metadata = dict(source_pdf=PDF_HASH, medina_figure1=FIG_HASH, initial_axes=initial.round(7).tolist(),
                    adjusted_axes=fit.round(7).tolist(), pixel_15km_bar=436,
                    bar_ground_km=round(float(436 * fit[0, 0]) / 1000, 3),
                    selected_tiles=n, terrain_sha256=sha256(serial(tiles)).hexdigest(),
                    comparison_sha256=sha256(serial(cells)).hexdigest())
    transect = other_transect()
    links = linkage(transect, locations)
    return {terrain_path: serial(tiles), compare_path: serial(cells),
            AUDIT / "medina-controls.csv": serial(craters),
            AUDIT / "medina-plots.csv": serial(locations),
            AUDIT / "medina-registration.json": (json.dumps(metadata, indent=2) + "\n").encode(),
            AUDIT / "guerrero-plots.csv": serial(transect),
            AUDIT / "guerrero-linkage.json": (json.dumps(links, indent=2) + "\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Rebuild terrain comparison with GDAL and original GLO-30 and IDW files")
    parser.add_argument("--medina-pdf", type=Path, help="Recover original embedded image from the CSIC PDF")
    parser.add_argument("--guerrero-pdf", type=Path, help="Check the original Scientific Reports Fig. 1 markers locally")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.guerrero_pdf:
        check_guerrero(args.guerrero_pdf)
    if args.medina_pdf:
        data = check(args.medina_pdf, PDF_HASH).read_bytes()[23144:23144 + 354029]
        if sha256(data).hexdigest() != FIG_HASH:
            raise ValueError("Review embedded Fig. 1 JPEG stream")
        if not args.verify:
            FIG.write_bytes(data)
    for path, data in build(args.cache).items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Recheck plot transect at {path}")
        else:
            path.write_bytes(data)
    print("Checked 6 Medina and 12 Guerrero-Campos plots")
