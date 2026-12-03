"""Register the Kearney et al. Figure 1a northern locality symbols against independent coastlines."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares, root

FIGURE_SHA = "cc78664c59b3578406c230bb7d5774888c822dae47eed9f092857a59935e5416"
COAST_SHA = "271f1c4c1908312bac6b29d158ea1356544beafc129f260005300913aa5ea283"
AUDIT = Path("data/audits/Campanian-Ignimbrite/northern-flank")
WINDOW = (4, 32, 42, 58)


def coastline(path):
    if sha256(path.read_bytes()).hexdigest() != COAST_SHA:
        raise ValueError("Expected the archived Natural Earth 1:50m geometry")
    lines = []
    for feature in json.loads(path.read_text())["features"]:
        geometry = feature["geometry"]
        parts = geometry["coordinates"] if geometry["type"] == "MultiLineString" else [geometry["coordinates"]]
        for part in parts:
            line = np.asarray(part)
            if ((line[:, 0] > 0) & (line[:, 0] < 49) & (line[:, 1] > 26) & (line[:, 1] < 63)).any():
                lines.append(line)
    return lines


def project(parameters, lonlat):
    lon, lat = np.deg2rad(parameters[:2])
    lam, phi = np.deg2rad(lonlat).T
    unit = np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))
    axes = [[-np.sin(lon), np.cos(lon), 0],
            [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
            [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]]
    local = unit @ np.asarray(axes).T
    plane = local[:, :2] / (1 + parameters[2] * (1 - local[:, 2:]))
    return plane @ parameters[3:7].reshape(2, 2) + parameters[-2:]


def register(rgb, lines):
    # Fit only map shorelines, reserving labelled site offsets as independent checks.
    water = (rgb[:, :, 2] - rgb[:, :, 1] > 22) & (rgb[:, :, 2] - rgb[:, :, 0] > 30) & (rgb[:, :, 0] < 130)
    water = ndimage.binary_closing(water)
    distance = ndimage.distance_transform_edt(~(water ^ ndimage.binary_erosion(water)))
    sample = RegularGridInterpolator(tuple(np.arange(n) for n in water.shape), distance,
                                     bounds_error=False, fill_value=0)
    points = np.unique(np.round(np.vstack(lines) * 12), axis=0) / 12
    lon, lat = points.T
    points = points[(lon > 2) & (lon < 44) & (lat > 28) & (lat < 61)]
    camera = np.array([26., 45., 1.3, 2045., 6., 8., -2045., 482., 467.])
    for scale in (7, 5, 3, 2, 1.5):
        x, y = project(camera, points).T
        field = points[(x > 12) & (x < 940) & (y > 13) & (y < 970) & ~((x < 288) & (y > 925))]
        def residual(candidate):
            return sample(project(candidate, field)[:, ::-1])
        camera = least_squares(residual, camera, loss="soft_l1", f_scale=scale, x_scale="jac").x
    return camera, np.percentile(residual(camera), [50, 90, 95]).tolist()


def symbols(rgb, color, tolerance):
    labels, _ = ndimage.label(np.abs(rgb - color).max(axis=2) < tolerance)
    points = []
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == label)
        if 34 <= len(y) <= 200 and all(7 <= b.stop - b.start <= 19 for b in box):
            points.append((box[1].start + x.mean(), box[0].start + y.mean()))
    return np.asarray(points)


def geographic_frame(ax, lines, bounds):
    xmin, xmax, ymin, ymax = bounds
    ax.add_collection(LineCollection(lines, colors="#96a9a9", linewidths=0.65))
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad((ymin + ymax) / 2)))
    ax.grid(alpha=.18)


def run(figure, coast, output):
    if sha256(figure.read_bytes()).hexdigest() != FIGURE_SHA:
        raise ValueError("Expected the publisher's 1496 × 991 source pixels")
    original = Image.open(figure).convert("RGB")
    rgb = np.asarray(original, dtype=float)[:, :955]
    lines = coastline(coast)
    camera, residual = register(rgb, lines)
    xy = symbols(rgb, [250, 247, 246], 7)
    ll = np.asarray([root(lambda p: project(camera, [p])[0] - point, [20, 44]).x for point in xy])
    xmin, xmax, ymin, ymax = WINDOW
    keep = (ll[:, 0] >= xmin) & (ll[:, 0] <= xmax) & (ll[:, 1] >= ymin) & (ll[:, 1] <= ymax)
    data = pd.DataFrame(np.c_[xy[keep], ll[keep]], columns=["x_px", "y_px", "map_lon", "map_lat"])
    data = data.sort_values("y_px").reset_index(drop=True)
    data.insert(0, "id", [f"K{i:02d}" for i in range(1, len(data) + 1)])
    decisions = pd.read_csv(AUDIT / "figure-decisions.csv")
    if len(data) != len(decisions) or data.id.tolist() != decisions.id.tolist():
        raise ValueError("Reconcile source symbol IDs before publication")
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "figure-centres.csv", index=False, float_format="%.3f")
    controls = np.array([[15.61, 40.93], [24.22, 40.97], [26.33, 39.10], [37.19467, 41.47767]])
    green = symbols(rgb, [82, 201, 73], 12)
    offset = np.linalg.norm(project(camera, controls)[:, None] - green, axis=2).min(axis=1)
    report = dict(source_sha256=FIGURE_SHA, coastline_sha256=COAST_SHA, image_size=list(original.size),
                  pixel_origin="top left", window_lonlat=list(WINDOW), camera=camera.tolist(),
                  shore_distance_percentiles_px=dict(zip(("50", "90", "95"), residual)),
                  labelled_site_distances_px=dict(zip(("Monticchio", "Tenaghi", "Megali Limni", "GC3"), offset)))
    (output / "registration.json").write_text(json.dumps(report, indent=2) + "\n")

    fig, (full, detail) = plt.subplots(1, 2, figsize=(11.8, 5.1), width_ratios=[1, 1.15], layout="constrained")
    geographic_frame(full, lines, (3, 42, 30, 59))
    geographic_frame(detail, lines, (12, 29, 40.1, 48.4))
    full.set_title("Figure 1a  ·  Regional context", loc="left")
    detail.set_title("Localities reviewed north of Campi Flegrei", loc="left")
    full.scatter(*ll.T, s=10, c="#aaa9a5", edgecolors="none", label="Other separable white symbols")
    full.scatter(*controls.T, s=22, c="#487847", label="Four named records")
    full.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, fill=False, ec="#546477", ls="--"))
    for ax in (full, detail):
        ax.scatter(data.map_lon, data.map_lat, c="#a43b18", s=24, zorder=4)
        ax.scatter(14.14, 40.83, marker="*", s=95, color="#151d24", zorder=5)
    for r in data.itertuples():
        delta = {"K04": (5, 7), "K06": (6, -6), "K07": (-20, -10),
                 "K08": (5, -7), "K09": (4, -8)}.get(r.id, (5, 3))
        detail.annotate(r.id, (r.map_lon, r.map_lat), xytext=delta, textcoords="offset points", fontsize=8)
    full.legend(loc="upper left", fontsize=7, framealpha=.96)
    fig.savefig(output / "numbered-map.png", dpi=155)
    plt.close(fig)

    fig, axs = plt.subplots(2, 5, figsize=(9.0, 3.7), layout="constrained")
    pixels = Image.new("RGB", (5 * 47, 2 * 47))
    for i, (ax, r) in enumerate(zip(axs.flat, data.itertuples(), strict=True)):
        x, y = round(r.x_px), round(r.y_px)
        crop = original.crop((x-23, y-23, x+24, y+24))
        pixels.paste(crop, ((i % 5) * 47, (i // 5) * 47))
        ax.imshow(crop, interpolation="nearest")
        ax.set_title(f"{r.id}   ({x}, {y})", fontsize=9)
        ax.axis("off")
    fig.savefig(output / "source-details.png", dpi=145)
    pixels.save(output / "source-pixels.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", required=True, type=Path)
    parser.add_argument("--coastline", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.figure, args.coastline, args.output)
