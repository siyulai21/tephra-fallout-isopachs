"""Independent checks of median inversion, hidden contour levels and local directions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR
from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.visualization.deposit_field import polar_nodes, read_grid
from src.empirical_isopach.visualization.deposit_maps import INK, colours, panel, regular_axes
from src.empirical_isopach.visualization.style import case_subtitle
from .catalogue import result_home
from .local_maps import terrain_credit
from .local_review import read_json, shape_rows, validate


def inversion_error(deposit, grid, data, latitude):
    """Re-evaluate the mixture CDF at every grid median without calling the quantile solver."""
    radii, xy, axis = polar_nodes(data, latitude, *grid.log10_cm.shape)
    np.testing.assert_allclose(radii, grid.radii)
    np.testing.assert_allclose(axis, grid.axis)
    xy = np.vstack((np.zeros((len(grid.angles), 2)), xy))
    values = grid.log10_cm.ravel() * np.log(10.)
    residual = np.empty_like(values)
    for start in range(0, len(xy), 256):
        part = slice(start, start + 256)
        residual[part] = abs(deposit.regional.distribution(xy[part]).cdf(values[part]) - .5)
    if not np.all(residual < 1.e-8):
        raise ArithmeticError("Median grid failed independent CDF check")
    return dict(nodes=len(values), maximum_cdf_error=residual.max())


def profiles(folder, meta):
    """Direction of highest primary thickness on rings, with uncertainty at two opposing bearings."""
    dep = read(folder / "posterior.npz", meta)
    cfg = dep.regional.continuation
    axis = dep.regional.axis
    degrees = np.arange(360)
    angle = np.deg2rad(degrees)
    unit = np.column_stack((axis * np.sin(angle), np.cos(angle) / axis))
    for radius in (3, 6, 9, 12, 24, 48):
        q = np.exp(dep.quantiles(radius * unit, (.025, .5, .975)))
        row = dict(mode=cfg.mode, radius_km=radius, peak_azimuth_deg=q[1].argmax(), peak_cm=q[1].max())
        for bearing in (120, 300):
            for label, value in zip(("lo", "median", "hi"), q[:, bearing], strict=True):
                row[f"b{bearing}_{label}_cm"] = value
        yield row


def pinatubo(record, trial, output):
    """The rejected tilt is a separate experiment preserved in PR 102."""
    data, meta = audited_data(record["path"])
    cases = (("Tilt experiment (PR 102)", trial, "tilt-only"),
             ("Local direction and preceding release", result_home(record), CROSSWIND_POLAR))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.3), dpi=160)
    fig.subplots_adjust(left=.07, right=.98, top=.79, bottom=.17, wspace=.22)
    title = record["presentation"]
    fig.text(.06, .924, title["title"], weight="bold", color=INK, fontsize=16)
    fig.text(.06, .875, case_subtitle(title), color=INK, fontsize=10)
    fig.text(.97, .92, "12, 13 and 14 cm   ·   13 cm in purple", ha="right", color="#77246c", fontsize=11)
    resolutions = set()
    rows = []
    for ax, (name, folder, mode) in zip(axes, cases, strict=True):
        _, receipt, grid = validate(folder, data, meta, mode)
        grades = np.asarray(receipt["levels_cm"])
        limits = np.array(receipt["map_views"]["proximal"]["bounds_km"])
        handles, view = panel(ax, grid, data, meta, limits, grades, colours(len(grades)), 1, None)
        resolutions.add(view["dem"]["arcseconds"])
        x, y = regular_axes(limits, 520)
        ax.contour(x, y, grid.on_grid(x, y), levels=np.log10([12., 13., 14.]),
                   colors=[INK, "#86236e", INK], linestyles="solid", linewidths=1.1, zorder=4)
        ax.set_title(name, loc="left", fontsize=11, color=INK, weight="bold", pad=8)
        for row in shape_rows(grid, receipt):
            if row["level_cm"] in (12., 13., 14.):
                rows.append(dict(mode=mode, grid_sha256=receipt["median_grid_sha256"], **row))
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(.5, .049),
               frameon=False, fontsize=9)
    terrain_credit(fig, resolutions, 7.3)
    fig.savefig(output / "pinatubo.jpg", pil_kwargs={"quality": 94, "subsampling": 0, "optimize": True})
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "pinatubo.csv", index=False, float_format="%.12g")


def stress_tail(folders, data, meta, output):
    """Continue both An-ei volume ensembles one step beyond the previous budget."""
    runs = {}
    for folder in folders:
        dep = read(folder / "posterior.npz", meta)
        run = joint_volumes(dep, data, meta["vent_lonlat"][1], counts=(16384, 65536))
        del run["final_draws_km3"]
        runs[dep.regional.continuation.mode] = run
    (output / "anei-tail.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--pinatubo-tilt", type=Path, required=True, help="PR 102 signed tilt-only packet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = {d["slug"]: d for d in datasets()}
    pinatubo(records["pinatubo-1991-layer-c"], args.pinatubo_tilt, args.output)
    errors = []
    for slug in ("minoan", "sakurajima-anei"):
        record = records[slug]
        data, meta = audited_data(record["path"])
        folder = result_home(record)
        previous = args.reference / "eruptions" / slug / "results" / folder.name
        if slug == "minoan":
            rings = [row for f in (previous, folder) for row in profiles(f, meta)]
            pd.DataFrame(rings).to_csv(args.output / "rings.csv", index=False, float_format="%.12g")
        else:
            stress_tail((previous, folder), data, meta, args.output)
        dep = read(folder / "posterior.npz", meta)
        grid = read_grid(folder / "median-grid.npz")
        receipt = read_json(folder, "deposit.json")
        errors.append(dict(slug=slug, grid_sha256=receipt["median_grid_sha256"],
                           **inversion_error(dep, grid, data, meta["vent_lonlat"][1])))
    pd.DataFrame(errors).to_csv(args.output / "grid-check.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
