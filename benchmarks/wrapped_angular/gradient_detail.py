"""Probe the high contours that are hidden by the catalogue map limits."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.field import RegionalField, Deposit
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, TILT_ONLY, SOURCE_GRADIENT
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import PolarField, polar_nodes
from src.empirical_isopach.visualization.deposit_maps import INK, colours, panel, regular_axes
from src.empirical_isopach.visualization.style import case_subtitle
from .catalogue import result_home
from .gradient_maps import terrain_credit
from .gradient_probes import probe
from .gradient_review import validate, shape_rows
from .gradient_strength import product_support


def local_median(dep, data, latitude, template, extent):
    """Sample the new fit at the same native nodes, up to the edge of the diagnostic."""
    r, points, axis = polar_nodes(data, latitude, *template.log10_cm.shape)
    nr = np.searchsorted(r, extent) + 1
    na = len(template.angles)
    points = points[:(nr-1)*na]
    parts = [np.repeat(dep.quantiles(np.zeros((1, 2)), (.5,))[0], na)]
    for j in range(0, len(points), 256):
        parts.append(dep.quantiles(points[j:j+256], (.5,))[0])
    return PolarField(r[:nr], np.concatenate(parts).reshape(nr, na) / np.log(10.), axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("--scratch", "--tilt", "--output"):
        parser.add_argument(key, type=Path, required=True)
    args = parser.parse_args()
    cases = (("pinatubo-1991-layer-c", (12, 13, 14)), ("minoan", (32, 64, 128)))
    records = {d["slug"]: d for d in datasets()}
    labels = ("Released fit", "Tilt only", "Tilt + scatter", "Weaker tilt  /  sensitivity")
    fig, axes = plt.subplots(2, 4, figsize=(16, 10.8), dpi=150)
    fig.subplots_adjust(left=.05, right=.985, top=.845, bottom=.14, hspace=.6, wspace=.27)
    fig.text(.05, .95, "Directional support near the vent", color=INK, weight="bold", fontsize=18)
    fig.text(.985, .95, "Fixed diagnostic levels  /  primary median", color=INK, ha="right", fontsize=12)
    resolutions, rows = set(), []
    for i, (slug, diagnostic) in enumerate(cases):
        record = records[slug]
        data, meta = audited_data(record["path"])
        lat = meta["vent_lonlat"][1]
        refs = [(DEFAULT_CONTINUATION, result_home(record)), (TILT_ONLY, args.tilt / slug),
                (SOURCE_GRADIENT, args.scratch / slug)]
        native = [validate(folder, data, meta, mode) for mode, folder in refs]
        _, receipt, template = native[0]
        bounds = np.asarray(receipt["map_views"]["proximal"]["bounds_km"])
        geometry = product_support(data, lat)
        fit = Posterior.fit(data, lat, continuation=geometry)
        model = RegionalField.from_fit(fit)
        dep = Deposit(model, None, model.coherent())
        trial = local_median(dep, data, lat, template, max(48., np.linalg.norm(bounds)))
        detail = next((r for r in shape_rows(trial, receipt) if r["level_cm"] == 13), {})
        rows.append(dict(slug=slug, input_sha256=meta["input_sha256"], support=geometry.gradient,
                         passed=numerical_checks(fit.detail)["passed"], **probe(dep),
                         nearest_13cm_km=detail.get("nearest_km"), hull_deficit_13cm=detail.get("hull_deficit")))
        fields = [row[2] for row in native] + [trial]
        palette_levels = np.asarray(receipt["levels_cm"])
        position = .893 - i * .435
        presentation = receipt["presentation"]
        fig.text(.05, position, presentation["title"], weight="bold", fontsize=13, color=INK)
        fig.text(.05, position - .023, case_subtitle(presentation), color=INK, fontsize=10)
        text = "  ·  ".join(f"{x} cm" for x in diagnostic)
        fig.text(.985, position, f"{text}     /     {diagnostic[1]} cm in purple",
                 ha="right", fontsize=12, color="#6c2876")
        for ax, name, field in zip(axes[i], labels, fields, strict=True):
            handles, view = panel(ax, field, data, meta, bounds, palette_levels, colours(len(palette_levels)), 1, None)
            resolutions.add(view["dem"]["arcseconds"])
            x, y = regular_axes(bounds, 520)
            ax.contour(x, y, field.on_grid(x, y), levels=np.log10(diagnostic), colors=[INK, "#84277f", INK],
                       linestyles="solid", linewidths=.96, zorder=4)
            ax.set_title(name, loc="left", fontsize=11, weight="bold", color=INK)
            ax.set_title(f"{view['sites_in_frame']} sites", loc="right", fontsize=9, color=INK)
            if i == 0:
                legend = handles
    fig.legend(handles=legend, ncol=len(legend), loc="lower center", bbox_to_anchor=(.5, .052), frameon=False)
    terrain_credit(fig, resolutions, 10.8)
    fig.savefig(args.output / "high-contours.jpg", pil_kwargs={"quality": 94, "subsampling": 0, "optimize": True})
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.output / "high-contours.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
