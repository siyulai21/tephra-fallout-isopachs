"""Three-scale YTT comparison on the same 109-site evidence and the same physical windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.visualization.deposit_field import PolarField, sample_field
from src.empirical_isopach.visualization.deposit_integrals import within_cells
from src.empirical_isopach.visualization.deposit_maps import (
    draw_land,
    regular_axes,
    support_lines,
)

ROOT = Path("comparisons/wrapped-angular-covariance")
DEST = ROOT / "global-volumes/ytt-controls/full-fields"
NAMES = {
    "wrapped-angular-covariance": "Wrapped angular covariance",
    "directional": "Directional ensemble",
    "spherical-mixture": "Spherical mixture",
    "nested-isopachs": "Nested footprints",
}


def raw_model(family, work, data, meta):
    if family == "directional":
        from src.empirical_isopach.models.directional.multiscale.posterior import (
            DirectionalField,
        )
        from src.empirical_isopach.models.directional.multiscale.validation import (
            observations_digest,
        )

        folder = work / "directional/full"
        posterior = folder / "field.npz"
        fit = json.loads((folder / "fit.json").read_text())
        assert fit["training_identity"] == observations_digest(data) and fit[
            "packet_sha256"
        ] == digest(posterior)
        return (
            DirectionalField.load(posterior),
            posterior,
            {"training_identity": fit["training_identity"]},
        )
    if family == "nested-isopachs":
        from src.empirical_isopach.models.nested.footprints.continuous import FlowField
        from src.empirical_isopach.models.nested.report import MapView

        base = work / "nested/ytt"
        for folder in (
            base,
            base / "refinement",
            base / "refinement-24576",
            base / "rejuvenation",
        ):
            test = folder / "full-mapped-quantiles.json"
            if not test.exists():
                continue
            checks = json.loads(test.read_text())
            if checks["checks"][-1]["passed"]:
                break
        else:
            raise FileNotFoundError("Await the checked nested full map")
        fit = json.loads((folder / "full.json").read_text())
        posterior = folder / "full.npz"
        assert (
            fit["identity"]["train"] == data.row_ids.tolist()
            and fit["identity"]["input_sha256"] == meta["input_sha256"]
        )
        assert (
            digest(posterior)
            == fit["posterior_sha256"]
            == checks["identity"]["posterior_sha256"]
        )
        count = checks["checks"][-1]["draws"]
        return (
            MapView(FlowField.load(posterior).reduced(count)),
            posterior,
            {"population_and_map_checks": checks},
        )
    from src.empirical_isopach.models.extent_weights import calibration
    from src.empirical_isopach.models.extent_integrals import parent_fields
    from src.empirical_isopach.models.extent_review import ExtentView
    from src.probabilistic_isopach.global_volume import EarthDomain

    lat = meta["vent_lonlat"][1]
    folder = work / "spherical/posteriors/baseline"
    path = sorted(folder.glob("attempt-*.json"))[-1]
    fit = json.loads(path.read_text())
    posterior = path.with_suffix(".npz")
    h = sha256()
    d = data.canonical()
    for a in (
        d.xy,
        d.log_value,
        d.log_sd,
        d.censored,
        d.lower_censored,
        d.row_ids,
        d.interval_log_upper,
    ):
        h.update(np.asarray(a).tobytes())
    assert (
        h.hexdigest() == fit["signature"]["input_array_sha256"]
        and digest(posterior) == fit["posterior_sha256"]
    )
    cal = calibration("spherical-mixture", meta["input_sha256"], exclude_slug="ytt")
    domain = EarthDomain.wgs84(lat)
    previous = None
    history = []
    with np.load(posterior) as packet:
        available = packet["log_volume"].shape[1]
    counts = sorted(
        {min(k, available) for k in (64, 128, 256, 512, 1024, 2048, available)}
    )
    threshold = 0.035
    for count in counts:
        parent = parent_fields(
            folder,
            family,
            data,
            lat,
            states=cal["states"],
            spherical=posterior,
            count=count,
        )
        model = ExtentView(parent, domain, cal["weights"])
        # Refine at sites and over the unsampled part of the displayed deposit.
        theta = np.arange(32) * 2 * np.pi / 32
        radii = np.geomspace(5, 4000, 9)
        xy = np.vstack(
            (
                data.xy,
                np.stack(
                    (np.outer(radii, np.sin(theta)), np.outer(radii, np.cos(theta))),
                    axis=-1,
                ).reshape(-1, 2),
            )
        )
        z = model.central(xy)
        change = (
            None if previous is None else float(np.quantile(abs(z - previous), 0.95))
        )
        history.append(dict(draws_per_chain=count, p95_log10_change=change))
        if change is not None and change < threshold:
            break
        previous = z
    return (
        model,
        posterior,
        dict(
            calibration=cal,
            posterior_refinement=history,
            sampling_passed=fit["diagnostics"]["passed"],
            p95_log10_tolerance=threshold,
            map_draws_passed=change is not None and change < threshold,
        ),
    )


def evaluate(family, work):
    record = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(record["path"])
    dest = DEST / family
    dest.mkdir(parents=True, exist_ok=True)
    model, posterior, checks = raw_model(family, work, data, meta)
    field = sample_field(model, data, meta["vent_lonlat"][1])
    coarse = PolarField(field.radii[::2], field.log10_cm[::2, ::2], field.axis)
    v, areas = within_cells(field, [2, 8, 16, 32])
    v2, areas2 = within_cells(coarse, [2, 8, 16, 32])
    grid = dest / "median-grid.npz"
    np.savez_compressed(
        grid,
        radii_km=field.radii,
        log10_cm=field.log10_cm,
        axis=field.axis,
        input_sha256=meta["input_sha256"],
        posterior_sha256=digest(posterior),
    )
    shutil.copyfile(posterior, dest / "posterior.npz")
    receipt = dict(
        family=family,
        input_sha256=meta["input_sha256"],
        posterior_sha256=digest(posterior),
        median_grid_sha256=digest(grid),
        source_packet=posterior.relative_to(work).as_posix(),
        full_map_integral_km3=v,
        coarse_map_integral_km3=v2,
        levels_cm=[2, 8, 16, 32],
        areas_km2=areas.tolist(),
        coarse_areas_km2=areas2.tolist(),
        checks=checks,
    )
    (dest / "map.json").write_text(json.dumps(receipt, indent=2) + "\n")


def verify_fields(input_sha256):
    for name in NAMES:
        if name == "wrapped-angular-covariance":
            continue
        folder = DEST / name
        receipt = json.loads((folder / "map.json").read_text())
        assert receipt["input_sha256"] == input_sha256
        assert receipt["posterior_sha256"] == digest(folder / "posterior.npz")
        assert receipt["median_grid_sha256"] == digest(folder / "median-grid.npz")
        with np.load(folder / "median-grid.npz") as packet:
            assert str(packet["posterior_sha256"]) == receipt["posterior_sha256"]
            assert str(packet["input_sha256"]) == input_sha256
            field = PolarField(
                packet["radii_km"], packet["log10_cm"], float(packet["axis"])
            )
        volume, areas = within_cells(field, receipt["levels_cm"])
        np.testing.assert_allclose(volume, receipt["full_map_integral_km3"])
        np.testing.assert_allclose(areas, receipt["areas_km2"])


def retain_fit_receipts(work):
    for family in NAMES:
        if family == "wrapped-angular-covariance":
            continue
        dst = DEST / family
        record = json.loads((dst / "map.json").read_text())
        source = work / record["source_packet"]
        target = dst / "fit-diagnostics"
        target.mkdir(exist_ok=True)
        if family == "directional":
            receipts = [source.parent / "fit.json"]
        elif family == "spherical-mixture":
            receipts = sorted(source.parent.glob("attempt-*.json"))
        else:
            receipts = [
                f
                for f in (work / "nested/ytt").rglob("full*.json")
                if f.name != "full-progress.json"
            ]
        for f in receipts:
            rel = (
                f.relative_to(work / "nested/ytt")
                if family == "nested-isopachs"
                else Path(f.name)
            )
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)


def figure():
    record = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(record["path"])
    wrapped = result_home(record) / "wrapped-angular-covariance"
    verify_fields(meta["input_sha256"])
    info = json.loads((wrapped / "deposit.json").read_text())
    near = np.asarray(info["near_bounds_km"])
    full = np.asarray(info["full_bounds_km"])
    full = np.r_[
        np.minimum(full[:2], data.xy.min(axis=0) * 1.05),
        np.maximum(full[2:], data.xy.max(axis=0) * 1.05),
    ]
    half = np.sqrt(near[2] * np.max(abs(full)))
    bounds = (near, np.array([-half, -half, half, half]), full)
    levels = np.array([0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    colors = plt.get_cmap("viridis_r")(np.linspace(0.15, 0.91, len(levels)))
    fig, axes = plt.subplots(4, 3, figsize=(13, 14), layout="constrained")
    from src.empirical_isopach.models.directional.multiscale.posterior import (
        DirectionalField,
    )
    from src.empirical_isopach.models.nested.footprints.continuous import FlowField

    supports = {
        "directional": DirectionalField.load(DEST / "directional/posterior.npz"),
        "nested-isopachs": FlowField.load(DEST / "nested-isopachs/posterior.npz"),
    }
    for i, (family, label) in enumerate(NAMES.items()):
        grid = (wrapped if i == 0 else DEST / family) / "median-grid.npz"
        with np.load(grid) as f:
            assert str(f["input_sha256"]) == meta["input_sha256"]
            field = PolarField(f["radii_km"], f["log10_cm"], float(f["axis"]))
        for ax, span, title in zip(
            axes[i], bounds, ("Proximal", "Intermediate", "Full deposit"), strict=True
        ):
            x, y = regular_axes(span, 370)
            z = field.on_grid(x, y)
            draw_land(ax, span, meta["vent_lonlat"], 420)
            use = (np.log10(levels) > np.nanmin(z)) & (np.log10(levels) < np.nanmax(z))
            if use.any():
                visible = np.log10(levels[use])
                cs = ax.contour(
                    x,
                    y,
                    z,
                    levels=visible,
                    colors=colors[use],
                    linewidths=0.8,
                    linestyles="dashed" if family in supports else "solid",
                )
                if family in supports:
                    support_lines(ax, family, data, supports[family], x, y, z, visible)
                ax.clabel(cs, fmt={np.log10(v): f"{v:g}" for v in levels}, fontsize=6)
            for mask, mark in (
                (~data.censored, "o"),
                (data.interval, "s"),
                (data.censored & ~data.interval, "v"),
            ):
                ax.scatter(
                    *data.xy[mask].T,
                    s=10,
                    marker=mark,
                    facecolor="#435461" if mark == "o" else "white",
                    edgecolor="#435461",
                    lw=0.55,
                    zorder=5,
                )
            ax.scatter(
                0, 0, marker="*", s=67, c="white", edgecolor="#233744", lw=0.9, zorder=7
            )
            ax.set(
                xlim=span[[0, 2]],
                ylim=span[[1, 3]],
                aspect="equal",
                xlabel="East of vent (km)",
                ylabel="North of vent (km)",
            )
            ax.set_title(f"{label}  ·  {title}", fontsize=10, loc="left")
    fig.suptitle(
        "Youngest Toba Tuff  |  Four methods on the same 109 localities\n"
        "Thickness in cm    ·    Circles show measured beds    ·    Squares show ranges    ·    Triangles show upper limits    ·    Star marks vent",
        fontsize=12,
    )
    fig.supxlabel(
        "Directional and nested maps use solid dark segments for measured brackets and dashes for continuation.",
        fontsize=10,
    )
    fig.savefig(ROOT / "maps/ytt-current-controls.jpg", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument(
        "--family", choices=("directional", "spherical-mixture", "nested-isopachs")
    )
    args = p.parse_args()
    if args.family:
        if args.work is None:
            p.error("--family requires --work")
        evaluate(args.family, args.work)
    else:
        if args.work is not None:
            retain_fit_receipts(args.work)
        figure()
