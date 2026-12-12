"""Compare three fits before and after removing selected localities."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, SOURCE_GRADIENT, TILT_ONLY
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, read
from src.empirical_isopach.models.wrapped_angular.report import digest, numerical_checks

CASES = ("mazama", "minoan", "sakurajima-anei")
MODES = (DEFAULT_CONTINUATION, TILT_ONLY, SOURCE_GRADIENT)


def subsets(slug, path, data, physical):
    """Diagnostic questions only. Never select these rows in production fitting."""
    r = np.linalg.norm(physical, axis=1)
    if slug == "mazama":
        ids = pd.read_csv(path).iloc[data.row_ids - 2].EvidenceID
        yield "west-rim", ids.eq("Y1990-A118").to_numpy()
        yield "entire-rim", r < 12.0
    elif slug == "minoan":
        bearing = np.rad2deg(np.arctan2(*physical.T)) % 360
        for axis in (90, 270):
            yield f"near-{axis}-{axis+90}", (r < 12) & (bearing >= axis) & (bearing < axis + 90)
    else:
        yield "distant-five", r > 200.0


def coordinates(radii, bearings, axis):
    angle = np.deg2rad(bearings)
    return np.column_stack((radii * np.sin(angle) * axis, radii * np.cos(angle) / axis))


def probe(deposit):
    """Use the continuous model, including sub-map levels and pointwise uncertainty."""
    axis = deposit.regional.axis
    radius = np.r_[0., np.geomspace(.01, 500., 600)]
    q = deposit.quantiles(coordinates(radius, 270, axis), (.5,))[0]
    result = {"vent_cm": np.exp(q[0])}
    # First downcrossing from the source, linearly interpolated in log thickness.
    for cm in (1, 4, 16, 64, 128):
        hit = np.flatnonzero(q < np.log(cm))
        if hit.size and hit[0] > 0:
            i = hit[0]
            result[f"west_{cm}cm_km"] = np.interp(np.log(cm), q[[i, i-1]], radius[[i, i-1]])
    xy = coordinates(np.array([6., 6., 10., 50., 100.]), [120, 300, 270, 270, 270], axis)
    for key, values in zip(("ese6", "wnw6", "west10", "west50", "west100"),
                           np.exp(deposit.quantiles(xy, (.025, .5, .975))).T, strict=True):
        for name, v in zip(("lo", "median", "hi"), values, strict=True):
            result[f"{key}_{name}_cm"] = v
    return result


def distal_probe(slug, deposit):
    if slug != "sakurajima-anei":
        return {}
    # Section through the suspect offshore high. Neither this bearing nor
    # the interval of investigation affects estimation or contour selection.
    r = np.geomspace(20, 380, 361)
    xy = coordinates(r, 70., deposit.regional.axis)
    z = np.exp(deposit.quantiles(xy, (.5,))[0])
    rise = z - np.minimum.accumulate(z)
    i = rise.argmax()
    j = z[:i+1].argmin()
    return dict(rebound_cm=rise[i], trough_km=r[j], trough_cm=z[j], crest_km=r[i], crest_cm=z[i])


def run(slug, scratch, tilt, full, profiles):
    path = resolve_dataset(slug)
    data, meta = audited_data(path)
    latitude = meta["vent_lonlat"][1]
    axis = EarthDomain.wgs84(latitude).axis_scale
    physical = data.xy * [1. / axis, axis]
    for mode in MODES:
        if full:
            folder = {DEFAULT_CONTINUATION: Path("eruptions") / slug / "results" / FAMILY,
                      TILT_ONLY: tilt / slug, SOURCE_GRADIENT: scratch / slug}[mode]
            report = json.loads((folder / "report.json").read_text())
            packet = folder / "posterior.npz"
            if digest(packet) != report["artifacts_sha256"][packet.name]:
                raise ValueError(f"Wrong posterior for {slug}")
            deposit = read(packet, meta)
            if deposit.regional.continuation.mode != mode:
                raise ValueError(f"Wrong continuation for {slug}")
            for key, (radii, angles) in paths(slug).items():
                query = coordinates(radii, angles, axis)
                q = np.exp(deposit.quantiles(query))
                profiles.append(pd.DataFrame(dict(slug=slug, mode=mode, path=key, radius_km=radii,
                                                  bearing_deg=angles, q25_cm=q[0], median_cm=q[1], q75_cm=q[2])))
            yield dict(slug=slug, input_sha256=meta["input_sha256"], mode=mode, omit="none",
                       held_out=0, passed=report["regional_numerics"]["passed"], **probe(deposit),
                       **distal_probe(slug, deposit))
        else:
            for name, mask in subsets(slug, path, data, physical):
                train, test = data.subset(~mask), data.subset(mask)
                if not mask.any() or mask.all():
                    raise ValueError(f"Missing stress test subset for {slug} {name}")
                deposit, _, rows, diagnostics = fit(train, latitude, target=test, continuation=mode)
                minimum = test.reported_minimum
                measured = ~test.censored & ~minimum
                with np.errstate(divide="ignore"):
                    loss = -np.log1p(-rows["cdf"][minimum])
                yield dict(
                    slug=slug, input_sha256=meta["input_sha256"], mode=mode, omit=name,
                    held_out=int(mask.sum()), rows=" ".join(map(str, sorted(test.row_ids))),
                    passed=numerical_checks(diagnostics)["passed"],
                    measured=int(measured.sum()), minima=int(minimum.sum()),
                    measured_nll=-np.mean(rows["log_score"][measured]) if measured.any() else None,
                    minimum_nll=loss.mean() if minimum.any() else None,
                    predicted_median_cm=np.median(rows["primary_median_cm"]), **probe(deposit),
                )


def paths(slug):
    if slug == "minoan":
        return {"ring": (6., np.arange(361.))}
    if slug == "mazama":
        return {"rim": (np.geomspace(1, 200, 240), 270.)}
    return {"west": (np.geomspace(1, 40, 200), 270.), "northeast": (np.geomspace(10, 900, 300), 58.),
            "offshore": (np.geomspace(20, 380, 361), 70.)}


def plot_profiles(frame, output):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter

    panels = [
        ("ring", "Minoan   /   6 km from the vent", "All 49 nearby minima at their own bearings"),
        ("rim", "Mazama   /   due west", "One rim minimum within 12° of this bearing"),
        ("west", "An-ei   /   due west", "No site within 12° of this bearing"),
        ("northeast", "An-ei   /   58° from north", "Locations within 12° of the transect, beyond 10 km"),
    ]
    ink, old, tilt, new = "#1c3541", "#a55226", "#126b77", "#743983"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
    fig.subplots_adjust(left=.085, right=.97, bottom=.14, top=.83, wspace=.25, hspace=.53)
    fig.text(.085, .94, "What the mapped contours leave out", color=ink, fontsize=19, weight="bold")
    fig.text(.085, .9, "Primary fallout on fixed sections. Shading shows the middle 50% of the tilt-only field "
             "at each location.", fontsize=10, color=ink)
    for ax, (key, title, note) in zip(axes.flat, panels, strict=True):
        part = frame[frame.path == key]
        data, meta = audited_data(resolve_dataset(part.slug.iloc[0]))
        axis = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
        xy = data.xy * [1 / axis, axis]
        r = np.linalg.norm(xy, axis=1)
        az = np.rad2deg(np.arctan2(*xy.T)) % 360
        ring = key == "ring"
        col = "bearing_deg" if ring else "radius_km"
        ax.set_yscale("log")
        if not ring:
            ax.set_xscale("log")
        for mode, colour, style in zip(MODES, (old, tilt, new), ("--", "-", "-."), strict=True):
            p = part[part["mode"] == mode]
            if mode == TILT_ONLY:
                ax.fill_between(p[col], p.q25_cm, p.q75_cm, color=tilt, alpha=.13, lw=0)
            ax.plot(p[col], p.median_cm, style, lw=1.8, color=colour)
        if key == "northeast":
            gap = frame[(frame.path == "offshore") & (frame["mode"] == SOURCE_GRADIENT)]
            ax.plot(gap.radius_km, gap.median_cm, ":", lw=2., color=new, label="Tilt + scatter at 70°")
            ax.legend(loc="lower left", frameon=False, fontsize=9)
        keep = (r < 12 if ring else (np.abs(az - part.bearing_deg.iloc[0]) <= 12)
                & (r >= part.radius_km.min()) & (r <= part.radius_km.max()))
        x = az if ring else r
        rows = keep & ~data.censored
        ax.scatter(x[rows], np.exp(data.log_value[rows]), s=22, ec="white", lw=.6, c=ink, zorder=4)
        ranges = keep & data.interval
        ax.vlines(x[ranges], np.exp(data.log_value[ranges]), np.exp(data.interval_log_upper[ranges]),
                  color=ink, lw=2.4, zorder=4)
        ax.set_xlim(part[col].min(), part[col].max())
        if ring:
            ax.set_xticks(np.arange(0, 361, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "N"])
            ax.set_yticks([20, 50, 100, 200, 500])
        else:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Bearing from the vent" if ring else "Equal-area radius (km)", color=ink)
        ax.set_ylabel("Thickness (cm)", color=ink)
        ax.text(0, 1.135, title, weight="bold", color=ink, transform=ax.transAxes, fontsize=12)
        ax.text(0, 1.043, note, color=ink, transform=ax.transAxes, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.legend(handles=[
        Line2D([], [], ls="--", color=old, label="Released median"),
        Line2D([], [], color=tilt, label="Tilt only"),
        Line2D([], [], color=new, ls="-.", label="Tilt + scatter"),
        Line2D([], [], marker="o", ls="", color=ink, label="Point or reported minimum"),
        Line2D([], [], marker="|", ms=9, mew=2.4, ls="", color=ink, label="Interval"),
    ], ncol=5, loc="lower center", bbox_to_anchor=(.5, .028), frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--tilt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Read the unabridged fits instead of deleting sites")
    args = parser.parse_args()
    rows, profiles = [], []
    for slug in CASES:
        for row in run(slug, args.scratch, args.tilt, args.full, profiles):
            print(slug, row["mode"], row["omit"], flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.10g")
    if args.full:
        frame = pd.concat(profiles, ignore_index=True)
        frame.to_csv(args.output.with_name("profiles.csv"), index=False, float_format="%.10g")
        plot_profiles(frame, args.output.with_name("profiles.png"))


if __name__ == "__main__":
    main()
