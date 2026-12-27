"""Thickness versus square root of the complete superlevel area, including the global tail."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.textpath import TextToPath
from ..visualization.style import case_subtitle

COLORS = ("#b34f16", "#685299", "#14786d")


def plate(name, ranks, screen, curves, stop, profile, totals, path, *, presentation=None, terminal=None):
    from .terminal import segmented_drop

    def volume_label(value):
        return f"{value:,.0f}" if value >= 1000 else f"{value:,.3g}"

    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (local, global_) = plt.subplots(
            1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.24, 1]}, layout="constrained"
        )
        title = presentation["title"] if presentation else name
        subtitle = case_subtitle(presentation) if presentation else "Median thickness and isopach area"
        heading = fig.suptitle(f"{title}\n{subtitle}", fontsize=13, linespacing=1.35)
        # Constrained layout reserves height only. Measure both lines in points.
        measure = TextToPath().get_text_width_height_descent
        width = max(measure(line, heading.get_fontproperties(), False)[0] for line in (title, subtitle))
        available = fig.get_figwidth() * 72 * .96
        if width > available:
            heading.set_fontsize(heading.get_fontsize() * available / width)
        finite = ranks[ranks.sqrt_area_km > 0]
        band = ranks[ranks[screen]] if screen else ranks.iloc[:0]
        valid = (profile.direct_area_km2 > 0) & (profile.thickness_cm > 0)
        for ax in (local, global_):
            ax.set_yscale("log")
            ax.set_xlabel("Square root of area (km)")
            ax.grid(which="major", alpha=0.19)
            ax.scatter(
                finite.sqrt_area_km,
                finite.thickness_cm,
                marker="o",
                s=15,
                facecolors="none",
                edgecolors="#929ca5",
                lw=0.7,
                zorder=2,
            )
            if len(band):
                ax.scatter(band.sqrt_area_km, band.thickness_cm, s=16, color="#253947", zorder=5)
            ax.plot(np.sqrt(profile.direct_area_km2[valid]), profile.thickness_cm[valid],
                    color="#1b3b4d", lw=1.25, zorder=1)
        local.set_ylabel("Deposit thickness (cm)")
        local.set_title("Contour selection")
        global_.set_title("Continuation to the area of Earth")
        global_.set_xscale("log")
        if len(band):
            x0, x1 = band.sqrt_area_km.iloc[-1], band.sqrt_area_km.iloc[0]
            t1 = band.thickness_cm.iloc[0]
            floor = max(1.0e-12, min(1.0e-5, t1 * 1.0e-5))
            for (label, law), color in zip(curves.items(), COLORS, strict=True):
                x = np.linspace(x0, x1, 180)
                local.plot(
                    x,
                    np.exp(law.predict_log(x)),
                    lw=1.6,
                    color=color,
                    label=f"{'Fitted segments' if terminal and label == 'multi-segment exponential' else label}  {volume_label(totals[label])} km³",
                )
                u = np.geomspace(x1, stop, 360)
                z = law.predict_log(u) - law.predict_log(x1) + np.log(t1)
                tail = np.exp(np.clip(z, -740, 700))
                for ax in (local, global_):
                    ax.plot(u, np.where(tail >= floor, tail, np.nan), color=color, ls="--", lw=1.5)
                global_.plot(x, np.exp(law.predict_log(x)), color=color, lw=1.3)
            if terminal:
                x = np.linspace(band.sqrt_area_km.iloc[terminal["ranks"]-1], x1, 120)
                color = "#981448"
                for ax in (local, global_):
                    ax.plot(x, t1*np.exp((x1-x)*terminal["rate_per_km"]), color=color, lw=2,
                            label=f"Segmented tail (primary)  {volume_label(terminal['volume_km3'])} km³")
                    tail = t1*np.exp(-segmented_drop((u-x1)*terminal["rate_per_km"]))
                    ax.plot(u, np.where(tail >= floor, tail, np.nan), color=color, ls="--", lw=2)
                local.set_title(f"Terminal contour at {t1:.3g} cm")
            local.set_xlim(0, 1.26 * x1)
            local.set_ylim(t1 / 2.5, band.thickness_cm.iloc[-1] * 2.5)
            global_.set_xlim(max(0.1, x0 * 0.045), stop * 1.12)
            global_.set_ylim(
                floor, max(band.thickness_cm.iloc[-1] * 2.5, profile.thickness_cm.max() * 1.55)
            )
            global_.axvline(x1, color=".5", lw=0.7)
            global_.axvline(stop, color=".45", ls=":", lw=1)
            local.legend(fontsize=8, frameon=False)
        else:
            local.text(0.05, 0.08, "Insufficient consecutive supported contours", transform=local.transAxes)
        handles = [
            Line2D(
                [], [], color="#1b3b4d", lw=1.25, label=f"Direct map  {volume_label(totals.iloc[0])} km³"
            ),
            Line2D(
                [], [], marker="o", ls="", color="#253947", markersize=4, label="Selected contour"
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#929ca5",
                mfc="none",
                markersize=4,
                label="Other contour",
            ),
        ]
        global_.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper right")
        fig.savefig(path, dpi=150, metadata={"Title": title, "Description": subtitle})
        plt.close(fig)
