"""One adverse pair from the checked complete-ring witnesses, in ordinary plot precision."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
from scipy.special import gammainc

from .calibration_minimax import DISK, law, roster
from .calibration_minimax_report import ARCHIVE, STUDY, digest, one_case
from .calibration_tangent import check, read_number

KEY = "inner-L10000-e0.05-a0"
COLORS = ("#13726D", "#B45126")
INK = "#132E42"
MUTED = "#496171"


def profiles(radius, atoms):
    """Mean thickness (cm) and cumulative volume (km³) on the equal-area disk."""
    r = np.asarray(radius, dtype=float)
    check(r.ndim == 1 and len(r) and np.all((0 <= r) & (r <= float(DISK))), "Bad plot radii")
    thickness, volume = np.zeros_like(r), np.zeros_like(r)
    for rate, mass in atoms:
        beta, a = map(lambda s: float(read_number(s)), (rate, mass))
        check(beta >= 0 and a >= 0, "Bad plot atom")
        thickness += a*np.exp(-beta*r)
        kernel = r*r if beta == 0 else 2.*gammainc(2., beta*r)/beta**2
        volume += a*1.e-5*np.pi*kernel
    return thickness, volume


def witness(output):
    receipt = json.loads((output/"receipt.json").read_text())
    archive = output/ARCHIVE
    check(digest(archive) == receipt["files"][ARCHIVE], "Changed primary witness archive")
    survey = roster()[KEY]
    with ZipFile(archive) as bundle:
        _, summary, _ = one_case(bundle, KEY, survey)
        check(summary["target"], "Incomplete primary bracket")
        example = json.loads(bundle.read(KEY+".json"))["examples"]
    reports = np.array([float(read_number(y)) for y in example["reports"]])
    radius = np.unique(np.r_[np.geomspace(2., float(DISK), 850), survey.radii])
    curves = []
    for name in ("smaller", "larger"):
        atoms = example[name]
        v, m = law(survey, atoms)
        thickness, volume = profiles(radius, atoms)
        shown = thickness[np.searchsorted(radius, survey.radii)]
        check(np.allclose(shown, [float(bounds[0]) for bounds in m], atol=0., rtol=1.e-12)
              and np.isclose(volume[-1], float(v[0]), atol=0., rtol=1.e-12),
              "Display disagrees with checked law")
        curves.append((thickness, volume))
    return survey, radius, reports, curves


def draw(survey, radius, reports, curves):
    fig, (means, totals) = plt.subplots(1, 2, figsize=(12.5, 6.25))
    fig.subplots_adjust(left=.084, right=.968, bottom=.237, top=.732, wspace=.27)
    fig.text(.028, .928, "Two thinning curves fit the same six reports", fontsize=19,
             weight="bold", color=INK)
    fig.text(.028, .867, "Full-circle means at 4–128 km  ·  5% relative tolerance  ·  "
             "Exponential lengths from 3 to 10,000 km", fontsize=11.7, color=MUTED)
    for ax, name in [(means, "Mean thickness (cm)"), (totals, "Cumulative volume (km³)")]:
        ax.set(xscale="log", yscale="log", xlim=(2., 16000.))
        ax.set_title(name, loc="left", color=INK, weight="bold", fontsize=12.5, pad=12)
        ax.axvspan(survey.radii[0], survey.radii[-1], color="#E7EEF1", zorder=0)
        ax.axvline(survey.radii[-1], lw=.8, color="#9BACB5")
        ax.grid(axis="y", color="#D9E2E7", lw=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Equal-area radius (km)", color=MUTED, labelpad=9)
        ax.xaxis.set_major_locator(FixedLocator([4, 16, 64, 256, 1024, 4096, 12000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,g}"))
        ax.minorticks_off()
        ax.tick_params(axis="both", labelsize=9, colors=MUTED, length=3, pad=5)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#ACBFC7")
    means.set_ylim(.001, 470.)
    means.yaxis.set_major_locator(FixedLocator([.001, .01, .1, 1., 10., 100.]))
    totals.set_ylim(.015, 125000.)
    totals.yaxis.set_major_locator(FixedLocator([.1, 1., 10., 100., 1000., 10000., 100000.]))
    for (thickness, volume), color in zip(curves, COLORS, strict=True):
        means.plot(radius, np.maximum(thickness, 1.e-6), color=color, lw=2.4)
        totals.plot(radius, volume, color=color, lw=2.4)
        totals.annotate(f"{volume[-1]:,.0f} km³", (radius[-1], volume[-1]), xytext=(0, 7),
                        textcoords="offset points", color=color, weight="bold", ha="right", size=11)
    means.plot(survey.radii, reports, "o", ms=5.4, mec=INK, mfc="white", mew=1.4, zorder=4)
    fig.text(.028, .078, "Circles mark the shared reports. Shading spans the sampled radii. "
             "Both axes use logarithmic scales.", fontsize=10.3, color=INK)
    fig.text(.028, .035, "These are mathematical limits under the stated assumptions. "
             "The model imposes no independent cap on eruption volume.", fontsize=10., color=MUTED)
    return fig


def plot(output):
    fig = draw(*witness(output))
    fig.savefig(output/"example.png", facecolor="white", dpi=153)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"minimax")
    plot(parser.parse_args().output)
