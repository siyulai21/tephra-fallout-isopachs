"""A two-panel figure from the archived means."""
from io import StringIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def render(summary):
    scores = summary.set_index(["design", "world", "policy"]).logT
    ink, muted, line = "#192f44", "#51647a", "#d7e0e5"
    blue, orange, green = "#126296", "#bd5011", "#007466"
    worlds = ("parallel", "turn", "oblique", "tail", "transfer", "drift")
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "distal-2026",
                         "font.family": "DejaVu Sans", "text.color": ink}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.65))
        fig.subplots_adjust(left=.118, right=.972, bottom=.222, top=.698, wspace=.19)
        fig.text(.026, .921, "Which distal reading helps predict the whole deposit?",
                 fontsize=21, weight="bold")
        fig.text(.027, .866, "Synthetic surveys   /   Lower scores are better   /   "
                 "Each point averages 24 surveys and all possible new reports.", color=muted, fontsize=12)
        headings = ("1    Same site, different measurement", "2    Same phase reading, different model")
        for i, ax in enumerate(axes):
            ax.set(xlim=(0, .65), ylim=(5.5, -.5), xticks=np.arange(7) / 10,
                   yticks=range(6), yticklabels=[w.title() for w in worlds] if not i else [])
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", length=0, pad=9, colors=muted, labelsize=11)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=line, linewidth=.65)
            ax.axhspan(3.55, 4.45, color="#eef6f6", zorder=-1)
            ax.text(0, 1.208, headings[i], transform=ax.transAxes, weight="bold", fontsize=13)
            ax.set_xlabel("Mean CRPS of log total thickness", color=muted, labelpad=9, fontsize=11)
        for j, name in enumerate(worlds):
            if name != "drift":
                total, phase, none = (scores["main", name, p] for p in ("total", "phase0", "none"))
                axes[0].plot([total, phase], [j-.16, j+.16], color="#aebbc8", lw=2)
                axes[0].plot(total, j-.16, "o", color=blue, ms=9, label="Total" if not j else None)
                axes[0].plot(phase, j+.16, "D", color=orange, ms=8, label="One phase" if not j else None)
                axes[0].plot(none, j, "|", color=ink, ms=17, mew=2,
                             label="No visit" if not j else None)
            fixed, either = (scores[k, name, "phase0"] for k in ("fixed", "either"))
            axes[1].plot([fixed, either], [j-.16, j+.16], color="#aebbc8", lw=2)
            axes[1].plot(fixed, j-.16, "D", color=orange, ms=8, label="Ash tied to B" if not j else None)
            axes[1].plot(either, j+.16, "s", color=green, ms=9, label="Ash in A or B" if not j else None)
        axes[0].text(.04, 5, "Follow-up only", color=muted, va="center", fontsize=10, style="italic")
        for ax in axes:
            ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.036),
                      borderaxespad=0, fontsize=11, ncol=3, columnspacing=1.3, handlelength=1)
        fig.text(.027, .068, "Tail and Transfer have identical totals. The broad ash belongs to B "
                 "in Tail and A in Transfer.", fontsize=11, weight="bold")
        fig.text(.027, .025, "Phase names are correct here. Panel 2 uses new repeats. In Drift, "
                 "the broad ash also changes direction.", fontsize=11, color=muted)
        out = StringIO()
        fig.savefig(out, format="svg", metadata={"Date": None})
        plt.close(fig)
        return "\n".join(line.rstrip() for line in out.getvalue().splitlines()) + "\n"
