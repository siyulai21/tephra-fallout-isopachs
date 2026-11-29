"""Publish comparable direct and empirical global volumes for each registered wrapped deposit."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from benchmarks.publication import result_home
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.thickness_area.estimates import calculate, FAMILIES, DIRECT

ROOT = Path("comparisons/wrapped-angular-covariance/global-volumes")


def link(path, parent=ROOT):
    return Path(os.path.relpath(path, parent)).as_posix()


def publish():
    ROOT.mkdir(exist_ok=True)
    table, source_table, displays = [], [], []
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        case = record["slug"]
        fit = result_home(record) / FAMILY
        home = fit / "volume-methods"
        rows = calculate(record["path"], fit, home)
        rec = json.loads((home / "volume-methods.json").read_text())
        forms = rows[rows.principal].set_index("method")
        table.append(rows.assign(slug=case, eruption=record["name"]))
        source = rec["source"] or {}
        ids = rec["source_local_rows"]
        names = pd.read_csv(record["path"], keep_default_na=False)
        labels = [
            str(names.iloc[i - 2].get("Site") or names.iloc[i - 2].get("EvidenceID") or f"CSV {i}")
            for i in ids
        ]
        source_table.append(
            dict(
                slug=case,
                input_sha256=rec["input_sha256"],
                source_state=rec["source_state"],
                source=source.get("source"),
                area_km2=source.get("area_km2"),
                **{"within_" + k: v for k, v in rec["source_counts"].items()},
                stations=" | ".join(labels),
                row_ids=" ".join(map(str, ids)),
                local_excess_km3=rec["local_excess_km3"],
                coarse_local_excess_km3=rec["coarse_local_excess_km3"],
            )
        )
        displays.append((record, home, forms, rec))
        print(case, flush=True)
    pd.concat(table).to_csv(ROOT / "volumes.csv", index=False)
    pd.DataFrame(source_table).to_csv(ROOT / "source-partitions.csv", index=False)
    with PdfPages(
        ROOT / "thickness-area-atlas.pdf",
        metadata={
            "Title": "Global fallout volume | thickness and square root of area",
            "CreationDate": datetime(2026, 11, 29, tzinfo=timezone.utc),
        },
    ) as atlas:
        for _, home, _, _ in displays:
            with Image.open(home / "thickness-area.png") as plate:
                fig = plt.figure(figsize=(10, 4.4))
                ax = fig.add_axes([0, 0, 1, 1])
                ax.imshow(np.asarray(plate))
                ax.axis("off")
                atlas.savefig(fig, dpi=150)
                plt.close(fig)
    body = [
        "# Global fallout volume from the wrapped deposit",
        "",
        "All four estimates use the same fitted observation edition for each eruption. The last three columns retain the mapped regional deposit inside the outer selected contour, continue the specified thinning law to the surface area of Earth and add the localized source excess once. All values are bulk volumes in km³.",
        "",
        "[Thickness–√area plots for all nine eruptions](thickness-area-atlas.pdf) · [Values, alternate screens, core and tail contributions](volumes.csv) · [Near-source partition by eruption](source-partitions.csv) · [Method and limits](../../../docs/methods/wrapped-volume.md) · [Three-scale isopach atlas](../maps/nine-eruptions.pdf)",
        "",
        "| Eruption | Whole Earth | Segmented exponential | Power law | Weibull | Regional fit band (cm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for record, home, forms, rec in displays:
        line = forms.loc[FAMILIES[0]]
        nums = [
            f"{forms.loc[f, 'volume_km3']:,.0f}"
            if forms.loc[f, "volume_km3"] >= 1000
            else f"{forms.loc[f, 'volume_km3']:,.3g}"
            for f in (DIRECT, *FAMILIES)
        ]
        band = f"{line.outer_cm:.3g}–{line.inner_cm:.3g}" if rec["principal_screen"] else "Unavailable"
        if rec["principal_screen"] == "site-brackets-only":
            band += " (site brackets only)"
        body.append(
            "| "
            + " | ".join([f"[{record['name']}]({link(home / 'thickness-area.png')})", *nums, band])
            + " |"
        )
    weaker = [
        record["name"]
        for record, _, _, receipt in displays
        if receipt["principal_screen"] == "site-brackets-only"
    ]
    fallback_note = (
        " Station brackets alone support the reported band for " + ", ".join(weaker) + "." if weaker else ""
    )
    body.extend(
        [
            "",
            f"Each figure shows the fitted range at left and the extrapolated tail at right. The blue-black line gives the complete direct map. Open circles are candidate regional contours, filled circles are retained ranks, and dashed lines begin at the common outer anchor.{fallback_note} The 90% survey-enclosure sensitivity and every rejected rank are recorded per case.",
            "",
            "## Contour and volume records",
            "",
            "| Eruption | Contour decisions and bracketing CSV rows | Source partition | Fitted laws and numerical checks |",
            "|---|---|---|---|",
        ]
    )
    for record, home, _, _ in displays:
        files = [
            ("Candidate contours", "contour-selection.csv"),
            ("Stations", "source-stations.csv"),
            ("Receipt and parameters", "volume-methods.json"),
        ]
        body.append(
            "| "
            + " | ".join([record["name"], *(f"[{label}]({link(home / name)})" for label, name in files)])
            + " |"
        )
    body.extend(
        [
            "",
            "[Outer-distance validation by eruption](distal-by-eruption.csv) · [Recovery on frozen deposits with known volumes](known-volume-laws.csv) · [Predictive, geological and visual limitations](../evidence.md)",
        ]
    )
    (ROOT / "README.md").write_text("\n".join(body) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
