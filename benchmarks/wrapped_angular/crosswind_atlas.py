"""Plot the current and preceding wrapped fields with the same stations at three spatial scales."""

import argparse
import json
import pandas as pd
from pathlib import Path

from benchmarks.publication import result_home
from benchmarks.wrapped_angular.continuation_atlas import booklet, grid_for, render_pair
from benchmarks.wrapped_angular.crosswind import EUROPE, STUDY, input_path, packet_for
from benchmarks.wrapped_angular.crosswind_sites import named_sites
from benchmarks.wrapped_angular.crosswind_evaluation import CONTROL
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY


def render(record, work, output, candidate, native=None):
    slug = record["slug"]
    if native is None:
        native = result_home(record) / FAMILY
    receipt = json.loads((native / "deposit.json").read_text())
    previous = work / slug / CONTROL / "grid.npz" if slug in EUROPE else grid_for(record, None, CONTROL)
    new = work / slug / candidate / "grid.npz"
    if not new.is_file() and work == STUDY / "grids":
        new = packet_for(record) / "median-grid.npz"
    render_pair(
        record,
        input_path(record),
        receipt,
        [("Previous continuation", previous), ("All-bearing continuation", new)],
        output,
        site_labels=named_sites(slug, pd.read_csv(input_path(record))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=STUDY / "grids")
    p.add_argument("--output", type=Path, default=STUDY / "maps")
    p.add_argument("--candidate", required=True)
    p.add_argument("--case", action="append", default=[])
    a = p.parse_args()
    recs = [r for r in datasets() if not a.case or r["slug"] in a.case]
    for r in recs:
        render(r, a.work, a.output, a.candidate)
    if not a.case:
        booklet(recs, a.output, a.output.parent / "thirteen-eruptions.pdf", "Crosswind continuation across thirteen audited eruptions")
