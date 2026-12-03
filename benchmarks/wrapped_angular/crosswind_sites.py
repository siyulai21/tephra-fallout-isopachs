"""Locate the sections discussed in field review in the signed survey and its predictive tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.crosswind import STUDY, input_path, packet_for
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets

NAMES = {
    "mazama": {"BRILES2005-BOLAN": "Bolan Lake"},
    "b-tm": {"longgang": "Sihailongwan", "quanyang": "Quanyang"},
    "ytt": {"T063": "Lake Malawi"},
    "sakurajima-anei": {"P2-L26": "P2-L26"},
    "campanian-ignimbrite": {"BSC_721": "BSC_721"},
    "laacher-see": {"PLAN18-L1B": "Plansee"},
}


def named_sites(slug, frame):
    """Use stable evidence IDs, or both printed coordinates for the unnamed 15 cm core."""
    if slug == "aso-4":
        matches = frame.index[
            np.isclose(frame.Lat, 29.401, rtol=0, atol=1.0e-7)
            & np.isclose(frame.Lon, 137.347, rtol=0, atol=1.0e-7)
        ]
        if len(matches) != 1 or frame.loc[matches[0], "Thickness"] != 15:
            raise ValueError("The audited Aso-4 section at 29.401 N, 137.347 E changed")
        return {int(matches[0]) + 2: "15 cm core"}
    result = {}
    for evidence, label in NAMES.get(slug, {}).items():
        matches = frame.index[frame.EvidenceID == evidence]
        if len(matches) != 1:
            raise ValueError(f"Expected one {slug} section with evidence ID {evidence}")
        result[int(matches[0]) + 2] = label
    return result


def gather():
    rows = []
    for r in datasets():
        path = input_path(r)
        source = pd.read_csv(path)
        sites = named_sites(r["slug"], source)
        if not sites:
            continue
        data, meta = audited_data(path)
        packet = packet_for(r)
        held = pd.read_csv(packet / "heldout.csv.gz")
        full = pd.read_csv(packet / "measured-sites.csv.gz").assign(design="fitted", fold=-1)
        for row_id, label in sites.items():
            ix = np.flatnonzero(data.row_ids == row_id).item()
            for ev in pd.concat([full, held], ignore_index=True).query("row_id == @row_id").itertuples():
                rows.append(
                    dict(
                        case=r["slug"],
                        site=label,
                        row_id=row_id,
                        input_sha256=meta["input_sha256"],
                        east_km=data.xy[ix, 0],
                        north_km=data.xy[ix, 1],
                        kind=ev.kind,
                        measured_or_bound_cm=np.exp(data.log_value[ix]),
                        design=ev.design,
                        fold=ev.fold,
                        primary_median_cm=ev.primary_median_cm,
                        bed_median_cm=ev.bed_median_cm,
                        cdf=ev.cdf,
                        log_score=ev.log_score,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "named-sites.csv")
    gather().to_csv(parser.parse_args().output, index=False)
