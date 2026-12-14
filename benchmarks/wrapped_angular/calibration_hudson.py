"""Check regional transfer from and to the clustered Hudson 1991 measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks

from .calibration_blocks import distance_km, load
from .calibration_runs import write_json

SLUG = "hudson-1991"
REFERENCE = "478e9137254c4f1cfa3fbeba92e938db94292bf5d077b9cada0abb3083cc5376"


def groups(ids):
    """Use the published campaign and cluster distinctions, preserving original site IDs."""
    north = ids.str.match(r"^H91-[TC]-(?:LLP|LS|LM)")
    south = ids.str.match(r"^H91-[TC]-CCL")
    campaign = north | south
    if (north.sum(), south.sum(), len(ids)) != (42, 54, 123):
        raise ValueError("Hudson cluster membership changed.")
    return dict(north=north, south=south, campaign=campaign, regional=~campaign)


def checks(root):
    records = json.loads((root / "data/datasets.json").read_text(encoding="utf-8"))["datasets"]
    record = next(r for r in records if r["slug"] == SLUG)
    _, data, meta, positions, events, _, report = load(root, record)
    if meta["input_sha256"] != REFERENCE:
        raise ValueError("Use the 123-station Hudson audit.")
    by_id = positions.loc[data.row_ids].EvidenceID
    splits = groups(by_id)
    geographic = events.loc[events.design == "geographic"].set_index("row_id")
    rows = []
    summary = dict(input_sha256=REFERENCE,
                   heldout_sha256=report["artifacts_sha256"]["heldout.csv.gz"], groups={})
    for name, mask in splits.items():
        train = data.subset(~mask.to_numpy())
        test = data.subset(mask.to_numpy())
        # Use the same archived model and observation policy throughout.
        _, posterior, _, diagnostics = fit(train, meta["vent_lonlat"][1], continuation="local-direction")
        law = posterior.distribution(test.xy, True, test.log_sd)
        old = geographic.loc[test.row_ids]
        x = positions.loc[train.row_ids, ["Lon", "Lat"]].to_numpy()
        y = positions.loc[test.row_ids, ["Lon", "Lat"]].to_numpy()
        distances = distance_km(x[:, None, :], y[None, :, :])
        detail = pd.DataFrame(dict(
            held_group=name, row_id=test.row_ids, evidence_id=by_id.loc[test.row_ids].to_numpy(),
            kind=old.kind.to_numpy(), nearest_km=distances.min(axis=0), train=len(train.xy),
            geographic_fold=old.fold.to_numpy(), geographic_cdf=old.cdf.to_numpy(),
            geographic_nll=-old.log_score.to_numpy(), geographic_bed_cm=old.bed_median_cm.to_numpy(),
            group_cdf=law.cdf(test.log_value), group_nll=-law.score(test),
            group_bed_cm=np.exp(law.quantile(.5)),
        ))
        rows.append(detail)
        measured = detail.loc[~test.censored & ~test.reported_minimum]
        metrics = dict(train=len(train.xy), test=len(test.xy), measured=len(measured),
                       check=numerical_checks(diagnostics))
        for design in ("geographic", "group"):
            cdf = measured[f"{design}_cdf"]
            metrics[design] = dict(
                nll=float(measured[f"{design}_nll"].mean()),
                coverage50=float(cdf.between(.25, .75).mean()),
                coverage95=float(cdf.between(.025, .975).mean()),
                too_low=int((cdf > .975).sum()), too_high=int((cdf < .025).sum()),
            )
        summary["groups"][name] = metrics
    table = pd.concat(rows, ignore_index=True)
    add_point_errors(table, summary, positions)
    return table, summary


def add_point_errors(table, summary, positions):
    """Compare predictive bed medians on exactly the same measured sections."""
    table["measured_cm"] = positions.loc[table.row_id, "Thickness"].to_numpy()
    for name, subset in table.loc[table.kind == "point"].groupby("held_group"):
        for design in ("geographic", "group"):
            errors = np.log(subset[f"{design}_bed_cm"] / subset.measured_cm)
            metrics = summary["groups"][name][design]
            metrics["mean_log_error"] = float(errors.mean())
            metrics["mean_absolute_log_error"] = float(errors.abs().mean())


def run(root, output):
    table, summary = checks(root)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "hudson-groups.csv", index=False, float_format="%.12g", lineterminator="\n")
    write_json(output / "hudson-checks.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
