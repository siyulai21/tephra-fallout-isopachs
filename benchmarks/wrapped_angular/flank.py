"""Reproduce the crossed Campanian audit experiment and named-site influence checks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular import wrapped_records
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit_historical as fit, source_for
from src.empirical_isopach.models.wrapped_angular.geometry import SCALES
from src.empirical_isopach.models.wrapped_angular.packet import MapView
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks, write_json
from src.empirical_isopach.visualization.deposit_field import sample_field, write_map_grid

CASE = "campanian-ignimbrite"
RELEASED = "crosswind-polar"
HERE = Path("comparisons/wrapped-angular-covariance/campanian-flank")
# Reference coordinates have no observation likelihood. The named cores are
# looked up from the audit, including occurrence-only archives.
LANDMARKS = {
    "Rome": (12.4964, 41.9028),
    "Verona": (10.99, 45.44),
    "Vienna": (16.3738, 48.2082),
    "Prague": (14.4378, 50.0755),
    "Gdańsk": (18.6466, 54.3520),
    "Central Baltic": (18.0, 56.0),
}
ARCHIVES = ("E24-AU3", "E24-AU4", "E24-DE3", "RESET-RF93-75", "ENG-KET-8022", "BSC_721")


STUDY_INPUT = data_directory() / "eruptions/Campanian_Ignimbrite_second_review_fit.csv"


def study_records():
    """Use the 194-reading Campanian audit throughout the original transfer study."""
    return [{**r, "path": STUDY_INPUT} if r["slug"] == CASE else r for r in wrapped_records(datasets())]


def reference_folder(slug):
    if slug == CASE:
        return HERE / "reference"
    return Path("eruptions", slug, "results/wrapped-angular-covariance")


def experiments(old_ids, ids, groups):
    """Each mask refers to the edition's accepted rows in their registered order."""
    everything = np.ones(len(ids), dtype=bool)
    shared = ids.isin(old_ids)
    for mode in ("original", RELEASED, "two-reach"):
        yield "full", mode, everything
    yield "shared-ids", RELEASED, shared
    for label, group in (
        ("Black Sea", "Black Sea"),
        ("Engwell", "Engwell marine"),
        ("PPF", "PPF"),
        ("POS513", "POS513"),
    ):
        yield f"shared-plus-{label}", RELEASED, shared | groups.eq(group)
    for label, excluded in (
        ("P1-P2", ("SP16-P1", "SP16-P2")),
        ("BSC", ("BSC_721",)),
        ("KET", ("ENG-KET-8022",)),
        ("BSC-KET", ("BSC_721", "ENG-KET-8022")),
    ):
        for mode in (RELEASED, "two-reach") if label in ("BSC", "KET") else (RELEASED,):
            yield f"omit-{label}", mode, ~ids.isin(excluded)


def probes(ledger):
    rows = [dict(place=k, role="geographic probe", lon=x, lat=y) for k, (x, y) in LANDMARKS.items()]
    for code in ARCHIVES:
        row = ledger.loc[code]
        rows.append(
            dict(
                place=code,
                role="numeric archive" if code in ("BSC_721", "ENG-KET-8022") else "occurrence only",
                lon=row.longitude,
                lat=row.latitude,
            )
        )
    return pd.DataFrame(rows)


def attribution(output, grid_dir):
    output.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)
    earlier = data_directory() / "eruptions/Campanian_Ignimbrite_fit.csv"
    latest = STUDY_INPUT
    ledger = pd.read_csv(Path("data/audits/Campanian-Ignimbrite/second-review/localities.csv")).set_index(
        "id"
    )
    places = probes(ledger)
    historical = pd.read_csv(earlier).EvidenceID
    results, fitted, cases = [], [], {}
    for edition, path in (("earlier", earlier), ("current", latest)):
        data, meta = audited_data(path)
        ids = pd.read_csv(path).iloc[data.row_ids - 2].EvidenceID.reset_index(drop=True)
        source = source_for(meta, data)
        origin = make_laea_transform(*meta["vent_lonlat"])[0]
        xy = np.column_stack(origin.transform(places.lon.to_numpy(), places.lat.to_numpy()))
        if edition == "earlier":
            plans = [("full", mode, np.ones(len(ids), bool)) for mode in ("original", RELEASED)]
        else:
            plans = experiments(historical, ids, ids.map(ledger.review_group))
        for label, mode, mask in plans:
            mask = np.asarray(mask, bool)
            tag = f"{edition}-{mode}-{label}"
            train = data.subset(mask)
            target = data.subset(~mask) if not mask.all() else train
            dep, post, rows, detail = fit(train, meta["vent_lonlat"][1], source, target, continuation=mode)
            # All probes lie outside the fitted source-local neighborhood.
            if dep.local(xy).any():
                raise ValueError("Probe moved into the local source model")
            quantiles = np.exp(dep.quantiles(xy, (0.025, 0.5, 0.975)))
            beds = np.exp(post.distribution(xy, True).quantile(0.5))
            results.append(
                places.assign(
                    experiment=tag,
                    primary_q025_cm=quantiles[0],
                    primary_median_cm=quantiles[1],
                    primary_q975_cm=quantiles[2],
                    bed_median_cm=beds,
                )
            )
            weights = {
                s: sum(dep.regional.weights[g.index].sum() for g in dep.regional.groups if g.design[0] == s)
                for s in SCALES
            }
            cases[tag] = dict(
                input_sha256=meta["input_sha256"],
                edition=edition,
                transport=mode,
                training_ids=ids[mask].tolist(),
                omitted_ids=ids[~mask].tolist(),
                source_ids=ids[np.isin(data.row_ids, detail["source_rows"])].tolist(),
                scale_probability=weights,
                numerical=numerical_checks(detail),
            )
            if label.startswith("omit-"):
                frame = pd.DataFrame(rows)
                frame["evidence_id"] = frame.row_id.map(dict(zip(data.row_ids, ids, strict=True)))
                fitted.append(frame.assign(experiment=tag))
            if label == "full":
                field = sample_field(MapView(dep, meta["vent_lonlat"][1]), data, meta["vent_lonlat"][1])
                write_map_grid(grid_dir / f"{tag}.npz", field, meta, dict(experiment=tag))
            print(tag, len(train.xy), flush=True)
    pd.concat(results, ignore_index=True).to_csv(output / "campanian-probes.csv", index=False)
    pd.concat(fitted, ignore_index=True).to_csv(output / "omitted-predictions.csv", index=False)
    write_json(output / "experiments.json", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument(
        "--grids", type=Path, required=True, help="Destination for the five complete refit grids"
    )
    args = parser.parse_args()
    attribution(args.output, args.grids)
