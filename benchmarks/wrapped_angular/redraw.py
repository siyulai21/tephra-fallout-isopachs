"""Redraw case plates from the published median grids without fitting or integrating."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmarks.wrapped_angular import wrapped_records
from benchmarks.wrapped_angular.catalogue import result_home, write_atlas
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.report import (
    RELEASE_FILES, digest, publication_lock, verified_release, write_manifest,
)
from src.empirical_isopach.visualization.deposit import publish_plate, read_json, write_json


def redraw(record):
    folder = result_home(record)
    volumes = folder / "volume-methods"
    with publication_lock(folder), publication_lock(volumes), TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        manifest = read_json(folder / "artifacts.json")
        estimates = read_json(volumes / "volume-methods.json")
        data, meta = audited_data(record["path"])
        if (not verified_release(folder, manifest["identity"])
                or estimates["native_manifest_sha256"] != digest(folder / "artifacts.json")
                or estimates["input_sha256"] != meta["input_sha256"]
                or estimates["native_median_grid_sha256"] != digest(folder / "median-grid.npz")
                or not all(digest(volumes / f) == h for f, h in estimates["artifacts_sha256"].items())):
            raise ValueError(f"{record['slug']}: the map or volume packet differs from its receipt")
        updated = ("deposit.png", "deposit.json", "README.md")
        for filename in RELEASE_FILES:
            if filename not in updated:
                shutil.copyfile(folder / filename, stage / filename)
        receipt = read_json(folder / "deposit.json")
        publish_plate(stage, data, meta, receipt["eruption"], receipt)
        write_manifest(stage, manifest["identity"])
        estimates["native_manifest_sha256"] = digest(stage / "artifacts.json")
        write_json(stage / "volume-methods.json", estimates)
        destinations = [folder / name for name in (*updated, "artifacts.json")]
        destinations.append(volumes / "volume-methods.json")
        backups = stage / "previous"
        backups.mkdir()
        for dest in destinations:
            shutil.copyfile(dest, backups / dest.name)
        replaced = []
        try:
            for dest in destinations:
                os.replace(stage / dest.name, dest)
                replaced.append(dest)
        except OSError:
            for dest in reversed(replaced):
                os.replace(backups / dest.name, dest)
            raise


def main():
    records = sorted(wrapped_records(datasets()), key=lambda record: record["slug"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[r["slug"] for r in records], help="redraw one case")
    args = parser.parse_args()
    for record in records:
        if args.case is None or record["slug"] == args.case:
            redraw(record)
            print(record["slug"], flush=True)
    write_atlas(records)


if __name__ == "__main__":
    main()
