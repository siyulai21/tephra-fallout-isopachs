"""Reconcile the published oracle claims with individual design winners and witnesses."""

from csv import DictReader
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_oracle_plot import coordinates
from benchmarks.wrapped_angular.calibration_runs import STUDY

FOLDER = STUDY/"representation"


def read(name):
    with (FOLDER/(name+".csv")).open() as stream:
        return list(DictReader(stream))


def test_physical_component_archive_manifest_and_primary_counts():
    receipt = json.loads((FOLDER/"receipt.json").read_text())
    for filename, expected in receipt["files"].items():
        assert sha256((FOLDER/filename).read_bytes()).hexdigest() == expected
    with ZipFile(FOLDER/"components.zip") as archive:
        assert len(archive.namelist()) == len(receipt["members"]) == 24
        for file, expected in receipt["members"].items():
            assert sha256(archive.read(file)).hexdigest() == expected
    for name, n in (("grids", 24), ("angular", 192), ("coupled", 576), ("floors", 72), ("refinement", 36)):
        assert len(read(name)) == n


def test_figure_coordinates_and_registered_resolution_flags():
    for name, (fine, shifts) in coordinates(FOLDER).items():
        assert fine.shape == shifts.shape == (3, 3)
        assert (np.diff(fine, axis=0) >= -1.e-7).all()
        assert (np.abs(shifts[0]) <= .02).all()
        if name == "single":
            assert np.all(fine[0] < 1.e-8)
        if name == "secondary":
            assert np.all(fine[0] < .00045) and np.all(fine[2] > .14)
        if name == "diffuse":
            assert np.all(shifts[1:] > .04)
        else:
            assert np.all(np.abs(shifts) < .02)
    for pair in read("refinement"):
        expected = pair["shape"] == "diffuse"
        for score in ("free_rms", "ball_lower", "ball_upper"):
            assert pair["sensitive_"+score] == str(expected)


def test_every_group_winner_is_rechecked_against_the_right_component():
    receipt = json.loads((FOLDER/"witnesses.json").read_text())
    assert receipt["winners"] == receipt["passed"] == 576
    assert sha256((FOLDER/"witnesses.csv").read_bytes()).hexdigest() == receipt["table"]

    def key(row):
        return tuple(row[k] for k in ("shape", "seed", "rings", "scale", "power", "mode"))

    review = {key(row): row for row in read("witnesses")}
    assert len(review) == 576
    for original in read("coupled"):
        row = review[key(original)]
        assert original["ball_winner"] == row["ball_winner"] and row["passed"] == "True"
        assert float(row["saved_upper"]) == pytest.approx(float(original["ball_upper"]), abs=1.e-11)
        assert abs(float(row["feasible_upper"])-float(row["support_lower"])) < 1.e-7
