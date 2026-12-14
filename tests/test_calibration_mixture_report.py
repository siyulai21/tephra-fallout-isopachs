"""Synthetic organization and display controls for the annular comparison."""

import csv
from itertools import product
import io
import json
from math import pi
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_mixture_inputs import LENGTHS, RINGS, SEEDS, TOLERANCES
from benchmarks.wrapped_angular.calibration_mixture_plot import SHAPES, curves, diffuse, inventory, select
from benchmarks.wrapped_angular.calibration_mixture_report import summaries, table


def toy_rows():
    for shape, count, tolerance, length, seed in product(SHAPES, RINGS, TOLERANCES, LENGTHS, SEEDS):
        row = dict(shape=shape, rings=count, seed=seed, tolerance=tolerance, longest_km=length, true_km3=20.,
                   generating_law=False)
        if seed == SEEDS[0]:
            yield dict(**row, status="excluded", minimum=False, maximum=False)
        elif seed == SEEDS[1]:
            yield dict(**row, status="feasible", minimum=True, maximum=False)
        else:
            yield dict(**row, status="feasible", minimum=True, maximum=True, min_dual="10", max_dual="40",
                       min_example="10.0001", max_example="39.9999", ratio_lower="3.999", ratio_upper="4")


def test_summary_and_plot_inventory_retain_incomplete_examples():
    rows = list(toy_rows())
    grouped = list(summaries(rows))
    assert len(grouped) == 96
    for summary in grouped:
        assert summary["excluded"] == 1 and summary["feasible"] == 2
        assert summary["complete"] == summary["resolved_ratios"] == 1
        assert summary["ratio_upper_max"] == "4"
    text_rows = list(csv.DictReader(io.StringIO(table(rows).decode())))
    indexed, low, high = inventory(text_rows)
    assert len(indexed) == 288 and low == .5 and high == 2.
    assert len([v for v in indexed.values() if v == "open"]) == 96
    with pytest.raises(ValueError, match="Duplicate"):
        inventory(text_rows+[text_rows[0]])


def test_independent_display_curves_include_the_uniform_limit(tmp_path):
    r = np.array([1., 5., 10., 20., 50., 90., 400., 12742.014361836948])
    cm, cumulative = curves([("0", "2")], r)
    np.testing.assert_array_equal(cm, 2.)
    np.testing.assert_allclose(cumulative, 2.*pi*1.e-5*r**2)
    assert diffuse(r)[1][-1] == pytest.approx(50.)
    assert np.all(np.diff(diffuse(r)[0]) < 0.)
    record = dict(header=dict(rings=6), check=dict(minimum=True, maximum=True),
                  trace=[dict(history=[dict(atoms=[[k, "2"]])]) for k in ("0", "1/300")])
    case = dict(shape="diffuse", seed=191411, radii_km=r.tolist(), targets_cm=cm.tolist())
    with ZipFile(tmp_path/"toy.zip", "w") as f:
        f.writestr("inputs.json", json.dumps(dict(tests=dict(cases=[case]))))
        f.writestr("diffuse-191411-6-0.05-10000.json", json.dumps(record))
    with ZipFile(tmp_path/"toy.zip") as f:
        positions, t, atoms = select(f, 6)
    assert len(positions) == len(t) == 6 and atoms == [[["0", "2"]], [["1/300", "2"]]]
