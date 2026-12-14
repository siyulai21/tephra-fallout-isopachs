"""Independent reconstruction of continuum projection summaries and failure reporting."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from benchmarks.wrapped_angular import calibration_oracle_continuum_report as report
from benchmarks.wrapped_angular.calibration_design import SEEDS, layout
from benchmarks.wrapped_angular.calibration_oracle_cells import Cells, cell_truth
from benchmarks.wrapped_angular.calibration_oracle_continuum import evaluate, label
from benchmarks.wrapped_angular.calibration_oracle_dilution import (
    TEMPLATES, harmonics, manufactured, model_chunk,
)
from benchmarks.wrapped_angular.calibration_representation import load, save


def test_changing_block_slices_preserves_projection_and_weights():
    cells = Cells(5, 32)
    context = Continuation("local-direction", 2., tuple(np.linspace(.05, .95, 16)), .3)
    truth = cell_truth("fork", cells, steps=6)
    a = evaluate(cells, .3, context, [truth], chunk=2)
    b = evaluate(cells, .3, context, [truth], chunk=5)
    np.testing.assert_allclose(a["squared"], b["squared"], rtol=1.e-11, atol=1.e-13)
    x = harmonics(np.pi*(np.arange(32)+.5)/16, 8)
    index = 3*49+2*49+17
    means = model_chunk(cells, .3, context, 0, 5)[:, :, index]
    independent = 0.
    for w, d in zip(truth.weights, truth.means-means, strict=True):
        independent += np.linalg.lstsq(np.sqrt(w[:, None])*x, np.sqrt(w)*d, rcond=None)[1][0]
    assert a["squared"][0, 1, index] == pytest.approx(independent, abs=1.e-12)
    assert report.decode(index) == (12., 2*294+17)


def test_limits_include_both_cell_errors_and_independent_projection_allowance():
    design = np.full(TEMPLATES, .001)
    weights = np.array([[.1, .2], [.1, .3]])
    truth = np.array([.002, .004])
    squared = np.full(TEMPLATES, 1.)
    squared[131] = .16
    allowance = np.zeros(TEMPLATES)
    allowance[131] = .01
    result, low, high = report.limits(squared, allowance, weights, truth, design)
    eps = np.sqrt(.3*.003**2+.4*.005**2)
    assert result["lower"] == pytest.approx(.3-eps)
    assert result["discrete_upper"] == pytest.approx(.4+eps)
    assert result["lower_index"] == 2*294+33
    assert low[131] == result["lower"] and high[131] == result["discrete_upper"]


def test_miniature_archive_keeps_incompatible_discrete_endpoints_visible(tmp_path, monkeypatch):
    # No registered projection data are read or generated in this bookkeeping test.
    monkeypatch.setattr(report, "PARTITIONS", ((4, 32), (8, 64)))
    controls = dict(manufactured=manufactured(), analytic=dict(truth=[0.]*4, mean=np.zeros((3, 4)).tolist()))
    engine = {"fake": True}
    with ZipFile(tmp_path/report.ARCHIVE, "w") as bundle:
        for n, m in report.PARTITIONS:
            for seed in SEEDS:
                name = label(n, seed)
                metadata = dict(identity=engine, name=name, seed=seed, rings=n, bearings=m, upwind=[.5]*16,
                                orientation=layout(seed)[0], node_ratios=[.9]*4, controls=controls)
                square = np.zeros((4, 2, TEMPLATES))
                if seed == SEEDS[0] and n == 4:
                    square[1] = 1.e4
                arrays = dict(squared=square, allowance=np.zeros_like(square), condition=np.ones((4, 2)))
                path = tmp_path/(name+".npz")
                save(path, arrays, metadata)
                bundle.write(path, path.name)
    tables, receipt = report.reconstruct(tmp_path, engine)
    summary = tables["continuum"]
    assert len(summary) == 24 and len(receipt["members"]) == 6
    failures = summary[~summary.passed]
    assert len(failures) == 2 and (failures["shape"] == "fork").all()
    assert (failures.nesting_excess > 1.).all() and int(summary.vacuous.sum()) == 22
    # An archive member cannot be silently relabelled as another seed.
    with ZipFile(tmp_path/report.ARCHIVE) as archive:
        raw = archive.read(label(4, SEEDS[0])+".npz")
    with pytest.raises(ValueError, match="identity"):
        report.check_arrays(*load(BytesIO(raw)), Cells(4, 32), SEEDS[1], engine)
