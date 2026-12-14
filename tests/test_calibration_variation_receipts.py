"""Match the variation supplement to the archived occupancy strata on a synthetic packet."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular import calibration_variation_report as study
from benchmarks.wrapped_angular.calibration_occupancy_match import SHAPE_COUNT, TOTAL, category
from benchmarks.wrapped_angular.calibration_variation import packet_law, upper_totals


def synthetic():
    # The two point labels are occupied by one packet group each. A distinct
    # second power has 0.2 probability, unseen transport has 0.1 probability.
    full = np.array([0, SHAPE_COUNT*64, SHAPE_COUNT*16, 1])
    picked = np.zeros(TOTAL, dtype=bool)
    picked[full[:2]] = True
    classes = category(picked.copy(), picked, picked, picked)
    source = dict(positive=np.array([True, True]), design=np.array([0, 4]), packet=np.array([0, 1]),
                  shape=np.array([0, 0]), category=classes)
    log_values = np.full(TOTAL, -np.inf)
    log_values[full] = np.log([.3, .4, .2, .1])
    logs = upper_totals(log_values, classes, 10)
    source.update(log_fractions=logsumexp(logs, axis=1))
    weights = packet_law(source, np.array([.3, .4])/.7)
    info = dict(details=dict(transport_labels=2, regional_labels=2, effective="crosswind-polar"),
                reference=dict(metadata_sha256="a", input_sha256="b", posterior_sha256="c", bounds=0))
    return info, source, dict(log_upper=logs, weights=weights)


def test_direct_point_reconstruction_preserves_the_two_label_resolutions():
    parent, arrays, totals = synthetic()
    records, error, transport = study.resolution(parent, arrays, totals, False)
    assert transport == pytest.approx(.1) and error == 0.
    assert records["transport"]["lower"] == pytest.approx(.5-.3/.7+.1)
    assert records["transport-power"]["lower"] == pytest.approx(.3)
    arrays["category"][1] = 6
    with pytest.raises(AssertionError):
        study.resolution(parent, arrays, totals, False)


def test_changed_envelope_sum_is_retained_as_a_failure(tmp_path, monkeypatch):
    info, arrays, totals = synthetic()
    before = BytesIO()
    np.savez_compressed(before, **arrays)
    info["archive"] = sha256(before.getvalue()).hexdigest()
    with ZipFile(tmp_path/study.PACKETS, "w") as parent:
        parent.writestr("engine.json", "{}")
        parent.writestr("demo.json", json.dumps(info))
        parent.writestr("demo.npz", before.getvalue())
    monkeypatch.setattr(study, "PRIOR", tmp_path)
    monkeypatch.setattr(study, "protocol", lambda: {"test": True})
    identity = study.stamp("demo", info, sha256(b"{}").hexdigest(), study.protocol())
    target = tmp_path/study.ARCHIVE
    for failed in (False, True):
        if failed:
            totals["log_upper"][0, 0] += .1
        stream = BytesIO()
        np.savez_compressed(stream, **totals)
        metadata = dict(archive=sha256(stream.getvalue()).hexdigest(), identity=identity, error=0.)
        with ZipFile(target, "w") as package:
            package.writestr("engine.json", "{}")
            package.writestr("demo.json", json.dumps(metadata))
            package.writestr("demo.npz", stream.getvalue())
        tables = study.replay(target, ["demo"])
        check = tables["checks"].iloc[0]
        assert check.status == ("replay-failure" if failed else "complete")
        assert len(tables["limits"]) == (0 if failed else 2)
