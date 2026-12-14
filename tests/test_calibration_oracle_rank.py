"""All component errors enter the independent ranking and failed controls remain visible."""

from itertools import product

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_design import MODES
from benchmarks.wrapped_angular.calibration_oracle import norm_limit
from benchmarks.wrapped_angular.calibration_oracle_rank import floors, refinement
from benchmarks.wrapped_angular.calibration_oracle_report import constants


def fabricated():
    # Every shape is tied except two winners. Deliberately separate the
    # unconstrained winner from the constrained one. Use neither real survey
    # measurements nor numerical fitted outputs in these unit controls.
    shape = (4, 2, 3)
    data = dict(
        angular=np.full((4, 2, 882), .5), mean_checks=np.zeros((4, 2)),
        free=np.full((*shape, 882), 3.), lower=np.full((*shape, 882), 4.),
        free_beta=np.zeros((*shape, 120)), ball_beta=np.zeros((*shape, 120)),
        radii=np.arange(1., 25.), ring_conditions=np.ones((3, 24)),
    )
    data["angular"][:, 1] = .25
    data["free"][..., 21:23] = 1.
    data["free"][..., 811] = 1.5
    data["lower"][..., 811] = 2.
    data["upper"] = data["lower"] + 1.e-13
    rows = [
        dict(scale=s, power=p, mode=m, free_winner=21, ball_winner=811,
             columns=120, active=120, condition=2., qr_rank=120, qr_norm=0., qr_pivot_rms=1.,
             qr_direct_rms=1., ball_direct_rms=2., model_rms=2., radius=norm_limit(120),
             ball_norm=0., max_ball_norm=0., multiplier=1.)
        for s, p, m in product([3., 12., 48., 192.], [1., 2.], MODES)
    ]
    header = dict(
        identity=dict(shape="fork", seed=191411, rings=24), support=0., inner_km=.5,
        grid=dict(min_radius_km=1., max_radius_km=24., angular_relative_error=0., radial_cdf_error=0.,
                  weight_error=0., smallest_bearing_mass=1./48), components=rows,
    )
    return data, header


def test_independent_tie_order_and_resolution_flags():
    constants()
    data, header = fabricated()
    result = floors(data, header)
    assert len(result["angular"]) == 8 and len(result["coupled"]) == 24
    assert all(r["passed"] and r["free_index"] == 21 and r["ball_index"] == 811
               and r["free_power"] == 1. and r["free_scale"] == 3. for r in result["floors"])
    low = result["floors"][0]
    high = {**low, "rings": 48, "free_rms": 1.03}
    [row] = refinement([low, high])
    assert row["sensitive_free_rms"] and not row["sensitive_ball_upper"]
    with pytest.raises(ValueError, match="Incomplete"):
        list(refinement([low]))


def test_bad_condition_withholds_the_affected_floor_and_keeps_other_models():
    data, header = fabricated()
    header["components"][0]["condition"] = 1.1e11
    result = floors(data, header)
    assert result["grids"][0]["failed_qr"] == 1
    assert [row["passed"] for row in result["floors"]] == [False, True, True]
    assert all(row["ball_ok"] for row in result["floors"])
    header["grid"]["angular_relative_error"] = 1.e-6
    assert not any(row["passed"] for row in floors(data, header)["floors"])


def test_falsified_rank_or_incomplete_population_is_rejected():
    data, header = fabricated()
    data["free"][0, 0, 0, 20] = .75
    with pytest.raises(ValueError, match="Wrong stored winner"):
        floors(data, header)
    data["upper"] = data["upper"][..., :-1]
    with pytest.raises(ValueError, match="Invalid upper"):
        floors(data, header)
