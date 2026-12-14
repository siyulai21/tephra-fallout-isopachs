"""Check radial sensitivity aggregation, including a changed minimizing component."""

from io import StringIO

import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_oracle_sensitivity import design_check, read_designs, reconstruct


def example():
    rows, controls, minima = [], [], []
    for rings, shift in [(24, 0.), (48, .03)]:
        key = dict(shape="toy", mode="test", seed=123, rings=rings)
        minima.append(dict(**key, free_rms=1.+shift, free_scale=3., free_power=1., free_index=13))
        for scale, increment in [(3., 0.), (12., 1.e-8)]:
            saved = 1.+shift+increment
            full = dict(**key, scale=scale, power=1., columns=6, active=5, condition=2.e8)
            controls.append(dict(**full, free_winner=13, free_rms=saved))
            change = 4.e-8 if scale == 3. else 0.
            rows.append(dict(
                **full, original_index=13, stable_index=7, original_min=saved, stable_min=saved+change,
                lower=saved-5.e-8, upper=saved+(6.e-8 if scale == 3. else 2.e-8), change=change,
                relative_matrix_error=2.e-15, replay=0., outside=0., rank=5, stable_condition=3.,
                pivot_difference=0., ball_limit=1.e-14, passed=True, precision_difference=1.e-26,
                reconstruction_48=1.e-46, reconstruction_80=1.e-78, orth_48=1.e-46, orth_80=1.e-78,
            ))
    primary = dict(coupled=pd.DataFrame(controls), floors=pd.DataFrame(minima))
    return primary, pd.DataFrame(rows)


def test_floors_take_two_different_envelope_winners_and_keep_sensitive_pairs():
    primary, rows = example()
    text = rows.to_csv(index=False, float_format="%.17g")
    copy = read_designs(StringIO(text))
    pd.testing.assert_frame_equal(copy, rows, check_exact=True)
    _, floors, resolution = reconstruct(primary, copy)
    assert floors.changed.all() and floors.passed.all()
    assert (floors.original_scale == 3.).all() and (floors.stable_scale == 12.).all()
    assert floors.loc[0, "lower"] == 1.-5.e-8
    assert floors.loc[0, "upper"] == pytest.approx(1.+3.e-8, rel=1.e-14)
    assert floors.loc[0, "free_limit"] == pytest.approx(5.e-8, abs=1.e-15)
    assert resolution.original_sensitive.all() and resolution.stable_sensitive.all()
    assert not resolution.changed.any()


@pytest.mark.parametrize("field,value", [
    ("precision_difference", 1.e-18), ("rank", 4), ("stable_condition", 1.e8),
    ("replay", 1.e-9), ("ball_limit", 1.e-5), ("relative_matrix_error", 1.e-10),
])
def test_stale_radial_success_flag_rejected(field, value):
    primary, rows = example()
    rows.loc[0, field] = value
    assert not design_check(rows.iloc[0])
    with pytest.raises(ValueError, match="Changed radial diagnostics"):
        reconstruct(primary, rows)
    rows.loc[0, "passed"] = False
    _, floors, _ = reconstruct(primary, rows)
    assert floors.passed.to_list() == [False, True]
