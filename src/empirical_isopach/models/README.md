# Fallout model

[Wrapped angular covariance](wrapped_angular/README.md) fits one whole-Earth primary thickness field to all accepted observations. [Methods and validation](../../../docs/methods/wrapped-angular-covariance.md)

## Experimental allocation of observed thickness

The [Novarupta development study](../../../comparisons/phase-fields/novarupta/README.md) found that separately projected log totals and component logs can be incompatible. The conditional model uses one distribution over positive components given fully or partly resolved sums and isolated layers. The [mathematics](../../../comparisons/phase-fields/novarupta/METHOD.md) describes its sampling checks. Keep this model opt-in. The existing wrapped estimator supplies the released maps.

Use `predict_layers` for a small set of locations with positive components. Columns are total, remainder, marker 1 and marker 2, in cm. Enter a measured sum even when only some of its parts were measured. When all three components are known, omit the redundant total. Leave unmeasured cells empty with `None` or `np.nan`. Each entirely empty row requests a forecast.

```python
from src.empirical_isopach.models.phase_allocation import predict_layers

forecast = predict_layers(
    [10., 12., 20.],  # km from vent
    [180., 192., 210.],  # degrees clockwise from north
    [[25., None, 5., None], [None, None, None, 10.], [None] * 4],
)
if forecast.mean_cm is not None:
    print(forecast.target_indices, forecast.mean_cm.round(2))
```

The third row gives a mean of 56.19 cm, split into 39.26, 6.72 and 10.21 cm. Use `mean_log_cm` for expected natural logs. Exponentiating these log forecasts generally loses additivity. Failed log integration raises `ArithmeticError`. Unstable depth estimates leave `mean_cm` set to `None`. Inspect `forecast.checks` for numerical stability. These checks cannot measure uncertainty in the field.

The priors are fixed at the study settings unless supplied explicitly. The model assumes exact, positive readings and three mutually exclusive components. It has no censoring or absence model. For the historical replay only, the study treats seven minimum depths as exact during training and scores only shortfalls at those sites. Keep an entire withheld station's readings and any neighbours inside its exclusion radius out of training.

**Acceptance check for the installed implementation, 19 December 2026.** Starting at `f9ec92632d44b569ccbd1d9fcfdd2debe6d4efd0`, retain the complete [Student proposal replay](../../../comparisons/phase-fields/novarupta/TAILS.md) with the same inputs, masks, proposal and seeds. Require all 66 integrations and 74 scored rows, the same stopping checkpoints and log forecasts within 0.000001. This is a software replay on known outcomes. For additive summaries compute component means by integrating out conditional Gaussian innovations analytically, then sum in cm. Test against a known conditional lognormal distribution and one-dimensional physical-space quadrature. Report the numerical stability of these additional means separately. Check that their logs vary by at most 0.02 across scrambles and 0.01 across the last two sample sizes. Flag unresolved means. Do not use arithmetic means for the existing log forecast scores.

**Replay.** At `637d722b`, `python -m benchmarks.novarupta_allocation --student` reproduced all 74 scored rows and stopping checkpoints within the stated tolerance. All 66 additive estimates passed. The largest between-scramble range in log arithmetic mean was 0.00768 or less and the largest change was below 0.00559. The two reference calculations in [the tests](../../../tests/test_novarupta_allocation.py) passed. These results support numerical reuse of the method. The [geographic transfer test](../../../comparisons/phase-fields/novarupta/README.md) still fails for total thickness.
