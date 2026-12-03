# Laacher See (ca. 13 ka), primary airfall: empirical methods on one regional footprint

All methods use the same accepted observations, geographic holdouts and integration area. No method is designated preferred.

**79 reported measurements and 9 reported minima fitted as points, 0 lower-censored fits, 8 upper limits, 53 two-sided intervals.** The observation hull covers 372,186 km². The automatic validation buffer is 7.44 km.

![Matched median isopachs](isopachs.png)

The full observation hull and every accepted location are in view. The coloured field is clipped to the exact hull; fine coastlines are context only. [Map frame and rendering provenance](map-display.json).

| Quantity | GP ensemble | Trend-regularized cubic spline |
|---|---:|---:|
| Principal median-map volume inside hull (km³) | 20.00 | 22.62 |
| Integrated Q25–Q75 thickness (km³) | 15.23–26.35 | 18.76–27.32 |
| Outer equal-region negative log score ↓ | 7.832 | 3.544 |
| Outer log-thickness RMSE ↓ | 7.264 | 3.923 |
| Outer 95% observation-interval coverage | 67.0% | 59.1% |

Lower predictive score and RMSE are better. Coverage must be read with interval width and predictive score; wider intervals alone are not improvement.

![Withheld predictions and regional volumes](diagnostics.png)

## Scope

The footprint is the convex hull of measured/bounded locations, with no source point or invented observations added. It can contain large unsampled gaps and can exclude proximal deposits. These are **regional bulk fallout volumes, not total eruption volumes or dense-rock equivalents**. No global extrapolation enters this comparison.

Volume integrates pointwise median thickness over the observation hull. The endpoints integrate the pointwise 25th and 75th percentiles of latent thickness over that same area. [Band integrals and refinements](thickness-bands.json)

## Fitted methods

### GP ensemble

```json
{
  "candidate": {
    "tail": "stacked"
  },
  "components": [
    {
      "weight": 1.0,
      "model": {
        "candidate": {
          "tail": "power",
          "length_factor": 0.75,
          "noise_ratio": 1.5
        },
        "beta": [
          4.673310308256777,
          7.554256540264058,
          2.490546790544439,
          0.7468830887684947
        ],
        "radius_scale_km": 354.53872816863554,
        "length_km": 280.442529703101,
        "amplitude_log": 1.0485849330249366,
        "noise_log": 1.572877399537405,
        "jitter": 1.099530361766911e-09,
        "trend_on_constraint_boundary": false,
        "uncertainty": "conditional Laplace"
      }
    }
  ],
  "dominant_tail": "power",
  "observation_discrepancy_variance_log": 29.7822088770712,
  "trend_on_constraint_boundary": false,
  "uncertainty": "Predictive mixture; includes disagreement among retained candidates, conditional on each fit and estimated weights. Fitted-parameter uncertainty is not integrated."
}
```

### Trend-regularized cubic spline

```json
{
  "method": "spline",
  "candidate": {
    "tail": "power",
    "knot_intervals": 2,
    "tension": 0.0,
    "smoothing": 0.01,
    "trend_strength": 1.0,
    "noise_ratio": 1.5
  },
  "bounds_km": [
    -145.55137207037214,
    -556.4646506219889,
    517.2036713031398,
    603.3040865927308
  ],
  "knot_intervals_xy": [
    1,
    2
  ],
  "n_coefficients": 20,
  "noise_log": 1.5728773995373786,
  "amplitude_log": 1.048584933024919,
  "trend_beta": [
    4.673310236902514,
    7.554256316594436,
    2.4905461649301484,
    0.7468831664376732
  ],
  "trend_radius_scale_km": 354.53872816863554,
  "trend_on_constraint_boundary": false,
  "effective_df_exact": 3.283575679644616,
  "newton_decrement": 6.515406980012728e-28,
  "newton_iterations": 3,
  "quadrature_order": 6,
  "uncertainty": "Conditional Laplace",
  "uncertainty_omits": [
    "fitted trend",
    "noise and smoothing estimation",
    "knot/trend selection",
    "sampling and preservation bias",
    "vent location error"
  ],
  "pseudo_observations": 0
}
```

Every explored candidate is retained in the selection tables. All response-dependent choices are retuned within training folds; no hand-placed pseudo-data enter the likelihood.

## Reliability checks

- All probability intervals condition on fitted parameters and selected settings; they omit parameter/selection and preservation/sampling uncertainty.
- Four geographic outer folds evaluate the entire tuning procedure; this is development evidence, not independent external validation.
- Geographic-deletion volume ranges show refitting sensitivity and are not confidence intervals.
- GP ensemble: held-out 95% observation coverage is only 67.0%; uncertainty is undercovered.
- Trend-regularized cubic spline: held-out 95% observation coverage is only 59.1%; uncertainty is undercovered.

## Reproduce and inspect

```sh
tephra-isopachs compare 'Laacher See (ca. 13 ka), primary airfall' --output results/new-regional-run
```

[Complete numerical report](report.json) · [Withheld predictions](heldout_predictions.csv) · [Accepted observation semantics](accepted_observations.csv) · [Selection tables](selection/README.md)

The JSON records input/source hashes, package versions, all fold memberships, regional integration refinements, conditional-volume sampling precision and geographic-deletion sensitivity. Historical GP global calculations remain separate.

## Which parts are actually supported?

Read the [local support and complete-contour audit](support/README.md) before extrapolating these hull volumes. It screens unsampled gaps, tests closure under geographic deletion, and separates interpolation from proximal/distal assumptions.
