# Sakurajima An-ei (1779–1782), P2 airfall fallout reconstruction

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **0.228** | 0.137–0.401 | 4.675 | 94.4% |
| Cubic spline | observation hull | **0.54** | 0.303–1.06 | 2.571 | 79.2% |
| [Multiscale directional ensemble](directional/README.md) | whole Earth | **17.5** | 5.72–49.7 | 1.843 | 90.3% |
| [Spherical mixture](spherical-mixture/README.md) | whole Earth | **7.13** | 3.08–23.7 | 2.330 | 88.9% |
| [Bayesian nested footprints](nested-isopachs/README.md) | whole Earth | **6.5** | 4.21–11 | 1.837 | 87.5% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Sakurajima An-ei (1779–1782), P2 airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](directional/deposit.png)

![Sakurajima An-ei (1779–1782), P2 airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](spherical-mixture/deposit.png)

![Sakurajima An-ei (1779–1782), P2 airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](nested-isopachs/deposit.png)

## Inside the observation hull

![Sakurajima An-ei (1779–1782), P2 airfall · GP ensemble and cubic spline on a common scale and the full observation hull](isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained.

[Volume and geographic prediction plot](overview.png)

## Regional fit details

All methods use the same accepted observations, geographic holdouts and integration area. No method is designated preferred.

**72 exact measurements, 0 lower-censored fits, 0 upper limits, 2 two-sided intervals.** The observation hull covers 29,568 km². The automatic validation buffer is 0.72 km.

![Matched median isopachs](isopachs.png)

The full observation hull and every accepted location are in view. The coloured field is clipped to the exact hull; fine coastlines are context only. [Map frame and rendering provenance](map-display.json).

| Quantity | GP ensemble | Trend-regularized cubic spline |
|---|---:|---:|
| Principal median-map volume inside hull (km³) | 0.23 | 0.54 |
| Integrated Q25–Q75 thickness (km³) | 0.14–0.40 | 0.30–1.06 |
| Outer equal-region negative log score ↓ | 4.675 | 2.571 |
| Outer log-thickness RMSE ↓ | 3.650 | 40.926 |
| Outer 95% observation-interval coverage | 94.4% | 79.2% |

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
          "length_factor": 1.5,
          "noise_ratio": 1.5
        },
        "beta": [
          4.76569678972513,
          4.738906770905044,
          2.177614039924452,
          1.6612049587640587
        ],
        "radius_scale_km": 14.57530719881374,
        "length_km": 18.08622061503794,
        "amplitude_log": 1.177504583030153,
        "noise_log": 1.7662568745452294,
        "jitter": 1.3865170430570144e-09,
        "trend_on_constraint_boundary": true,
        "uncertainty": "conditional Laplace"
      }
    }
  ],
  "dominant_tail": "power",
  "observation_discrepancy_variance_log": 14.021706059201787,
  "trend_on_constraint_boundary": true,
  "uncertainty": "Predictive mixture; includes disagreement among retained candidates, conditional on each fit and estimated weights. Fitted-parameter uncertainty is not integrated."
}
```

### Trend-regularized cubic spline

```json
{
  "method": "spline",
  "candidate": {
    "tail": "exponential",
    "knot_intervals": 1,
    "tension": 1.0,
    "smoothing": 0.01,
    "trend_strength": 0.0,
    "noise_ratio": 0.75
  },
  "bounds_km": [
    -33.759405764575455,
    -31.201956773147973,
    689.9631225452613,
    489.23916632606586
  ],
  "knot_intervals_xy": [
    1,
    1
  ],
  "n_coefficients": 16,
  "noise_log": 0.965608217798162,
  "amplitude_log": 1.2874776237308827,
  "trend_beta": [
    3.673990310212388,
    1.7400398311052696,
    1.0638608539645855,
    1.3510470381280901
  ],
  "trend_radius_scale_km": 14.57530719881374,
  "trend_on_constraint_boundary": false,
  "effective_df_exact": 6.152681777305744,
  "newton_decrement": 3.378855198666355e-24,
  "newton_iterations": 2,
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
- Trend-regularized cubic spline geographic deletion folds 3 have an unrepresentable expected volume. Their median-map integrals, observed-site predictions and log expected volumes are retained.
- Trend-regularized cubic spline: held-out 95% observation coverage is only 79.2%; uncertainty is undercovered.
- Spline selection reaches an explored search boundary: knot_intervals. This is a bounded-grid result, not proof of a continuous optimum.

## Reproduce and inspect

```sh
tephra-isopachs compare 'Sakurajima An-ei (1779–1782), P2 airfall' --output results/new-regional-run
```

[Complete numerical report](report.json) · [Withheld predictions](heldout_predictions.csv) · [Accepted observation semantics](accepted_observations.csv) · [Selection tables](selection/README.md)

The JSON records input/source hashes, package versions, all fold memberships, regional integration refinements, conditional-volume sampling precision and geographic-deletion sensitivity. Historical GP global calculations remain separate.

## Which parts are actually supported?

Read the [local support and complete-contour audit](support/README.md) before extrapolating these hull volumes. It screens unsampled gaps, tests closure under geographic deletion, and separates interpolation from proximal/distal assumptions.
