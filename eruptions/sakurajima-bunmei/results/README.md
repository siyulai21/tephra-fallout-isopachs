# Sakurajima Bunmei (1471–1476), P3 airfall fallout reconstruction

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **0.367** | 0.252–0.539 | 3.690 | 74.3% |
| Cubic spline | observation hull | **0.319** | 0.239–0.522 | 5.151 | 67.6% |
| [Multiscale directional ensemble](directional/README.md) | whole Earth | **0.821** | 0.446–1.97 | 1.368 | 94.3% |
| [Spherical mixture](spherical-mixture/README.md) | whole Earth | **0.589** | 0.418–1.51 † | 1.792 | 82.9% |
| [Bayesian nested footprints](nested-isopachs/README.md) | whole Earth | **0.645** | 0.482–0.928 † | 1.505 | 87.6% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Sakurajima Bunmei (1471–1476), P3 airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](directional/deposit.png)

![Sakurajima Bunmei (1471–1476), P3 airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](spherical-mixture/deposit.png)

![Sakurajima Bunmei (1471–1476), P3 airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](nested-isopachs/deposit.png)

## Inside the observation hull

![Sakurajima Bunmei (1471–1476), P3 airfall · GP ensemble and cubic spline on a common scale and the full observation hull](isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained.

[Volume and geographic prediction plot](overview.png)

## Regional fit details

All methods use the same accepted observations, geographic holdouts and integration area. No method is designated preferred.

**104 reported measurements and 1 reported minima fitted as points, 0 lower-censored fits, 3 upper limits, 5 two-sided intervals.** The observation hull covers 1,749 km². The automatic validation buffer is 0.93 km.

![Matched median isopachs](isopachs.png)

The full observation hull and every accepted location are in view. The coloured field is clipped to the exact hull; fine coastlines are context only. [Map frame and rendering provenance](map-display.json).

| Quantity | GP ensemble | Trend-regularized cubic spline |
|---|---:|---:|
| Principal median-map volume inside hull (km³) | 0.37 | 0.32 |
| Integrated Q25–Q75 thickness (km³) | 0.25–0.54 | 0.24–0.52 |
| Outer equal-region negative log score ↓ | 3.690 | 5.151 |
| Outer log-thickness RMSE ↓ | 2.019 | 2.548 |
| Outer 95% observation-interval coverage | 74.3% | 67.6% |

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
      "weight": 0.12515643753433153,
      "model": {
        "candidate": {
          "tail": "exponential",
          "length_factor": 0.25,
          "noise_ratio": 1.5
        },
        "beta": [
          5.363971397707834,
          5.499342701523426,
          3.105349738598303,
          2.5693901214996826
        ],
        "radius_scale_km": 20.313150644624198,
        "length_km": 4.334255251019872,
        "amplitude_log": 0.9252016211502732,
        "noise_log": 1.3878024317254098,
        "jitter": 8.559980397790937e-10,
        "trend_on_constraint_boundary": false,
        "uncertainty": "conditional Laplace"
      }
    },
    {
      "weight": 0.2970834123667508,
      "model": {
        "candidate": {
          "tail": "exponential",
          "length_factor": 0.75,
          "noise_ratio": 1.5
        },
        "beta": [
          5.363971397707834,
          5.499342701523426,
          3.105349738598303,
          2.5693901214996826
        ],
        "radius_scale_km": 20.313150644624198,
        "length_km": 13.002765753059617,
        "amplitude_log": 0.9252016211502732,
        "noise_log": 1.3878024317254098,
        "jitter": 8.559980397790937e-10,
        "trend_on_constraint_boundary": false,
        "uncertainty": "conditional Laplace"
      }
    },
    {
      "weight": 0.5777601500989178,
      "model": {
        "candidate": {
          "tail": "power",
          "length_factor": 0.25,
          "noise_ratio": 1.5
        },
        "beta": [
          6.099471740123272,
          8.73072498094276,
          4.089825679907498,
          3.2482552928510926
        ],
        "radius_scale_km": 20.313150644624198,
        "length_km": 4.334255251019872,
        "amplitude_log": 0.833492004409962,
        "noise_log": 1.250238006614943,
        "jitter": 6.94708921415336e-10,
        "trend_on_constraint_boundary": false,
        "uncertainty": "conditional Laplace"
      }
    }
  ],
  "dominant_tail": "power",
  "observation_discrepancy_variance_log": 2.885027213237825,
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
    "knot_intervals": 6,
    "tension": 0.0,
    "smoothing": 1e-06,
    "trend_strength": 1.0,
    "noise_ratio": 0.75
  },
  "bounds_km": [
    -10.737418602345995,
    -7.239551183088054,
    77.6274821489051,
    50.09304589050794
  ],
  "knot_intervals_xy": [
    6,
    4
  ],
  "n_coefficients": 63,
  "noise_log": 0.6251190033075104,
  "amplitude_log": 0.8334920044100138,
  "trend_beta": [
    6.099472362551769,
    8.730727710943146,
    4.089828107019875,
    3.2482554440607285
  ],
  "trend_radius_scale_km": 20.313150644624198,
  "trend_on_constraint_boundary": false,
  "effective_df_exact": 20.59505324422132,
  "newton_decrement": 1.7357640625563317e-16,
  "newton_iterations": 6,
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
- GP ensemble: held-out 95% observation coverage is only 74.3%; uncertainty is undercovered.
- Trend-regularized cubic spline: held-out 95% observation coverage is only 67.6%; uncertainty is undercovered.

## Reproduce and inspect

```sh
tephra-isopachs compare 'Sakurajima Bunmei (1471–1476), P3 airfall' --output results/new-regional-run
```

[Complete numerical report](report.json) · [Withheld predictions](heldout_predictions.csv) · [Accepted observation semantics](accepted_observations.csv) · [Selection tables](selection/README.md)

The JSON records input/source hashes, package versions, all fold memberships, regional integration refinements, conditional-volume sampling precision and geographic-deletion sensitivity. Historical GP global calculations remain separate.

## Which parts are actually supported?

Read the [local support and complete-contour audit](support/README.md) before extrapolating these hull volumes. It screens unsampled gaps, tests closure under geographic deletion, and separates interpolation from proximal/distal assumptions.
