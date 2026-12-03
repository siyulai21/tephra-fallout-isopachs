# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall: empirical methods on one regional footprint

All methods use the same accepted observations, geographic holdouts and integration area. No method is designated preferred.

**135 reported measurements and 53 reported minima fitted as points, 0 lower-censored fits, 1 upper limits, 5 two-sided intervals.** The observation hull covers 3,205,873 km². The automatic validation buffer is 18.15 km.

![Matched median isopachs](isopachs.png)

The full observation hull and every accepted location are in view. The coloured field is clipped to the exact hull; fine coastlines are context only. [Map frame and rendering provenance](map-display.json).

| Quantity | GP ensemble | Trend-regularized cubic spline |
|---|---:|---:|
| Principal median-map volume inside hull (km³) | 221.82 | 259.75 |
| Integrated Q25–Q75 thickness (km³) | 175.38–282.47 | 233.02–289.83 |
| Outer equal-region negative log score ↓ | 2.122 | 2.076 |
| Outer log-thickness RMSE ↓ | 1.630 | 1.777 |
| Outer 95% observation-interval coverage | 86.7% | 91.5% |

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
          4.12493056741766,
          3.57743970668862,
          1.2067131639022317,
          0.8116636983517975
        ],
        "radius_scale_km": 596.7211416116063,
        "length_km": 1253.350415663766,
        "amplitude_log": 1.0049914710928585,
        "noise_log": 1.5074872066392877,
        "jitter": 1.0100078569693878e-09,
        "trend_on_constraint_boundary": false,
        "uncertainty": "conditional Laplace"
      }
    }
  ],
  "dominant_tail": "power",
  "observation_discrepancy_variance_log": 0.0,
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
    "knot_intervals": 1,
    "tension": 0.0,
    "smoothing": 10000.0,
    "trend_strength": 1.0,
    "noise_ratio": 1.5
  },
  "bounds_km": [
    -326.22288298146907,
    -1030.9833659986036,
    2306.547298083704,
    2235.0786879160755
  ],
  "knot_intervals_xy": [
    1,
    1
  ],
  "n_coefficients": 16,
  "noise_log": 1.507487206639287,
  "amplitude_log": 1.004991471092858,
  "trend_beta": [
    4.124930567389418,
    3.5774397876355297,
    1.2067132215579828,
    0.8116637290908025
  ],
  "trend_radius_scale_km": 596.7211416116063,
  "trend_on_constraint_boundary": false,
  "effective_df_exact": 2.856761196108882,
  "newton_decrement": 3.012973914250247e-17,
  "newton_iterations": 1,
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
- GP ensemble: held-out 95% observation coverage is only 86.7%; uncertainty is undercovered.
- Spline selection reaches an explored search boundary: smoothing, knot_intervals. This is a bounded-grid result, not proof of a continuous optimum.

## Reproduce and inspect

```sh
tephra-isopachs compare 'Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall' --output results/new-regional-run
```

[Complete numerical report](report.json) · [Withheld predictions](heldout_predictions.csv) · [Accepted observation semantics](accepted_observations.csv) · [Selection tables](selection/README.md)

The JSON records input/source hashes, package versions, all fold memberships, regional integration refinements, conditional-volume sampling precision and geographic-deletion sensitivity. Historical GP global calculations remain separate.

## Which parts are actually supported?

Read the [local support and complete-contour audit](support/README.md) before extrapolating these hull volumes. It screens unsampled gaps, tests closure under geographic deletion, and separates interpolation from proximal/distal assumptions.
