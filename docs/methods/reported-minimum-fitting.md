# Fitting reported minima, upper limits and ranges

Follow the input and target through to the final score. The same numerical thickness can be a starting value, a reporting threshold or a measurement.

## Primary single field and joint phases

Use `tephra-isopachs sections SLUG` and the registered `phases_file`. Read the [section equations and checks](section-evidence.md) and [joint component construction](joint-sps.md). Preserve the original inequality in the register. For a continuous thickness model, strict and inclusive endpoints have the same probability.

| Field report | Contribution when the modeled quantity matches the observation | Held-out absolute log distance |
|---|---|---|
| Measured `t` | Log residual, robust in joint calibration | Absolute difference from ln t |
| Only `>L` or `≥L` | −ln Φ((μ − ln L)/σ) | max(0, ln L − μ) |
| Only `<U` or `≤U` | −ln Φ((ln U − μ)/σ) | max(0, μ − ln U) |
| Range [L,U] | Negative log of the difference between upper and lower normal CDFs | Distance to [ln L, ln U] |
| Presence without a thickness bound | Preserve occurrence and source for interpretation | No thickness score |

Here μ is the log of **summed linear thickness** for the relevant fields and σ combines ln 2 and reported log error in quadrature. A minimum still rewards extra thickness just above the threshold, with diminishing influence. In validation the distance is already zero there. A structural bound inferred by containment has a one-sided penalty only on violation.

- Sum disjoint bed bounds once per physical section. A partial log can establish a floor on the sequence even when every observed bed is measured exactly. A ceiling on one bed cannot cap an incomplete sequence.
- The table gives the event terms. Primary SPS also integrates over a nonnegative missing log thickness ratio in the footprint, steering and radial profile. A partial subtotal has a different observation process from a directly reported limit. See the [likelihood, prior weights and support rules](section-evidence.md#conditional-fit). This regularization can penalize very large predictions even where the survival term alone would be nearly flat. The joint amount and reach stages retain the one-sided event. Lower limits alone cannot identify a finite upper scale.
- In the interactive atlas, upward triangles indicate minima. The signed survey's `fit_event` and static isopach symbols describe a separate fit. A plotted point alone cannot establish an intact deposit.

## Signed source surveys and historical comparisons

For `tephra-isopachs fit SLUG` the point assumption persists in training, including within each holdout. It can suppress extrapolation around clusters of minima and underestimate missing material. The [comparison of four reporting assumptions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/partial-exposure/README.md) found conflicting effects on measured beds in three development surveys. The remaining instructions on this page apply to this survey workflow.

### Preparing and revising a dataset

Preserve the source row, site identifier, printed qualifier, units and original CSV checksum. The reported table keeps `Kind=lower_limit` and its positive `Limit_cm`. Register it in `reported_file`. The corresponding registered `file` is the reproducible fitting table. It preserves all row numbers and evidence IDs. A lower-only row has `Kind=measurement`, `Thickness=L`, an empty `Limit_cm`, and `Reported_lower_limit_cm=L`. The other rows keep their original fields. Store a genuine range as `Kind=interval` with `Lower_cm` and `Upper_cm`. The source audit continues to identify the reported table by its original hash.

After a source revision, regenerate the registered fitting files with `python -m benchmarks.minimum_fit_inputs --write` and verify them with `python -m benchmarks.minimum_fit_inputs`. An unregistered CSV passed to the normal fit command gets the same conversion. Archive the previous map edition and replay historical results with its own input identity.

### Reproducing a survey method or figure

Use the registered fitting table for training, tuning, posterior integration and model-map overlays. Pass custom paths through `model_input`. Keep the fitting input hash in caches, figures and predictions. Source checksums alone cannot identify the observation policy.

Draw fitted minima with the measurement symbol. Use the original source kind on geological evidence maps whose purpose is to show what investigators reported. Use the point values for geometry, contour brackets and support calculations as well. A bracket that uses a reported minimum is conditional on accepting that value as a point. Keep its original qualifier in the ledger and map metadata. With fixed inputs, settings and seed, removing only the provenance annotation must leave all numerical fits, intervals, legacy point-event scores, contour geometry and map integrations unchanged.

### Holdout reporting by field evidence

At each held-out documented minimum `L`, score the preserved-bed predictive distribution using `−log P(T ≥ L) = −log(1 − F(L))`. This is not a pass/fail test on the median and does not penalize predictions for being too thick. Report these scores separately from the point negative log score and central 50%/95% coverage for measured beds. Upper limits and ranges retain their original event scores in the fit receipt; neither is counted as a measured bed or a lower-only bound here.

[Catalogue field-validation table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/field-validation.csv) uses the registered minimum marker and row ID to rescore unchanged archived forecasts, checking input and prediction hashes. Each design has per-fold rows and an equal-fold mean over nonempty groups. An empty group is blank; if a stored CDF rounded to 1, the reconstructed event score is infinite and flagged, not clipped. Resolve such an event with a direct log-survival calculation if finer precision is needed. Existing packet scores remain available for historical replay, but they treat fitted minima as points. Use the field-validation scoring rules in both revisions when comparing fits; use the same input evidence and held-out splits for matched comparisons.

#### When a tail rounds away

A rounded CDF of 1 cannot tell you how far into the tail a documented minimum lies. Even a CDF just below 1 can lose most of the precision of its complement. For instance, a standard normal variable exceeds 9 with probability about 1.13 × 10⁻¹⁹. Its binary64 CDF rounds to 1, while the log probability of exceedance is about −43.63 nats.

For **new checks with the training-only posterior in memory**, use [one_sided_scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/mixture_tails.py). Pass the regional posterior from the original fold and the omitted rows from the same survey edition, with their original row IDs. Check input hashes and split membership separately. The function evaluates the preserved-bed distribution, including the supplied measurement errors. It returns log probabilities for upper limits and minima, keyed by row ID. Negate to obtain losses and aggregate each evidence kind separately. It skips point measurements and intervals. Keep the archived results intact. A saved CDF or a full-data fit cannot stand in for the training-only law.

```python
from benchmarks.wrapped_angular.mixture_tails import one_sided_scores

scores = one_sided_scores(posterior, held_out)
minima = held_out.reported_minimum | (held_out.lower_censored & ~held_out.interval)
minimum_losses = [-scores[i] for i in held_out.row_ids[minima]]
```

For each event threshold on the log thickness scale, standardize it separately within each Gaussian component. Compute log sums of weight times the component CDF and survival probability, subtracting the log sum of weights. Keep the smaller probability's log `s` and derive the other log as `log1p(-exp(s))`. When `s ≤ −log(2)` the absolute sensitivity of this complement to error in `s` is at most one. Its relative sensitivity to absolute error in `s` is at most `1/log(2)`. This controls error propagation in exact arithmetic. It gives no universal floating-point accuracy guarantee. If the small probability underflows, the larger probability's log may round to zero. An unrepresentable small-tail log raises an error. The [numerical tests](../../tests/test_mixture_tails.py) include rare components, weight scaling, both minimum encodings and a synthetic held-out fit.

For a comparison on identical field rows, use [the paired check](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). [Sensitivity to individual eruptions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#does-one-eruption-change-the-comparison) can change the apparent ordering even with a common target set.

Regenerate this report with `python -m benchmarks.wrapped_angular.field_validation --write` or score an earlier checkout with `--root PATH` without modifying it.

Changes to dataset registration, likelihoods, validation or plot symbols must pass the four-kind regression tests and the catalogue replay. Run `python -m benchmarks.minimum_fit_inputs` to verify reported-to-fitted values and `python -m scripts.publish_catalogue --verify` to check the published event types, predictions and maps. Retain the accepted values, coordinates, duplicate decisions, sample uncertainty and exclusions from the source audit. [Regression tests](../../tests/test_minimum_fitting.py)
