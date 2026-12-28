# Fitting reported minima, upper limits and ranges

The [whole-section and joint SPS products](section-evidence.md) use this threshold convention for initialization. Their final fit models the probability of exceeding a lower limit. The signed source surveys and historical comparisons below retain threshold fitting throughout.

Use the survey fitting rule at every distance and bearing, including the training set of every holdout fold. Score those forecasts separately according to the field evidence. A source can describe the base of an ash bed and report only its exposed thickness. Fitting that minimum as a point lets residuals increase on either side of the reported value. This can control very thick extrapolations around a cluster of minima. It can also underestimate total fallout where the missing section was thick.

The [comparison of four reporting assumptions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/partial-exposure/README.md) tests the consequences on three development surveys. A threshold model raised the whole-Earth median map integrals by 16–25% but gave conflicting results on measured beds across different holdouts. The physical reason a section was incomplete matters to the interpretation.

| Field report | Principal fit | Model map |
|---|---|---|
| A measured thickness `t` | Point likelihood at `t`, including any documented observation error | Point symbol coloured at `t` |
| Only a lower limit `>L` or `≥L` | Same point likelihood as a measurement of `L` | Same point symbol and thickness colour as a measurement at `L` |
| Only an upper limit `<U` or `≤U` | Probability of thickness below `U` | Downward triangle at the reporting threshold, including interpreted limits |
| A range `[L,U]` | Probability between both endpoints, including both in every fold | Square, with the lower edge used for the colour scale and both endpoints in the data |
| Occurrence without a defensible thickness | Retain its source record and evidence status | Identify separately in source or occurrence maps |

### Preparing and revising a dataset

Preserve the source row, site identifier, printed qualifier, units and original CSV checksum. The reported table keeps `Kind=lower_limit` and its positive `Limit_cm`. Register it in `reported_file`. The corresponding registered `file` is the reproducible fitting table. It preserves all row numbers and evidence IDs. A lower-only row has `Kind=measurement`, `Thickness=L`, an empty `Limit_cm`, and `Reported_lower_limit_cm=L`. The other rows keep their original fields. Store a genuine range as `Kind=interval` with `Lower_cm` and `Upper_cm`. The source audit continues to identify the reported table by its original hash.

After a source revision, regenerate the registered fitting files with `python -m benchmarks.minimum_fit_inputs --write` and verify them with `python -m benchmarks.minimum_fit_inputs`. An unregistered CSV passed to the normal fit command gets the same conversion. Archive the previous map edition and replay historical results with its own input identity.

### Changing a method or figure

Use the registered fitting table for training, tuning, posterior integration and model-map overlays. Pass custom paths through `model_input`. Keep the fitting input hash in caches, figures and predictions. Source checksums alone cannot identify the observation policy.

Draw fitted minima with the measurement symbol. Use the original source kind on geological evidence maps whose purpose is to show what investigators reported. Use the point values for geometry, contour brackets and support calculations as well. A bracket that uses a reported minimum is conditional on accepting that value as a point. Keep its original qualifier in the ledger and map metadata. With fixed inputs, settings and seed, removing only the provenance annotation must leave all numerical fits, intervals, legacy point-event scores, contour geometry and map integrations unchanged.

### Holdout reporting by field evidence

At each held-out documented minimum `L`, score the preserved-bed predictive distribution using `−log P(T ≥ L) = −log(1 − F(L))`. This is not a pass/fail test on the median and does not penalize predictions for being too thick. Report these scores separately from the point negative log score and central 50%/95% coverage for measured beds. Upper limits and ranges retain their original event scores in the fit receipt; neither is counted as a measured bed or a lower-only bound here.

[Catalogue field-validation table](../../comparisons/field-validation.csv) uses the registered minimum marker and row ID to rescore unchanged archived forecasts, checking input and prediction hashes. Each design has per-fold rows and an equal-fold mean over nonempty groups. An empty group is blank; if a stored CDF rounded to 1, the reconstructed event score is infinite and flagged, not clipped. Resolve such an event with a direct log-survival calculation if finer precision is needed. Existing packet scores remain available for historical replay, but they treat fitted minima as points. Use the field-validation scoring rules in both revisions when comparing fits; use the same input evidence and held-out splits for matched comparisons.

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

For a comparison on identical field rows, use [the paired check](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). [Sensitivity to individual eruptions](../../comparisons/README.md#does-one-eruption-change-the-comparison) can change the apparent ordering even with a common target set.

Regenerate this report with `python -m benchmarks.wrapped_angular.field_validation --write` or score an earlier checkout with `--root PATH` without modifying it.

Changes to dataset registration, likelihoods, validation or plot symbols must pass the four-kind regression tests and the catalogue replay. Run `python -m benchmarks.minimum_fit_inputs` to verify reported-to-fitted values and `python -m benchmarks.wrapped_angular.verify` to check the published event types, predictions and maps. Retain the accepted values, coordinates, duplicate decisions, sample uncertainty and exclusions from the source audit. [Regression tests](../../tests/test_minimum_fitting.py)
