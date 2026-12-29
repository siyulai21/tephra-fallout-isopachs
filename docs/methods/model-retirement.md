# Retire five experimental fallout predictors

This development comparison selected **Angular Reach + transport trend** for publication and **Angular Reach + smooth narrow** as its second choice. [Gap and flank thinning](regional-flanks.md) followed that comparison. See [single-field SPS](steered-single-field.md) and the [section workflow](section-evidence.md) for current publication. Explicit Wrapped and original Angular Reach controls remain available for paired comparisons. Both preferred variants use the same Wrapped angular covariance implementation and train on the same accepted observations. Retain its shared regional covariance code. The regional overlap experiment used a separate Gaussian process.

The [pre-cleanup edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f) retains the retired predictors, their tests and previously published packets. This [supervisor directive](https://github.com/siyulai21/tephra-fallout-isopachs/issues/293) concerns the 38 matching edition pairs. New eruption submissions have their own review.

## Paired prediction and contour review

Compare all 13 configurations on 320 signed splits, with 10,461 withheld forecasts each. Match ordered training and test rows plus the input hash against the primary receipts. Rerun sparse flank on the revised Tambora and newly included St. Vincent editions. The other results replay the [Wrapped and Angular Reach snapshots](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/angular-reach.csv), [transport trend](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/transport-trend.csv), [smooth narrow](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/smooth-narrow.csv), [moment-matched GPs](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive), [overlap](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) and [joint settling](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). All 4,160 fits passed their numerical checks. Forecasts from the three designs can share observations. Average folds within eruptions, then eligible eruptions equally. Lower measured log loss is better.

Inspect the full, intermediate and proximal atlas views alongside [the systematic contour review](contour-naturalness.md#findings-across-38-eruptions). Use the 223 fixed levels shown on the Wrapped maps and 114 additional levels at 0.1, 0.25 and 0.5 cm. The bend count flags an inward turn of at least 45° over 2% of the perimeter. Count affected levels once. Compare vent enclosure, detached highs, evidence conflicts and inter-level geometry. The [eruption-level table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/model-retirement.csv) preserves missing levels, measured misses, coverage and event scores. It uses the later fine-grid measurements for the settled joint fits and the documented review grids for the other methods.

| Field | Geographic | Quadrant | Distal | Standard sharp / thin sharp | Disposition |
|---|---:|---:|---:|---:|---|
| Angular Reach + transport trend | 1.337 | 1.882 | 1.583 | 0 / 3 | Primary |
| Angular Reach + smooth narrow | 1.346 | 1.877 | 1.707 | 0 / 3 | Second choice |
| Original Angular Reach | 1.362 | 1.877 | 1.752 | 0 / 0 | Reference |
| Wrapped angular covariance | 1.357 | 1.827 | 1.783 | 0 / 0 | Reference |
| Sparse flank | 1.365 | 1.834 | 1.730 | 1 / 4 | Archive |
| Log-radius GP | 1.301 | 1.678 | 1.598 | 71 / 30 | Archive |
| Directional thinning | 1.331 | 1.726 | 1.727 | 85 / 47 | Archive |
| Gaussian overlap | 1.418 | 1.743 | 1.851 | 11 / 4 | Archive |
| Regional overlap | 1.386 | 1.724 | 1.783 | 22 / 21 | Archive |
| Regional overlap + Angular Reach | 1.384 | 1.764 | 1.787 | 22 / 21 | Previously declined |
| Joint advective settling | 1.706 | 2.180 | 1.900 | 0 / 8 | Archive |
| Joint settling + vent taper | 1.719 | 2.177 | 1.924 | 0 / 8 | Archive |
| Joint settling + taper + shared thinning | 1.737 | 2.214 | 1.927 | 0 / 8 | Archive |

### Why the tradeoffs differ

- **Sparse flank.** It preserves much of Wrapped's geometry and improves quadrant loss relative to the primary model. The distal penalty is 0.147 and 95% coverage falls from 88.1% to 84.2%. Three standard levels miss the vent, compared with full enclosure for the primary. It remains useful as a historical comparison of angular gaps.
- **Log-radius and directional.** The gains in two holdout designs for log-radius and in quadrant prediction for both coexist with repeated sharp bends and incompletely supported highs. The screening rule flags two log-radius surveys and three directional surveys. Inspect the separate Tajogaite 2 cm high, the waviness at Minoan and the sharp shoulders at Aniakchak. Tighter local interpolation can reduce measured misses while making the deposit outline less plausible.
- **Gaussian and regional overlap.** The broad Gaussian smooths over distal structure at St. Helens. Its regional term recovers the measured lobe but has five unsupported detached highs and fails the oscillation check at Mazama. Inspect the Aso-4 southern fan and Hudson northwest extension. Both configurations lose at least 0.20 in average distal log loss, even though both improve quadrant loss.
- **Joint settling.** The turning fit covers 29/30 measured beds of at least 1 cm beyond 200 km at St. Helens. Only 3/7 qualifying beds are covered in the distal holdout after both taper and shared thinning. These fits tighten the rear and preserve many supported contours, but every test has worse mean measured loss and 95% coverage. The shared term loses a withheld 1 cm hit at Hunga, where marine access limits the survey. The thin Hudson, Ilopango and Mazama turns, Enco's supported displaced 128 cm loop, and missing Mazama 1,024 cm level remain visible.
- **Preferred variants and controls.** Smooth narrow is close to the main model in shape and geographic score and gives a sensitivity check for the distal trend. The original Angular Reach and Wrapped references reproduce the published development comparisons. Wrapped covers 15 eruptions better in the distal test while its catalogue mean is worse and the Vesuvius 1631 southward reach remains unsupported. Both active variants still require review of thin extrapolation and volume tails.

These are development tests on familiar surveys. Lower forecast loss has equal standing with geological plausibility. A bend or coincident single station can prompt inspection. Scoring near the edge of a withheld region cannot establish that an empty marine or terrestrial direction was searched.

## Reproduce or retrieve an older result

Use the pinned edition for the retired code. Its benchmark command supports the formerly registered models on the same signed splits. The regional variants use the configurations and commits in [Regional overlap](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). Use a fresh output directory. The older 37-case sparse snapshot uses an earlier Tambora edition and precedes St. Vincent. The consolidated table uses both refits from the later 38-case edition.

The [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) shows current reconstructions. The [last combined catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions) preserves the earlier case pages. Its [comparison index](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/comparisons/README.md#catalogue-results) links the 38 wrapped volume estimates, survey extents and thin fallout analysis.

For an exact historical check, open a separate checkout at the [last combined edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6964d35c8ba4e8b76575727ebc828cd6692d620e). Use that edition’s test dependencies, commands and matching registry. The following commands belong to that checkout only.

```sh
python -m scripts.wrapped_archive --comparisons
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.field_validation --verify
python -m benchmarks.wrapped_angular.survey_extent --verify
python -m benchmarks.research_status --verify
```

Those checks compare the signed inputs, predictions and integrals against the original 38 packets and summaries. Keep the historical files in that checkout. The current atlas uses the [section workflow](section-evidence.md).
