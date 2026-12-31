# Validation

For the primary [section fits](methods/section-evidence.md#development-comparison), compare matched absolute log distances by evidence type. Check the eligible and scored counts in each design. A satisfied minimum has zero distance in testing even though its training likelihood varies continuously. The [joint scores](../comparisons/joint-scores.csv) cover the additive maps and named packages.

## Signed source surveys

For survey [Steered Phase Shapes](methods/steered-single-field.md), start with the [matching holdouts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/steered-survey.csv) and the [mapped and extrapolated volumes](../comparisons/principal-volumes.csv). Use `python -m scripts.publish_catalogue --verify` to check the primary fits, exact split membership, separate event scores, map reviews and volumes. Run `python -m scripts.build_catalogue --verify` for the web export. Compare transport trend to smooth narrow with the same row IDs, masks and holdout weights. Both sets of surveys informed development. The [shape checks](ADDING_METHOD.md#quantifying-contour-shape) locate features for judgment at all three map scales.

## Archived controls

Follow the [archive replay procedure](methods/model-retirement.md#reproduce-or-retrieve-an-older-result) before running historical checks. The local direction review also tests removal of entire proximal sectors. The contour diagnostics report geometric support alongside held-out predictive performance. [Published validation results](../comparisons/README.md)

For geographic coverage, state both the eligible observations and the averaging rule. [Block counts and pooled results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/coverage.md) distinguish a mean across populated blocks from a fraction of all records. A block with no eligible observations has no coverage statistic.

Check what was known at the prediction site. Grouping observations by similarity of reported thickness can make the split itself depend on the value being predicted. At Calbuco, a twofold change at one withheld station can force an exchange of two other stations between subsets. This is a property of the published third-party selection rule. In our own surveys check the masks, the buffer support criteria, grouping of related observations and fitted observation errors separately. [Method review](ADDING_METHOD.md)

Inspect how contours turn and open through the proximal, intermediate and full-deposit windows. Trace each anomaly to observations, assumptions or rendering. [Reassess inherited flags](ADDING_METHOD.md#resolve-each-flagged-contour) alongside new ones. A plausible-looking contour can still miss an archive or a geographic block. Preserve measured bounds and failed numerical checks. Where a significant feature is controlled by a single site, compare the original fit with deletion and geologically defensible alternatives. [User-facing output](OUTPUTS.md) · [Visual and geological review](ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

Known-volume simulations test the sensitivity of whole-Earth volume to sampling gaps, including diffuse distal tails and missing fans. They complement held-out observations, which constrain prediction over surveyed conditions.

In the 252-fit prospective comparison, average overlap at 1 cm improved under a reporting ceiling even as all 36 corresponding map volumes became less accurate. Evaluate the spatial footprint, volume and uncertainty separately.

[Single-field Steered Phase Shapes](methods/steered-survey.md) compares the proposed and revised forecasts on the registered survey folds, including sparse training sets and known-volume failures.
