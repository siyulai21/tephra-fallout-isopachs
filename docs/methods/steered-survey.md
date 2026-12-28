# Steered Phase Shapes for a single survey

This is the source survey model and the initial template for [section SPS](section-evidence.md). It fits one accepted thickness table without a target volume. The development comparisons below retain [Regional Reach](regional-flanks.md) as the previous edition. The [joint solver](phase-transport.md) and its treatment of unassigned ash are unchanged.

## Fit and prediction

Use the [accepted observation policy](reported-minimum-fitting.md). At this stage fit reported minima at threshold and retain their flags. The signed survey stops with that convention. The primary single and joint fits subsequently use the reported lower bound through an exceedance probability. Upper limits and ranges keep their likelihoods. No station, angle, volume or eruption identifier is supplied from another model.

- **Direction.** Keep the existing smooth radial windows, periodic angular basis, narrow transport correction and flank penalty. When the full steering step fails its peak or bend check, try half and quarter coefficients in order. Require the original shape tests, three extra levels within 0.35 log units of the peak, and lower robust training loss than the unsteered shape. Otherwise restore the original shape. Keep the existing St. Helens core test. Calibrate log amplitude and the two monotone slopes on the training survey.
- **Thinning.** Use one smooth radial function for all distances and all training sets that support a map. Let $z$ be the log thickness above after steering and calibration, $p$ the training median of uncensored log readings, and $r_*$ the median equal-area radius of distinct positions. Fit

  $$\log T = p+\gamma(z-p)+\sum_j w_j [K(r/s_j)-K(r_*/s_j)],\qquad K(x)=(1+x^4)^{-1}.$$

  The 25 scales double from the Earth projection radius divided by $2^{24}$ to that radius. At fixed radius, $\gamma\ge0.2$ preserves the ordering of bearings. With $w_j\ge0$, the radial term cannot reverse a decrease along a ray. The radial adjustment vanishes when all weights are zero. The anchor separates the radial adjustment from an overall intercept. It preserves $z=p$ at the anchor radius. It does not freeze any particular contour.

  Minimize negative log likelihood with unit total weight per position, plus $[(\gamma-1)^2/0.2^2+\sum_j w_j^2]/2$ and $0.25\log V$. Here $V$ is the approximate integral of the median over Earth, using 97 annuli and 144 bearings. The log integral is a log-sum-exp of affine functions. With the steered profile fixed the objective is strictly convex. This weak penalty discourages extensive deposits without prescribing a reference volume. Evaluate final volumes on separate, refined polar grids.
- **Prediction uncertainty.** A [Matérn reference](../../src/empirical_isopach/models/survey_uncertainty.py) uses log radius and chordal bearing, with uncertain intercept and slope. Fit it on training data by a Laplace approximation. About the SPS median use 0.9 times the reference second moment, including squared disagreement, capped at 25 log units squared. For a future reading add regularized residual variance and its stated measurement variance once. This changes interval widths without steering a contour. These marginal distributions cannot supply a joint volume interval.
- **Sparse complements.** If the training geometry cannot support a plume, report a radial forecast only. Use slope −1.35 on softened log radius, anchored by the median adjusted positive reading, plus one unit of extra log variance. Exclude these fits from plume interpretation. All 64 complete surveys supported a map.

### Why a single curve?

The [first prototype](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c55bb1b120c9c5554cb17ac0d48709b73c71a9a9) activated an inner adjustment at four sites. Removing any one of the four closest Campanian positions dropped the fitted thickness at the 2,000 cm minimum from 663 to 86.7–91.5 cm. The new curve removes that switch, the thin-bed adjustment and the cutoff tied to the last site. The same omissions now give 561–756 cm around a fit of 729 cm. Removing all four gives 96 cm. This tests continuity under a change of sampling, without treating a lower bound as a measured truth.

The steering screen and narrow-core eligibility in the underlying shape can still switch. The regularization strengths are exploratory choices. Replacing volume in the penalty with its first or second radial moment reduced the number of fields with most mass outside the last site from 37 to 32 or 31. Distal mean absolute log error rose from 0.834 to 0.844 or 0.852. Neither variant resolved the large extrapolations at Taupō.

## Comparison with the publication proposal

[Fold results](../../comparisons/steered-survey.csv) match accepted input bytes and both ordered row lists. The first 63 cases compare [Regional Reach at 912b649b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/912b649b760d9f29d3045a90ea0bee73125154c6) with [the original SPS proposal at 4e4216f6](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4e4216f6000b1e4d5a506cd61c455f5d1b2aecb1). Macá MAC1 arrived later at `2b5c35a5`. Its five folds include a fresh fit of the proposal. Blank scores mean no eligible events or an unsupported proposal fold. MAE uses natural logs of measured thickness. Minimum, upper limit and range scores are separate event losses.

Measured negative log score, weighted by measured readings on the 503 shared folds of the original 63 cases. Lower is better.

| Holdout | Readings | Regional | Proposal | Revised | Revised 95% coverage | Proposal → revised MAE |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 3,473 | 1.364 | 2.116 | 1.346 | 95.8% | 0.900 → 0.867 |
| Outer quarter | 996 | 1.524 | 1.693 | 1.385 | 94.8% | 0.842 → 0.834 |
| Quadrant | 2,992 | 1.779 | 2.686 | 1.774 | 95.9% | 1.375 → 1.346 |

The largest score gain comes from uncertainty. For instance, moving the original distal forecast to the new median gives 1.675. Putting the revised variance around the original median gives 1.396. Resampling whole eruptions 10,000 times gives a descriptive 95% range of −0.242 to −0.047 for revised minus Regional distal score. The geographic and quadrant ranges include zero. Giving each eruption equal weight worsens distal absolute log error from 0.868 to 0.887 versus the proposal.

On the 21 previously skipped folds, 456 of 478 measurements are directional. Radial forecasts improve their pooled loss from Regional’s 3.193 to 2.355. The other 22 measurements score worse in both designs. Including all 529 folds gives 1.348, 1.393 and 1.851 against Regional’s 1.367, 1.530 and 1.966 respectively.

**Keep the adverse evidence.** On common folds distal upper-limit loss is 0.458 against Regional’s 0.342. Santa María quadrant loss weighted by measured readings is 7.09 against 3.51. On four new distal Macá measurements the revision scores 3.167 against 2.979. Rotating buffered quadrants by 37° gives MAE 1.388 against the proposal’s 1.389 over 3,133 paired readings. Repeated use of these surveys makes this a sensitivity check. External validation remains open.

### Additional survey after model development

Okmok II entered the catalogue in [#395](https://github.com/siyulai21/tephra-fallout-isopachs/pull/395). The final nine rows replay the original proposal and revised SPS on the same observations and buffered partitions as Regional Reach. The 529-fold summary above predates this addition. No coefficients or screening rules changed for Okmok.

Geographic loss on three measured beds drops from Regional’s 2.356 to 2.161. For 23 minima the corresponding exceedance loss drops from 0.972 to 0.839. Both comparisons reverse for withheld quadrants (3.048 to 3.453 and 1.053 to 1.089). Only one of three quadrant measurements falls in the nominal 95% interval. The sole distal measurement scores 2.051 against 1.975. The distal split repeats geographic block 3 and provides no additional independent test. The near-vent loops are smooth but the offshore northwest and southeast closures remain weakly constrained.

## Geological review

Across 64 surveys, check 0.1 and 0.25 cm and doublings from 0.5 cm to each peak. All 702 revised rings close around the vent. The [2% perimeter screen](../ADDING_METHOD.md#quantifying-contour-shape) found no inward 20° or outward 90° bends on either proposal-matched or refined grids. Regional had 35 and 9. At 5%, outward turns increased from 29 in original SPS to 42, including 14 at Askja, 11 at St. Helens and 8 at Millennium. Tajogaite’s 0.5 cm contour has a broad inward turn. These are prompts for visual inspection.

- Campanian predictions at the four nearest high minima rose from roughly 64–71 cm to 653–920 cm. The inner contours remain round. The model still misses the high eastern minimum.
- At Millennium the thickest bearing turns from 100° at 350 km to 91° at 1,100 km. This is a modest east-southeast to east turn. Omitting the data beyond 900 km gives 105° to 104°. At St. Helens the 1 cm reach changes from 466.8 to 466.3 km and distal MAE from 0.904 to 0.884. Distal log score worsens from 1.581 to 1.825.
- Aira and Millennium now close at 0.1 cm. Direct median volumes fall from 1,425 to 354 and 152 to 32 km³ respectively. At Spurr, inspect the broad thin northern fan. At Satsuma direct volume is 50.0 km³ against 5.4 by supported segmented exponential. At Taupō it is 298.2 against 19.3 km³. Neither law is ground truth. In 37 surveys most integrated volume lies farther than the last record.
- In the [frozen synthetic networks](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/known-inputs), mean median-map recovery of a 120 km³ diffuse deposit is 125.7 km³ with distant sampling and 71.0 km³ locally (proposal 78.4 km³ locally). Two multi-lobe networks recover only 0.22–0.29 intersection over union at 0.5 cm. Defer publication pending stronger evidence about reach and volume.

### Sensitivity to one missing position

From each survey remove one position at a time, including all collocated records. Select the nearest and farthest and each intervening decile by radial rank, plus the thickest and thinnest uncensored records. Deduplicate positions. Of 788 deletions, eight at Cape Tripiti leave only a radial forecast. On a common 193 × 360 grid, the larger divided by smaller median-map volume has median 1.010 and 95th percentile 1.340. Seven changes exceed a factor of two. None coincide with a steering or narrow-core switch.

Recheck those seven on a 385 × 720 grid. At Kolumbo, omitting row 3 increases the estimate from 4.00 to 29.93 km³. Replacing only the fitted thinning function and contrast gives 18.00, replacing only the profile and pivot gives 5.76. At Vourvoulos, the profile alone accounts for nearly the whole change. These are sensitivity experiments. They provide no reason to delete a reading.

A bounded contrast using a hyperbolic tangent scaled to the training root mean square deviation from the pivot reduced the Kolumbo change to 1.23-fold but raised quadrant MAE from 1.346 to 1.390. It also worsened the Tambora deletion and left 37 fields dominated by extrapolation. Decline that revision. For a new survey, check the volume response separately from point prediction and local curvature before interpreting the deposit.

## Replay

From the repository root in a clean installation, use a fresh filename. The [benchmark](../../src/empirical_isopach/models/benchmark.py) prints equally weighted fold means followed by equal eruption weighting. For the table above, exclude Macá and radial-only folds, and weight by the measured count.

```python
from empirical_isopach.models import benchmark, steered_survey
print(benchmark.benchmark([steered_survey.candidate()], "survey-folds.csv", reference="eruptions"))
```

For a map, call [steered_survey.fit](../../src/empirical_isopach/models/steered_survey.py) on the audited fitting observations and vent latitude. Check `not field.sparse` before evaluating `field.median(xy)` in natural-log cm. Apply the same [geological review](../ADDING_METHOD.md) and [terminal support rules](steered-single-field.md#anchored-segmented-exponential) to each survey.
