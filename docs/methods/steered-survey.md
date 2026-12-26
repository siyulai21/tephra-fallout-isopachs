# Steered Phase Shapes for a single survey

**Development candidate.** This version fits one accepted thickness table without a target volume. [Regional Reach](regional-flanks.md) remains the publication method. The [joint solver](phase-transport.md) and its treatment of unassigned ash are unchanged.

## Fit and prediction

Use the [accepted observation policy](reported-minimum-fitting.md). Fit reported minima at threshold and retain the flags for scoring. Upper limits and ranges keep their likelihoods. No station, angle, volume or eruption identifier is supplied from another model.

- **Direction.** Keep the existing smooth radial windows, periodic angular basis, narrow transport correction and flank penalty. When the full steering step fails its peak or bend check, try half and quarter coefficients in order. Require the original shape tests, three extra levels within 0.35 log units of the peak, and lower robust training loss than the unsteered shape. Otherwise restore the original shape. Keep the existing St. Helens core test. Calibrate log amplitude and the two monotone slopes on the training survey.
- **Proximal amplitude.** Four distinct positive locations must fall within 15% of the median site radius. Apply a positive log correction with profile `1/(1+(r/s)^4)`, where `s` is the smaller of twice the fourth radius and that 15% limit. Estimate its magnitude by penalized regression of clipped residuals with equal weight per position. Use geometric midpoints only for the range residual in this step. The radial assumption can produce overly round inner contours.
- **Thin beds.** For log deficit `d` below the thinner of 0.1 cm and the minimum positive training threshold, restore `0.65 d²/(1+d)` log units, attenuated by `1/(1+(max(r-R,0)/(2R))²)`. The transform preserves ordering at fixed radius. Beyond twice the last site radius R, divide thickness by `1+((r-2R)/1000 km)^3`. This smooth continuation is an empirical assumption. It is especially uncertain for small surveys. Integrate the median over the complete equal-area Earth domain.
- **Prediction uncertainty.** A [Matérn reference](../../src/empirical_isopach/models/survey_uncertainty.py) uses log radius and chordal bearing, with uncertain intercept and slope. Fit it on training data by a Laplace approximation. About the SPS median use 0.9 times the reference second moment, including squared disagreement, capped at 25 log units squared. For a future reading add regularized residual variance and its stated measurement variance once. This changes interval widths without steering a contour. These marginal distributions cannot supply a joint volume interval.
- **Sparse complements.** If the training geometry cannot support a plume, report a radial forecast only. Use slope −1.35 on softened log radius, anchored by the median adjusted positive reading, plus one unit of extra log variance. Exclude these fits from plume interpretation. All 64 complete surveys supported a map.

The numerical strengths and continuation scale are development choices. They were examined on this catalogue. A blanket change to a decay length of one survey radius (capped at 1,000 km) reduced the number of exterior-majority fields from 37 to 22 but raised distal mean absolute log error from 0.839 to 1.130 on the 64-case common folds.

## Comparison with the publication proposal

[Fold results](../../comparisons/steered-survey.csv) match accepted input bytes and both ordered row lists. The first 63 cases compare [Regional Reach at 912b649b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/912b649b760d9f29d3045a90ea0bee73125154c6) with [the original SPS proposal at 4e4216f6](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4e4216f6000b1e4d5a506cd61c455f5d1b2aecb1). Macá MAC1 arrived later at `2b5c35a5`. Its five folds include a fresh fit of the proposal. Blank scores mean no eligible events or an unsupported proposal fold. MAE uses natural logs of measured thickness. Minimum, upper limit and range scores are separate event losses.

Measured negative log score, weighted by measured readings on the 503 shared folds of the original 63 cases. Lower is better.

| Holdout | Readings | Regional | Proposal | Revised | Revised 95% coverage | Proposal → revised MAE |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 3,473 | 1.364 | 2.116 | 1.355 | 96.0% | 0.900 → 0.872 |
| Outer quarter | 996 | 1.524 | 1.693 | 1.390 | 94.8% | 0.842 → 0.836 |
| Quadrant | 2,992 | 1.779 | 2.686 | 1.775 | 96.0% | 1.375 → 1.372 |

Geographic and quadrant differences from Regional are small. The main change from proposed SPS is uncertainty. On the 21 previously skipped folds, 456 of the 478 measurements are directional. The radial prediction improves their pooled score from 3.193 to 2.355, while the other 22 measurements score worse in both designs. Including all 529 folds gives 1.357, 1.398 and 1.852 against Regional's 1.367, 1.530 and 1.966 respectively.

**Keep the adverse evidence.** On the common folds distal upper-limit loss is 0.459 against Regional's 0.342. Santa María quadrant loss averages 4.75 against 3.18. On four new distal Macá measurements the revised score is 3.190 against 2.979. A 37° rotation of buffered quadrants gives MAE 1.338 against the proposal's 1.389 over 3,133 paired readings. Repeated use of these surveys makes this a sensitivity check. External validation remains open.

## Geological review

Across 64 surveys, check 0.1 and 0.25 cm and doublings from 0.5 cm to each peak. All 665 revised rings close around the vent. The [2% perimeter screen](../ADDING_METHOD.md#quantifying-contour-shape) found no inward 20° or outward 90° bends on either proposal-matched or refined grids. Regional had 35 and 9. At 5%, broad outward turns increased from 29 to 44, concentrated at Askja and Millennium. Inspect those shoulders and the wide thin fans at Spurr and Satsuma.

- Campanian predictions at the four nearest high minima rose from roughly 65–71 cm to 592–685 cm. The 2,000 cm minimum is still badly underestimated. Sparse rim readings do not resolve the full angular variability.
- At Millennium the thickest bearing at 350 km is 100°, turning to 91° by 1,100 km. This is a modest east-southeast to east turn. At St. Helens both SPS fits reach 467 km at 1 cm and have distal MAE 0.904.
- Aira and Millennium now close at 0.1 cm. Direct median volumes fall from 1,425 to 369 and 152 to 30 km³ respectively. Satsuma still gives 36.5 km³ directly and 5.6 km³ by supported segmented exponential. Taupō gives 89.6 and 20.1 km³. Neither law is ground truth.
- In the [frozen synthetic networks](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/known-inputs), mean median-map recovery of a 120 km³ diffuse deposit is 127.5 km³ with distant sampling and 45.6 km³ locally (proposal 78.4 km³ locally). Two multi-lobe networks recover only 0.24–0.29 intersection over union at 0.5 cm. Keep volume and extrapolation under review before promotion.

## Replay

From the repository root in a clean installation, use a fresh filename. The [benchmark](../../src/empirical_isopach/models/benchmark.py) prints equally weighted fold means followed by equal eruption weighting. For the table above, exclude Macá and radial-only folds, and weight by the measured count.

```python
from empirical_isopach.models import benchmark, steered_survey
print(benchmark.benchmark([steered_survey.candidate()], "survey-folds.csv", reference="eruptions"))
```

For a map, call [steered_survey.fit](../../src/empirical_isopach/models/steered_survey.py) on the audited fitting observations and vent latitude. Check `not field.sparse` before evaluating `field.median(xy)` in natural-log cm. Apply the same [geological review](../ADDING_METHOD.md) and [thickness–area screens](wrapped-volume.md) to each survey.
