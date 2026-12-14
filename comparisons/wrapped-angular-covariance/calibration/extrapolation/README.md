# Geographic prediction at the edge of the survey

**Beyond every training radius, 55 measurements exceeded the upper limit of a nominal 95% predictive interval. Four fell below its lower limit.** The failure is strongly asymmetric in this sample. Three surveys account for 40 of the 55 high-side misses.

These are forecasts of **preserved bed thickness** at measured sites. The intervals include bed variability. Formal ceilings, intervals and reported minima remain in training according to the fitted observation model. They are excluded from these measurement scores. The [plan](PLAN.md) records the results available before this exploratory follow-up.

![Interval misses by position relative to the training survey, followed by geometric mean bed prediction ratios and tail counts by eruption.](forecasts.png)

## Which observations test extrapolation?

For each archived geographic fold, form the convex hull of all training sites in the same vent-centred Lambert azimuthal equal-area plane used for the maps. Compare the test site's WGS84 geodesic distance from the vent with the largest training distance. Exclude all buffered-out sites from the training geometry. The boundaries are independent of the values being predicted.

| Position of a test measurement | Sites | Folds | Eruptions | Mean log loss | Mean absolute log error | 50% coverage | 95% coverage | Below | Above |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| In or on the hull | 1,299 | 80 | 29 | 1.10 | 0.57 | 54.3% | 93.8% | 54 | 27 |
| Outside the hull, within maximum radius | 1,056 | 91 | 29 | 1.58 | 0.94 | 45.1% | 89.1% | 34 | 81 |
| Beyond maximum radius | 267 | 27 | 27 | 2.04 | 1.50 | 40.8% | 77.9% | 4 | 55 |

The table gives each measured bed one vote. The mean log loss is the negative log predictive density for log thickness. The signed log error is the natural logarithm of the predictive bed median divided by the observed thickness. A negative value means the forecast median is too thin. “Below” and “above” compare the observed thickness to each limit. For every measurement, replacing the geodesic radius with projected radius leaves the class unchanged.

Averaging populated blocks within eruptions and giving eruptions equal weight produces 95% coverage of 91.8%, 90.1% and 79.6% respectively. Two cases, Hudson and Ilopango, have no measurement beyond the maximum training radius in these folds. The [site table](sites.csv) identifies records by eruption, original CSV row and fold. See the [two sets of weights](coverage.csv) and [fixed edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). The same site can move to a different class if the training set changes.

## How concentrated are the misses?

* The Campanian Ignimbrite contributes 20 of the 55 misses above the interval, Mount St. Helens 12 and Cordón Caulle 8. Removing those three **after inspecting the results** leaves 15 high and three low misses among 192 distant measurements. Coverage rises to 90.6%. Reworking and aggregation of different fall phases complicate interpretation at Campanian sites. Some of the St. Helens depths are loading equivalents.
* The mean signed log ratio beyond the training radius is negative in 19 of 27 eruptions. Averaging within each of the [19 represented shared-location groups](../overlap/README.md) first, then weighting those groups equally, gives −0.87. Removing any one group gives −1.01 to −0.68. This cannot establish a universal multiplicative correction. Several eruptions have just one test site at that distance.
* Compare the two outside-hull classes on the **23 folds with both classes present**, so the training set is identical. Going beyond all training radii increases mean log loss by 0.75 and reduces 95% coverage by 14.8 percentage points, weighting eruptions equally. After weighting the 18 represented location groups equally and deleting each group in turn, the coverage reduction ranges from 11.1 to 15.0 points. In contrast, the inside-hull versus beyond-radius coverage change can cross zero after one group deletion. That comparison has just ten common folds. [All common-fold results](changes.csv)

The [paired outer-distance audit](../field/README.md) changes the training survey at fixed test sites. This analysis compares locations within a given training survey. Neither comparison identifies a causal effect of distance. Sampling effort, preservation, thick-bed selection, eruptive phase, source-direction coverage and measurement methods can differ systematically. These tests warrant a dedicated check of distal forecasts for any proposed model change. They cannot turn a modeled [volume outside the survey hull](../../../survey-extent.md) into a measured volume error.

A [follow-up on the same geographic folds](../distal/) measures signed high and low misses after omitting each named source group and allowing hidden values consistent with the bounded reports. Near matched radial bands retain an excess of high misses in the measurement-only comparison. The available angular matches are much sparser.

## Reproduce

Prepare the historical archive with the [field audit commands](../field/README.md). From the repository root, with the same shell variables, run

```sh
destination="$root/results/calibration/extrapolation"
python -m benchmarks.wrapped_angular.calibration_extrapolation --root "$ref" --output "$destination"
python -m benchmarks.wrapped_angular.calibration_extrapolation_plot "$destination"
python -m pytest -q tests/test_calibration_extrapolation.py
```

The [calculation](../../../../benchmarks/wrapped_angular/calibration_extrapolation.py) checks all 29 input, partition and forecast hashes, reproduces every geographic fold's measured and beyond-radius counts, and recomputes both weightings of loss and coverage at the same 696 outer measurements without the original data-frame joins. The [figure](../../../../benchmarks/wrapped_angular/calibration_extrapolation_plot.py) uses only the site table. To check the post hoc exclusions, remove the three named eruptions from rows with `stratum=radial` and sum the tail indicators and site counts. All historical packet predictions and published volumes are unchanged.
