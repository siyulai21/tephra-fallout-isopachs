# What the geographic holdouts test

Only **267 of 2,622 held-out measurements** in the four geographic blocks lie farther from the vent than every site in their own training set. A geographic block can test interpolation across a substantial gap between observations. A holdout of the outer quarter by radius tests a different question. These tests can give sharply different results for a single eruption.

This audit uses the [fixed 29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). All catalogue comparisons use the original archived forecasts and split memberships. Four additional Hudson experiments withhold physical clusters or a field campaign. They are reported separately below.

The [source and direction ledger](../lineage/) verifies all 29 forecast and split files against the historical reports. Their engine hashes cover seven source rosters. A reader using that archive revision's software would reproduce the recorded engine hash for Hudson alone. All 245 training subsets have the expected directional activation.

## The same 696 measured beds

The outer holdouts contain 939 observations, including 696 measurements. For each of the 696, take its original geographic and outer-distance forecasts. Ignore minima, upper limits and intervals for this paired comparison. First compare means within each populated geographic block, giving those blocks equal weight in each eruption. Then repeat with equal weight per measurement in that eruption. Both summaries weight all 29 eruptions equally.

| Quantity | Geographic, equal blocks | Outer, equal blocks | Geographic, equal sites | Outer, equal sites |
|---|---:|---:|---:|---:|
| Mean negative log predictive density of log thickness | 1.580 | 1.569 | 1.612 | 1.621 |
| Coverage of central 50% intervals | 49.1% | 46.8% | 47.6% | 46.7% |
| Coverage of central 95% intervals | 89.8% | 88.0% | 88.5% | 86.3% |
| Mean distance to nearest training site | 179.2 km | 156.8 km | 204.7 km | 182.1 km |

**The change in average log score depends on weighting.** With equal block weights the outer-minus-geographic change is −0.0118 and omitting any one eruption gives a range from −0.0674 to +0.0372. With equal site weights it is +0.0091. Thirteen eruptions have at least one geographic block with just one matched measurement. The corresponding coverage change is negative with either weighting, by 1.7 or 2.3 percentage points respectively. These are descriptive differences among dependent folds on a selected collection of eruptions.

The change in log score is +1.545 at Pinatubo Layer C and −1.385 at the Campanian Ignimbrite under equal block weights. The nearest training point is farther away on average in six eruptions, closer in twenty and equally far in three. At Fuji Hōei, Sakurajima An-ei and Sakurajima Bunmei the outer holdout repeats geographic block 3 exactly. The complete [paired scores](outer-pairs.csv) include both weightings, counts and the input, split and forecast checksums. Columns starting with `site_` use equal site weights.

![Log-score changes vary widely by eruption and by weighting. Outer training sites are often nearer than geographic training sites.](outer-pairs.png)

## Separation and duplication checks

The [fold inventory](folds.csv) covers all 245 populated splits. Every test row matched the saved predictions and was absent from its training list. The prediction and partition files matched the signed inputs and packets. Reconstructing each partition reproduced the training row list, including the explicitly linked B-Tm sites. The smallest projected train–test separation exceeded the archived buffer in every fold. An independent WGS84 geodesic calculation found no test site closer than its nominal buffer either. This establishes separation under the stated rule. Repeated descriptions with different positions, shared preservation histories and preferential sampling can still induce dependence.

| Design | Populated splits | Held-out rows | Beyond all training radii | Within 3 km of training | Within 30 km of training |
|---|---:|---:|---:|---:|---:|
| Geographic | 116 | 3,718 | 377 | 387 | 2,203 |
| Outer distance | 29 | 939 | 939 | 62 | 365 |
| Quadrants | 100 | 3,595 | 647 | 154 | 1,884 |

Distances and radii here are WGS84 geodesics. The 3 and 30 km summaries use the two shorter candidate bed-correlation lengths in the [model](../../../../src/empirical_isopach/models/wrapped_angular/regional.py). They describe proximity. A small distance alone does not identify a duplicate. All cases used their full proposed buffer. Cordón Caulle's southeast quadrant leaves only five stations to predict 71 held-out readings. This is the one populated split below the geographic design's six-point inner-training feasibility rule. Quadrant forecasts use no such minimum. At Hudson, removing the occupied quadrant leaves no training observations.

## Hudson and the effect of clusters

The [Hudson field audit](../../../../data/audits/hudson-1991/README.md) distinguishes 96 stations measured in 2020 from 27 other localities. The campaign contains 42 northern and 54 southern sites in two tight clusters. The observations are distinct field sections. Their density makes the median nearest-site buffer only **15.2 m**. The nearest train–test pair lies 25.7 m apart in the geographic design and 20.5 m apart in the outer design. In the latter, 25 of the 31 test sites have a training neighbour within 3 km.

The archived geographic forecasts cover **89/96** campaign measurements in their nominal 95% intervals and **19/26** other measured beds. The pooled coverage of 108/122 (88.5%) depends strongly on the relative numbers of local and regional observations. The remaining observation at Perito Moreno is an interval and enters training wherever retained.

We additionally refit local-direction on the complement of each listed group, keeping the training likelihood and coordinates unchanged and recomputing all training-dependent geometry. Each group is scored against the same measured sites under both designs, with equal weight per site.

| Held out together | Train | Measured test | Geographic → group log loss | Geographic → group mean absolute log median error | Geographic → group 95% coverage |
|---|---:|---:|---:|---:|---:|
| Northern cluster | 81 | 42 | 0.564 → 0.639 | 0.336 → 0.368 | 92.9% → 97.6% |
| Southern cluster | 69 | 54 | 0.547 → 0.523 | 0.321 → 0.327 | 92.6% → 96.3% |
| Entire 2020 campaign | 27 | 96 | 0.554 → 0.708 | 0.327 → 0.327 | 92.7% → 100% |
| Remaining regional sites | 96 | 26 | 1.894 → 1.587 | 1.226 → 1.027 | 73.1% → 88.5% |

Leaving out the 2020 campaign hardly changes median accuracy on those sites. Its log score worsens as coverage rises. The reverse test, training on only the two clusters, gives a lower log loss at the regional sites, with substantial absolute log errors remaining. The overlapping tests also change training size and field context. They cannot isolate the effect of correlation alone. For similarly concentrated surveys, report results by physical group alongside the standard blocks and compare them on the same observations before using the score to judge distant extrapolation.

[Group predictions](hudson-groups.csv) · [Numerical checks and score summaries](hudson-checks.json). All four regional inference checks passed. The case's observations, principal fit, public holdout assignments and volumes remain unchanged by this study.

## Reproduce

Use a checkout with the referenced history and the project's Python environment. Run the [partition audit](../../../../benchmarks/wrapped_angular/calibration_blocks.py), [group refits](../../../../benchmarks/wrapped_angular/calibration_hudson.py) and [comparison figure](../../../../benchmarks/wrapped_angular/calibration_plot.py) from the repository root. Use a fresh folder inside `results/`. The archived Python source on the import path supplies the model used for the group refits.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$PWD"
ref="$root/results/calibration/reference"
out="$root/results/calibration/field"
mkdir -p "$ref"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- 'src/*.py' data/datasets.json \
  'data/inputs/*.csv' 'eruptions/*/results/wrapped-angular-covariance/report.json' \
  'eruptions/*/results/wrapped-angular-covariance/partitions.json' \
  'eruptions/*/results/wrapped-angular-covariance/heldout.csv.gz' | tar -xf - -C "$ref"
(
  cd "$ref" || exit 1
  export PYTHONPATH="$ref:$root"
  python -m benchmarks.wrapped_angular.calibration_blocks --root "$ref" --output "$out"
  python -m benchmarks.wrapped_angular.calibration_hudson --root "$ref" --output "$out"
  python -m benchmarks.wrapped_angular.calibration_plot "$out"
)
```
