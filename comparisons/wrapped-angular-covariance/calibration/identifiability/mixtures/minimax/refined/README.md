# A finite rate grid can miss a sign change

Both [interrupted searches](../README.md#arithmetic-evidence-and-incomplete-searches) failed at the first proposal. The reason was reproducible. **A candidate inequality can hold at all 257 tested inverse lengths and fail so badly between two neighbors that its sign is wrong.** Positive scaling alone cannot repair that failure.

The [supplementary protocol](../REFINE.md) was fixed after the initial failures and before these re-solves. It keeps all original records and the original solver. The two affected cases both have six complete circles, a 0.5% relative tolerance and a thinning class admitting a uniform component. All settings and the 40-round limit were preserved.

## What failed

The upper estimator in [the complete-ring problem](../../MINIMAX.md#a-sharp-worst-case-ratio) needs $G(\beta)\ge1$ for every allowed inverse length. In both re-solves the first proposal has $G>0.9999999983$ at every grid node. At the off-grid rate $0.034375738779866855$ km$^{-1}$, its verified **upper** value is below $-0.1051$. It is possible to multiply the coefficients by an exact positive factor to meet the sampled constraint everywhere on the grid, increasing the companion upper constant as needed. No such factor can meet the continuous constraint.

![The scaled grid proposal lies above the required level at the two neighboring nodes, but dips below zero between them. The refined majorant remains above one.](between.png)

The plot shows the relative-only case. See [the two sign checks](adverse.csv) for exact scaling factors, grid limits, adverse rates and signed upper bounds. Each statement concerns the precise decimal coefficient and interior rate strings of the repeated calculation, with exact rational support endpoints. The initial run retained the error message and empty history. It did not preserve the proposal before raising the error. Reproducing the stopping condition cannot establish the bit identity of those absent original coefficients.

## What refinement recovered

The modified [search](../../../../../../../benchmarks/wrapped_angular/calibration_ring_search.py) records all rate proposals, tests the feasible mixtures and inserts points of violation even when division by the sampled minimum would be invalid. Both cases reached the target in three linear-program rounds. The first two rounds added seven and then two rates in each case. No new points were requested on round three. A positive sign in the search is still insufficient for a continuous guarantee. The [offline checks](../../../../../../../benchmarks/wrapped_angular/calibration_minimax_refine.py) verify the final inequalities over the complete rate interval.

| Absolute tolerance per ring | Worst volume ratio | Best worst-case error factor |
|---|---:|---:|
| 0 cm | 1,807.539–1,807.547 | 42.51516–42.51526 |
| 0.005 cm | 1,812.227–1,812.236 | 42.57026–42.57036 |

Each interval is rounded outward. The volume ratio is between two compatible laws. Its square root gives the minimax error factor. Both ratios have relative numerical bracket widths below $4.2\times10^{-6}$. The two repeat searches and first checks used 1.60 CPU seconds combined. These are idealized full-circle means with a known minimum bulk volume of 25 km³. They impose no probability on rates or errors.

All [49 nesting comparisons](nested.csv) depending on these supplements are now strictly separated in the required direction. The combined record gives 814 strict separations and six overlaps out of 820 comparisons. The [initial inventory](../conditions.csv) still records the two interruptions. The supplemented estimators are provided only in this directory.

## Replay

[Conditions](conditions.csv) · [Rules and shared reports](estimators.csv) · [Full search traces](certificates.zip) · [Digests](receipt.json)

Use the same environment as in [the primary replay](../README.md#reproduce). From the repository root the first line verifies the fixed inputs and repeats the rational checks without an optimizer. The remaining commands rerun the selected cases and reconstruct the supplemental tables in scratch. The re-solve checks that the recorded software versions agree.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_minimax_refine --verify
run="$PWD/results/calibration/repeat-refine"
python -m benchmarks.wrapped_angular.calibration_minimax_refine --work "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_minimax_refine \
  --bundle "$run/records" --output "$run/release"
python -S -m benchmarks.wrapped_angular.calibration_minimax_refine --verify --output "$run/release"
python -m benchmarks.wrapped_angular.calibration_minimax_adverse --output "$run/release"
~~~
