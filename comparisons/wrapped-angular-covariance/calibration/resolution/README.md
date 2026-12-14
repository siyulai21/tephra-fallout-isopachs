# When numerical resolution changes a contour score

**A grid can estimate volume accurately and still miss much of a contour.** The original [synthetic challenge](../DESIGN.md) uses two independent 2,048-point Sobol grids for spatial scores. The largest relative error in their individual estimates of an analytic total is 0.58%. The same grids can underestimate the area inside a 32 cm contour by 21%. Averaging the two area estimates leaves a worst discrepancy of 14.7%.

## A comparison with a known answer

Take any true footprint and rotate it about the vent through 11.25°, half the model's bearing step. A clockwise shift and an anticlockwise shift must yield the same intersection over union (IoU). Rotating the clockwise intersection back to the original orientation gives exactly the anticlockwise intersection, and rotation preserves area. The two unions therefore have the same area as well.

![The 1 cm overlap with opposite rotations of the same synthetic field has a common reference of 0.718. Two fixed grids give 0.667 and 0.763.](rotation.png)

The example above has the largest 1 cm discrepancy among the twelve original shape–orientation combinations. The first grid gives 0.625 and 0.820, the second gives 0.708 and 0.706. The dots are numerical integration points in the symmetric difference. The score changes because a few heavily weighted points near an edge can change category.

| Contour | Largest area error after averaging two grids | Largest spurious difference between the two rotations | Average absolute difference over 12 combinations |
|---|---:|---:|---:|
| 0.5 cm | 2.3% | 0.081 | 0.025 |
| 1 cm | 3.8% | 0.097 | 0.025 |
| 8 cm | 2.8% | 0.088 | 0.034 |
| 32 cm | 14.7% | 0.120 | 0.044 |

The [resolution audit](../synthetic/resolution.csv) compares every grid with deterministic reference areas. The independent [reference calculation](../../../../benchmarks/wrapped_angular/calibration_resolution.py) uses the integer gamma survival function for the finite radius correction and linear thickness on a grid in bearing and log radius. It interpolates in squared radius between neighboring nodes, retaining all crossings along each bearing. This includes detached lobes. Doubling both dimensions from 768 to 1,536 changes reference areas by less than 0.020% and reference IoU by less than 0.00007. The fine rule recovers all analytic totals to within 0.002%.

These tests isolate numerical sensitivity in known shapes. They give no universal error bound for a comparison of fitted maps. Similar fitted fields can have strongly correlated integration errors. Keep the original spatial scores and their grid-to-grid discrepancies visible, and refine consequential overlaps independently. For the diffuse deposit, the true 0.5 cm footprint contains just **50.4%** of total volume. Even a perfect match to its outer edge would say little about fallout below that threshold.

## A better rule for future contour tests

We fixed the [integration comparison](PLAN.md) at [revision c242d523](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c242d5232fabab13977a7a2459eb47a6728e369f) after finding the original discrepancy. Then we compared ten point and radius combinations at two budgets on the four development shapes. The [development decision](selection.json) was committed at [revision eca8d8e1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/eca8d8e1acb909eed08069bb5145b5ee309c33cd) before testing three offset circular Gaussians. The transfer tests reuse the same orientations and grid seeds with the new shapes. Their exact contour intersections are circular lenses.

The selected rule at both budgets was a **randomly shifted rank-one lattice** with an equal mixture of logarithmic and rational radial distributions. Use the [generator](../../../../benchmarks/wrapped_angular/calibration_quadrature.py) with `grid(n, "lattice-mixture", seed)` for each independent shift. It returns equal-area radii, bearings in radians and weights in km². Both the incumbent and the selected rules cover the entire authalic disk.

| Points per grid | Shapes | Original IoU RMSE | Selected IoU RMSE | Relative reduction | Original → selected relative area RMSE |
|---:|---|---:|---:|---:|---:|
| 2,048 | Four development shapes | 0.02519 | 0.01607 | 36% | 2.80% → 1.66% |
| 2,048 | Three transfer scales | 0.05538 | 0.04248 | 23% | 7.43% → 6.04% |
| 8,192 | Four development shapes | 0.00889 | 0.00519 | 42% | 0.93% → 0.63% |
| 8,192 | Three transfer scales | 0.01931 | 0.01203 | 38% | 2.36% → 1.98% |

Root mean squared error (RMSE) is computed after averaging each pair of grids, giving equal weight to shapes, orientations, levels and rotation signs. Both budgets passed every [transfer criterion](assessment.json). Individual checks expose tradeoffs.

- At the 200 km Gaussian scale, 2,048-point IoU RMSE barely changes, from 0.04915 to 0.04909. At 8,192 points, IoU improves but relative area RMSE rises from 1.94% to 2.39%.
- The largest error in the integral of unit area over Earth at the lower budget rises from 0.016% to 0.66%. Both are inside the 1% development threshold. The threshold applies to this numerical comparison only.
- The greatest absolute IoU error on the transfer cases is still 0.163 at 2,048 points per grid and 0.058 at 8,192. Finer evaluation remains important for individual cases.

Prefer the selected rule for subsequent overlap studies at these budgets, with independent shifts and resolution checks. The benchmark does not establish the same accuracy at arbitrary point counts, for more complex contours or for posterior volume integration. This work leaves the registered prospective scores and production volume rules unchanged.

## Verification and replay

[Development results](development.csv) · [Transfer results](transfer.csv) · [Development errors](development.npz) · [Transfer errors](transfer.npz)

The compressed arrays record each grid's signed errors in order of method and budget, orientation, replicate grid, shape, contour level and metric. Metrics are relative area error, clockwise IoU error, anticlockwise IoU error and relative total-volume error. Total-volume error is repeated across levels. The two IoU errors are absolute-scale differences from the reference. The files also contain unit Earth-area errors, seed pairs, orientations, contour levels and axis labels. Each decision records the digest of the underlying errors.

From the repository root in the [tested environment](../../../../requirements-tested.txt), the following commands check the original resolution audit and replay both numerical decisions. The last command regenerates all alternative integration results from scratch and compares them to the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.wrapped_angular.calibration_resolution --verify
python -m benchmarks.wrapped_angular.calibration_quadrature verify
python -m benchmarks.wrapped_angular.calibration_quadrature recalculate
```

To reproduce the staged comparison in a fresh directory, run the two steps in order. The transfer step verifies the development selection before computing any transfer scores. The [illustration](../../../../benchmarks/wrapped_angular/calibration_resolution_plot.py) uses the original frozen probe arrays.

```sh
out=results/calibration/new-quadrature
python -m benchmarks.wrapped_angular.calibration_quadrature development --output "$out"
python -m benchmarks.wrapped_angular.calibration_quadrature transfer --output "$out"
python -m benchmarks.wrapped_angular.calibration_resolution_plot --output "$out/rotation.png"
```
