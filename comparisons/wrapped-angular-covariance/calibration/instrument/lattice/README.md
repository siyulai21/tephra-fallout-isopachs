# Which footprint changes survive a new grid?

**At 1 cm, fitting the sensor ceiling as a lower bound reduced mean footprint overlap. At 32 cm it increased mean overlap.** Both directions held in every one of sixteen newly shifted grids and every prespecified pair of shifts. At 1 cm the sign for an individual artificial deposit and layout was much less reliable. Seven of the twelve comparisons took both signs across the eight pairs.

[Design](PLAN.md) · [Mean changes](tables/persistence.csv) · [Case weights and error costs](LOSS.md) · [Station distance](DISTANCE.md) · [Spatial penalties](SMOOTH.md) · [Individual signs](tables/sensitivity.csv) · [Quick check](REPLAY.md#a-short-independent-check) · [Reproduction](REPLAY.md) · [Earlier sensor experiment](../README.md)

## The comparison

The original artificial surveys measured four deposits using three layouts of 96 stations. When the noisy reading reaches 100 cm, the instrument saturates. The `capped` policy fits a point at 100 cm. The `censored` policy, called `event` in the [earlier comparison](../README.md), fits the information that the reading was at least 100 cm. An `inspected` comparison gives the model the complete noisy readings at those sites. All three retain upper limits below 0.2 cm. Locations and noise recur across shapes and the twelve cases receive equal weight.

The earlier comparison found smaller total-volume errors and mixed changes in footprint overlap. The **retrospective** question here is whether the spatial calculation itself changes the signs. Each of the 36 fitted laws first had to reproduce the original probe predictions. We changed the integration grids. The model, truth, surveys and fitted policies stayed fixed.

At a given level, compare the true footprint with the set where the fitted smooth median is at least that thick. **Overlap** is the area of their intersection divided by the area of their union. One is perfect agreement. Compute each grid's ratio, then average changes over consecutive shift pairs and cases. The following numbers subtract the capped score from the censored score.

| Level | Original mean over two grids | Eight shifts at 2,048 points | Eight shifts at 8,192 points | Cases with opposite signs across fresh pairs |
|---|---:|---:|---:|---:|
| 0.5 cm | −0.01827 | −0.01462 | −0.01304 | 7 |
| **1 cm** | **−0.01989** | **−0.01816** | **−0.01669** | **7** |
| 8 cm | −0.00434 | −0.00552 | −0.00752 | 3 |
| **32 cm** | **+0.08070** | **+0.08565** | **+0.08514** | **0** |

Both primary changes met the [predeclared rule](PLAN.md) for stability across pairs, including the numerical sensitivity. At 1 cm the pair means over the twelve cases ranged from −0.02055 to −0.01430 at 2,048 points and −0.01768 to −0.01588 at 8,192. At 32 cm the corresponding ranges were +0.08294 to +0.08931 and +0.08425 to +0.08634. The 8 cm result illustrates why it matters to specify the unit of comparison. Two individual shifts gave positive averages there, although all pair means were negative.

![Changes across the twelve cases. The 1 cm average falls by 1.82 and 1.67 percentage points, and the 32 cm average rises by 8.57 and 8.51. At the two grid sizes combined, seven cases show both signs at 1 cm and none do at 32 cm.](figure.png)

**Reading the [figure](../../../../../benchmarks/wrapped_angular/lattice/figure.py).** Bars span the smallest and largest pair means, with a separate horizontal scale for each level. Markers show the means at each grid size. The dark vertical lines mark zero. The bottom row averages equally over the twelve cases within each pair. Purple counts flag a change of direction across pairs.

## Why individual signs need care

At **1 cm**, the old two-grid mean was lower in nine cases. The fresh 2,048-point mean was lower in six, and the fresh 8,192-point mean was lower in seven. Five cases went against their original mean at one or both new resolutions. Four did so at both. For `single` 333667, the changes were −0.01053, +0.00944 and −0.00200 in order. It was the only case whose sign differed between the two fresh resolution means at this level. The original [five reversals](../README.md) concern a different question, comparing the two individual old grids.

Some losses outweigh several small gains. The 8,192-point means for `secondary` 191411 and `diffuse` 333667 changed by −0.08900 and −0.09978. The largest gain at that level was +0.01413. Every layout mean was lower. The shape means for `single` and `fork` were higher, while `secondary` and `diffuse` were lower.

At **32 cm**, the same eleven cases gained on every original and new grid. Only `single` 72437 lost. Its 8,192-point mean change was −0.04861. The largest gain was +0.32521 for `diffuse` 333667. Shape means ranged from +0.02719 to +0.22242.

The secondary comparison against complete high readings also varies by level. At 8,192 points the censored-minus-inspected averages at 0.5, 1, 8 and 32 cm were −0.00769, −0.00967, −0.00782 and +0.01053. At 1 cm eight individual cases had both signs across the fresh pairs. At 32 cm four did. See the [case means](tables/mean_changes.csv), [pair changes](tables/pair_changes.csv) and [matched shift records](tables/shift_changes.csv.gz).

## Where the footprints differ

A **miss** lies inside the true footprint only. A **false positive** lies inside the estimate only. Divide each area by the full union area for its own policy and grid. The two fractions sum to one minus overlap. Subtracting the censored fractions from the capped fractions gives contributions to the overlap change. Each contribution is weighted like the full score.

| Contribution at 8,192 points | 1 cm | 32 cm |
|---|---:|---:|
| Contribution from misses | −0.01314 | +0.10160 |
| Contribution from false positives | −0.00355 | −0.01646 |
| Total | −0.01669 | +0.08514 |

At 1 cm the mean estimated areas were almost equal, 134,720 km² capped and 134,736 km² censored. Both misses and false positives increased in average area. At 32 cm the mean area missed fell from 4,763 to 3,320 km², outweighing a rise in false positives from 1,033 to 1,266 km². Ratios use the separate unions before averaging, so dividing these mean areas does not reproduce the scores.

The [spatial breakdown](tables/cell_cohorts.csv) assigns −0.00637 of the 1 cm change to the 100–300 km ring and −0.01125 to the next ring out to the farthest station. The exterior contributed +0.00113. At 32 cm, 30–100 km contributed +0.04044 and 100–300 km contributed +0.04370. The 90° sector centred on the analytical reference direction contributed −0.01418 at 1 cm and +0.06630 at 32 cm. The radial and angular views each partition the same score. Do not add them together. The farthest sampled radii span 439–522 km in the equal-area chart. Interior gaps remain possible, and the reference direction need not follow every lobe.

## Limits

Averaging more shifted grids can expose instability in a thresholded map. It does not reveal an exact continuous overlap. The old and new designs changed both the spatial sequence and its radial allocation. The two new resolutions have different shifts. Range comparisons describe these particular evaluations. They carry no sampling confidence level or convergence guarantee.

These inputs and earlier results were known when the diagnostic was designed. The study describes the two implemented ways of fitting a known sensor ceiling. Both the observation model and the numerical components surviving screening can change. The results support keeping several footprint levels alongside the total volume and retaining individual grid scores when reporting comparisons. They provide no field evidence that an exposed part of a natural bed behaves like a calibrated sensor.
