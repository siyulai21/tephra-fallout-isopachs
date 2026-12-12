# Can a local gradient resolve near-vent direction?

[Released reconstruction](../../../docs/methods/wrapped-angular-covariance.md) · [Candidate equations](../../../docs/methods/wrapped-angular-covariance.md#source-gradient-under-review) · [Reference revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8bcef9e98d0277b867ced47ff5a393808e1f64be)

**Recommendation — keep the released fit as the default.** Both alternatives resolve the eastern concentration of the Minoan deposit. Local bed variability cuts the leverage of the Mazama rim minimum by nearly two thirds, but introduces an unsupported offshore high at An-ei. Tilt alone avoids that high yet brings back a shallow notch near Pinatubo. Neither improves prediction consistently enough across the catalogue to warrant replacing the current maps.

[Three-scale atlas](#three-scale-atlas) · [Geographic prediction](#geographic-prediction) · [Volumes and numerical checks](#known-deposits-and-numerical-checks) · [New An-ei evidence](#testing-new-evidence) · [Reproduction](#reproduction)

## What changed

In the released model a single length controls both the breadth of the transport kernel and how quickly directional variation can emerge near the vent. At Santorini the model favours a 192 km scale. At 6 km the first angular harmonic retains about 3% of its amplitude and the second about 0.1%, even before the radial weights. This makes a nearly round inner field plausible to the model despite large differences between nearby sectors.

**Tilt only** adds a two-dimensional slope to log thickness. Its strength depends on the spread of distinct training locations inside 12 km. Its contribution fades with distance. This lets a well sampled source have a direction of its own, even when the footprint suggests a much larger transport scale.

**Tilt + scatter** (called `source-gradient` in the CLI) also allows nearby preserved beds to vary more than the regional average. This can reduce how much an isolated rim section turns the regional field. Both variants fit every accepted observation jointly. Neither uses eruption switches, contour editing, a prescribed bearing or a volume target.

The [component refits](ablation.csv) isolate the tilt and the extra scatter for three eruptions. [Full fits](full.csv) · [Site and sector deletions](deletions.csv) · [Transect values](profiles.csv)

## Three field questions

![Transects through the three motivating deposits](profiles.png)

**[Minoan](maps/minoan.jpg) — is the proximal fan really round?** At 6 km the released median is 68 cm toward 120° and 64 cm in the opposite direction. Tilt alone gives 139 and 27 cm. With tilt and extra scatter the same medians are 128 and 28 cm. The 16 cm line loses its narrow eastern waist. The fraction of its convex hull outside the vent-connected footprint drops from about 13.5% to 0.1% with both changes. The subtle return above 16 cm on three degrees of bearings disappears.

All 49 proximal records are reported minima at different radii. Five minima on bearings 45–90° lie only 2.94–3.64 km from the vent. The six at 90–135° have a median radius of 6.3 km. A strong eastern contrast is clear. Radius, bearing and preservation are partly confounded. The variants peak at 86° and 87° on the 6 km ring. Neither resolves a precise southeast axis. Both still miss high minima and make the thin western fringe broader. The extrapolated 1 cm crossing shifts from 193 to 238 or 234 km west, beyond the displayed 2 cm limit.

Omitting the 19 inner southeastern minima improves their mean negative log score from 2.76 to 2.30 with tilt and 2.07 with both changes. But the median of their predicted primary thicknesses is 45, 58 and 44 cm respectively. Part of the gain comes from allowing more variation in the beds. Omitting the 12 northwestern minima gives the reverse ordering of scores, 0.15, 0.41 and 0.48.

**[Mazama](maps/mazama.jpg) — how much leverage does one rim section have?** Y1990-A118 is a 1,500 cm reported minimum 5.43 km away at about 280°. In the released fit its inclusion moves the 1 cm western crossing from 100.4 to 115.3 km. Tilt alone reduces this shift from 14.9 to 11.9 km. With tilt and extra scatter it drops to 5.3 km, from 101.3 to 106.6 km. Deleting all six inner observations puts all three crossings at 107.3 km. The western reach also depends on the regional fit. The 16 cm western crossing retreats from 38.6 to 34.3 km with extra scatter.

**[An-ei](maps/sakurajima-anei.jpg) — what would test the western reach?** No site in this edition lies within 12° of due west. The primary 4 cm line crosses that ray at 11.53 km in the released fit, 10.53 km with tilt alone and 10.86 km with both changes. A shorter crossing by itself earns no credit. Deleting the five distant stations also shortens the reach, despite their being far from the western flank. They constrain the mixture of transport scales.

There is a stronger reason for caution about extra scatter. At 70° the offshore primary median falls to 3.18 cm at 53 km then rises to 5.31 cm at 209 km. It produces a detached 4 cm lobe in a large survey gap. In the component refits the maximum rise over 20–380 km is 2.30 cm with extra scatter alone and just 0.0025 cm with tilt alone. The model permits overlapping fans, but these observations provide little evidence for that second high. The full map must be checked even when the source looks better.

![An-ei with all observations and the same two contours across models](sakurajima-anei-common.jpg)

**Why the maps look so different.** The catalogue shows the thickest doubling contour enclosing 90% of the records, subject to a 1 cm floor. At An-ei that requires 67 of 74 sites. The released 4 cm footprint contains 67 sites and the tilt-only footprint contains 66. This single-site difference switches the outer line to 2 cm. At the same 2 cm level, first crossings extend as far as 397 and 398 km respectively. The larger footprint with extra scatter reaches 549 km and adds the offshore high. The comparison above deliberately includes the five distant records and the same two levels on all three surfaces.

## A closer check at Pinatubo

![High-level contour comparison at Pinatubo and Minoan, including the sensitivity run](high-contours.jpg)

The mapping rule stops at 8 cm for Pinatubo. Looking at 12–14 cm exposes a small inward bend just north of the vent with tilt alone. At 13 cm the nearest crossing moves from 4.25 km to 2.61 km. The nearest station is 8.71 km away. There is no reading in that pocket forcing the change. A slope acting on the first radial scale can interact with the much broader regional gradient inside that empty disk.

To test this explanation, the final column replaces $G$ by $G^2$ in the slope amplitude while retaining the standard bed covariance. This uses the product of the two directional information fractions in place of their geometric mean. It reduces support from 0.154 to 0.024 at Pinatubo, yet still gives 0.686 at Minoan. The 13 cm crossing returns to 4.22 km, and the Minoan medians at 6 km remain strongly directional at 133 and 28 cm. [Point and contour diagnostics](high-contours.csv)

This follow-up is a prior sensitivity check. It uses the same geographic splits for all 17 eruptions and local maps for the two diagnostic cases. With the weaker tilt, mean measured log loss is 1.4767 versus 1.4769 for the release. Mean absolute log error is 0.8568 versus 0.8562, and log loss on minima is 1.7113 versus 1.7093. The geometric improvement at Pinatubo carries little predictive gain. This check has no catalogue-wide volume, quadrant, distal or synthetic evaluation. The two main alternatives have all those comparisons. [Sensitivity scores](strength.csv) · [Geographic forecasts](strength-predictions.csv.gz)

## Three-scale atlas

Open each plate for the proximal, intermediate and full views. Each column has the same extent across fits. The maps retain each reconstruction’s own supported outer and inner levels. The site count in a frame can differ from the count inside the outer contour. Identical alternatives share a row. These notes describe the fields on this edition of the inputs.

| Deposit | Source and intermediate contours | Full footprint and uncertainties |
|---|---|---|
| [Aira, Ōsumi fall](maps/aira-osumi.jpg) | The west side stays steep across the bay. Extra scatter brings a 256 cm loop into the map. | The broad eastern arcs continue far offshore with little control on their ends. |
| [Aso-4](maps/aso-4.jpg) | Unchanged. Three sites in the proximal frame give little information on the inner curvature. | The northeast turn survives. The broad southern and eastern edges remain weakly constrained. |
| [Millennium, B-Tm](maps/b-tm.jpg) | A rounded shoulder remains where the intermediate lines turn east. Extra scatter loses the 512 cm contour. | The long eastern footprint survives. The western boundary has little direct support. |
| [Campanian Ignimbrite](maps/campanian-ignimbrite.jpg) | Nearly parallel inner arcs give way to a distinct bend at 16 cm. | Tilt alone leaves the 2 cm northern reach near 349 km. Extra scatter extends it to 377 km. The northern flank still depends on bounds. |
| [Cordón Caulle](maps/cordon-caulle-2011.jpg) | Narrow, sharply directional inner fan. Inspect the closely spaced contours along the short northern flank. | The southeast trend is clear, but direction holdouts remain difficult. |
| [Ilopango, TBJ](maps/ilopango-tbj.jpg) | Nearly round 128 cm contour over the lake. The tilt has little leverage. | Northwest–southeast elongation persists without a new northern arm. |
| [Laacher See](maps/laacher-see.jpg) | The inner eastern offset and tight northwest spacing remain visible. | Broad northeast and southwest ends. The 1 cm floor leaves many sites outside. |
| [Mazama](maps/mazama.jpg) | Tilt alone keeps the 1,024 cm loop. Extra scatter reduces the thick western reach and drops that loop. | All fits retain a northeast fan and some westward spread. See the rim deletion above. |
| [Minoan](maps/minoan.jpg) | Large improvement in the eastern offset and the intermediate waist. The high contour passes very close to the vent. | The thin western fringe broadens. Compare the two ends of the bearing profile above. |
| [Pinatubo, layer C](maps/pinatubo-1991-layer-c.jpg) | The mapped 8 cm loop remains smooth. Tilt alone produces a small indentation at 13 cm. | The outer lines turn west over the sea. The 1 cm map misses some distant sites. |
| [Sakurajima, An-ei](maps/sakurajima-anei.jpg) | Tilt alone preserves the 128 cm line. Both alternatives shorten the intermediate western reach. | Extra scatter adds a disconnected high. See the common-level diagnostic above. |
| [Sakurajima, Bunmei](maps/sakurajima-bunmei.jpg) | Smooth northeast offset of 128 cm. Extra scatter brings in a northern 256 cm loop. | The eastward 4 cm footprint expands with scatter even though the number of enclosed sites stays the same. |
| [Sakurajima, Satsuma](maps/sakurajima-satsuma.jpg) | Two local sites leave the tilt inactive. The 32 cm loop and broad 16 cm oval barely change with extra scatter. | The southward reach is stable but the widest exterior gap contains about 16% of the volume. |
| [Shikotsu](maps/shikotsu-1.jpg) | The turns from the lake toward the eastern fan persist across scales. | The broad offshore 8 cm closure relies on few distant sites. |
| [Tambora](maps/tambora.jpg) | Unchanged. Sparse inner data, smooth widening to the west. | About 22% of the entire median-map volume falls beyond 12 km within the largest gap, roughly 286–346°. |
| [Tōya](maps/toya.jpg) | Unchanged. The 16 cm loop has little direct support near the lake. | The broad north–south oval continues over water. The southeast gap alone contributes about 17% of total volume. |
| [Youngest Toba Tuff](maps/ytt.jpg) | Unchanged. A single record in the closest frame. Smooth intermediate arcs through the southwest. | The northwest–southeast orientation persists. The eastern gap contains about 14% of the total. |

## Geographic prediction

The geographic test covers 1,550 measured beds, 482 reported minima, 244 upper limits and 219 intervals. Each eligible eruption contributes equally. Scores below are negative log densities for measurements and negative log probabilities for bounds. Smaller is better for losses and errors. The target coverage of the predictive interval is 95%.

| Test | Released | Tilt only | Tilt + scatter |
|---|---:|---:|---:|
| Geographic, measured log loss | 1.4769 | 1.4780 | 1.4766 |
| Geographic, measured absolute log error | 0.8562 | 0.8583 | 0.8675 |
| Geographic, measured coverage | 92.08% | 92.17% | 92.40% |
| Geographic, minimum log loss | 1.7093 | 1.7117 | 1.6503 |
| Geographic, minimum shortfall in log thickness | 0.6959 | 0.6959 | 0.7134 |
| Geographic, upper-limit log loss | 0.4707 | 0.4637 | 0.4683 |
| Geographic, interval log loss | 2.5809 | 2.5898 | 2.5984 |
| Quadrants, measured log loss | 1.7536 | 1.7531 | 1.7437 |
| Quadrants, minimum log loss | 1.4036 | 1.4038 | 1.2798 |
| Distal, measured log loss | 1.7712 | 1.7787 | 1.7741 |
| Distal, measured coverage | 85.51% | 85.10% | 84.93% |

![Change in geographic loss by eruption and outcome](geographic.png)

The apparent geographic gain of 0.0003 with scatter on measured beds changes sign when some eruptions are left out. Its improvement on minima survives deletion of any one eruption, yet the median shortfall increases. Wider predictive distributions can assign more probability to a high minimum while still predicting too little ash. At Bunmei the geographic measured loss increases by 0.067 and absolute log error by 0.122. At An-ei measured loss improves by 0.088, even as absolute log error increases by 0.038.

**Bearings with no exterior training site.** Among 165 measured geographic holdouts on such bearings, the mean losses by eruption are 1.6553, 1.6545 and 1.6655. Only 48 of the 165 have inner training sites in the same arc. Those records come from just four eruptions. Tilt alone lowers loss on this subset from 1.552 to 1.537, but omitting one eruption can reverse the gain. These tests provide little support for assigning a sharper upwind boundary from station locations alone.

The directional prior is particularly sensitive to short rays. Removing the first 12 km from the **geometry calculation alone** increases due-west interpolation variance from 0.010 to 0.109 at Mazama and from 0.35 to 0.71 at An-ei. That experiment measures dependence on the observing network. It adds no constraint to the fitted field.

## Review design

- The three versions use the same 2,495 accepted rows from 17 eruptions. The tilt has support in 12 surveys. Thirteen have observations inside 12 km, including Satsuma with just two localities, so the extra variance applies there too. With no sites inside the window, both added terms vanish on every training and test set. Aso-4, Tambora, Tōya and YTT therefore reuse their signed reference fields and held-out predictions. Satsuma also reuses the reference for tilt alone. A future bed inside the window would still have additional predictive variance under the scatter model.
- All training and testing identifiers match across editions for each buffered geographic, quadrant and outer-quartile test. Fold-specific geometry uses training locations only. Each reported minimum is fitted at the reported thickness and scored as an exceedance when held out. Upper limits and intervals retain their event probabilities. Empty groups contribute no score. Lower loss is better.
- Within each eruption each populated fold receives equal weight. Each contributing eruption then receives equal weight. The [paired summary](summary.csv) reports how the difference changes if any one eruption is omitted. These ranges describe sensitivity. The same catalogue informed development, so the comparisons cannot establish performance on new eruptions.
- The [validation table](validation.csv) breaks out tests inside and outside 12 km. Bias is the natural log ratio of the bed median to the reading. Measured absolute error drops the sign. Minimum shortfall is the positive part of the log reported minimum minus the log bed median. This distinguishes better central predictions from better probabilities assigned by a wider distribution. [Held-out predictions](predictions.csv.gz) · [Reference scores](../../field-validation.csv)
- For `exterior_gap`, consider a held-out site outside the inner 12 km with no exterior training station within one bearing step (±22.5°). The `rim_only` subset has one or more inner training sites in that arc. Ignore a station at the origin when assigning directions. These tests ask whether the regional fit can predict across missing bearings. An upwind interpretation would need independent wind or transport information.
- The [angular support table](angular-support.csv) reports the prior interpolation variance at the sixteen opposing bearings with all sites and again after removing sites inside 12 km. A small variance says the **angle** is well sampled. A single near-vent site on that ray can drive it almost to zero even when there is no distal measurement. Both variants retain this limitation.
- The [contour audit](contours.csv) follows the first outward crossing from the vent on every grid bearing. It records cardinal reaches, centroid direction and displacement in equivalent radii, fractional area missing from the convex hull and the total angle over which thickness later crosses back above the level. It includes sub-map levels and a 13 cm probe. A multi-fan deposit can be genuinely concave. The measurements direct inspection and are never penalties. Volume includes **all** components.
- The [survey gaps](gaps.csv) identify the largest open angular interval between observations at least 12 km from the vent, counting bounded observations as sites. They integrate the median map in that exact sector from 12 km to the antipode. An interval may wrap through north. This quantity describes dependence on extrapolation. It cannot distinguish unsearched terrain from failed preservation or absence.
- The [case diagnostics](cases.csv) record the input, training support, outer and inner contour counts, map and conditional volumes and numerical checks. The [four volume calculations](volumes.csv) include every rank screen and tail warning. The two integrated pointwise quartiles describe map spread. The conditional interval uses the volumes of coherent posterior draws. [Refinement by population](draw-refinement.csv)

## Known deposits and numerical checks

**Whole-Earth integrals of the primary median, in km³**

| Deposit | Released | Tilt only | Tilt + scatter |
|---|---:|---:|---:|
| Minoan | 31.31 | 32.31 | 32.22 |
| Mazama | 104.94 | 104.93 | 104.13 |
| An-ei | 4.28 | 4.17 | 4.89 |
| Bunmei | 0.596 | 0.590 | 0.648 |

The median field can look stable while volume uncertainty remains large. At An-ei the tilt-only conditional 95% interval is 1.88–236 km³. At Mazama with tilt alone, the multi-segment exponential gives 94.82 km³, the power law 397.36 km³ and the Weibull 330.58 km³. The choice of distal law matters far more there than the local slope. Across all three versions the main power-law fit would diverge on an infinite plane in 16 of 17 eruptions. With tilt alone the main Weibull scale is unidentified twice. The released and extra-scatter fits each have three such cases. The [volume table](volumes.csv) retains all alternative screens and finite-Earth results.

| Synthetic result | Released | Tilt only | Tilt + scatter |
|---|---:|---:|---:|
| Mean intersection over union of mapped footprints | 0.7784 | 0.7798 | 0.7802 |
| Mean absolute log volume ratio | 0.3007 | 0.3004 | 0.2986 |
| Truths inside the conditional 95% volume interval | 9/14 | 9/14 | 9/14 |

Each experiment uses the same two integration scrambles per survey and truth. The overlap score averages the four contour levels. Count the volume once per survey and truth. Both scrambles agree about coverage. Both hidden-sector truths, both multi-lobe cases and the local diffuse-tail case fall outside the intervals. The improvements in overlap are small. Conditional volume intervals still understate the risk of missing a transport component entirely. [Released](../known-volume.csv) · [Tilt only](known-tilt.csv) · [Tilt + scatter](known-volume.csv)

Two numerical issues arose during review. In a mixture of very different thinning laws, successive Newton updates could alternate between bracket endpoints. One lower quartile had a cumulative probability of 0.334 instead of 0.25. The solver now bisects only locations still unresolved after the Newton iterations. The [grid audit](grid-cdf.csv) independently evaluates the mixture CDF at all 1,945,440 saved primary median nodes across 42 distinct packets. All residuals are below $2\times10^{-12}$, including the published medians. No catalogue grid was replaced.

For An-ei with extra scatter, the upper volume endpoints of the two populations differed by 16.4% at 16,384 draws per population. One further fourfold refinement reduced the difference to 0.22%. The tolerances stayed fixed. Agreement between numerical estimates does not imply field calibration.

## Testing new evidence

The [An-ei forecasts](anei-frozen.csv) use the 74 accepted observations at the reference revision. They cover 16 bearings and 14 radii. They record primary medians and predictive medians and central 95% intervals for a new bed with no additional measurement error. A reported section and a primary isopach need not agree exactly. [Forecast archive before the next audit](https://github.com/siyulai21/tephra-fallout-isopachs/commit/1866196b)

| Due west, new bed | Released median | Tilt only | Tilt + scatter |
|---|---:|---:|---:|
| 5 km | 29.1 cm | 23.1 cm | 27.9 cm |
| 10 km | 5.52 cm | 4.09 cm | 5.05 cm |
| 20 km | 0.50 cm | 0.40 cm | 0.21 cm |

At 10 km the tilt-only predictive interval runs from 0.012 to 143 cm. One close reading would provide little evidence of calibration.

To test a new audit, identify every genuinely new and independent locality before comparing its thickness to the forecasts. Check for renamed, relocated, repeated or reinterpreted sections first. Keep revisions out of the independent test. Retain all eligible bearings. A missing horizon supplies no zero. With the original training CSV and a new accepted fitting CSV, the forecast command below also accepts `--edition PATH --ids ID1 ID2 …`. It evaluates the predictive distribution at the actual coordinates and supplied measurement errors, using only the original observations for conditioning. Report measured, minimum, upper and interval scores separately. Refit on the combined edition only after that test.

## Reproduction

Use the repository's Python environment from its root with the data and published packets from the reference revision. Keep trial results outside the published case directories. The first command generates native case packets, verifies the reference and candidate inputs and splits, and writes the comparison. Without `--refit` it only reads completed packets. Set the BLAS thread count to one when running multiple fits.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=results/gradient-review
python -m benchmarks.wrapped_angular.gradient_review --scratch results/gradient --tilt results/tilt --output "$out" --refit
python -m benchmarks.wrapped_angular.gradient_review --scratch results/gradient --tilt results/tilt --output "$out" --map sakurajima-anei --common-levels 2 4
python -m benchmarks.wrapped_angular.gradient_probes --scratch results/gradient --tilt results/tilt --output "$out/full.csv" --full
python -m benchmarks.wrapped_angular.gradient_probes --scratch results/gradient --tilt results/tilt --output "$out/deletions.csv"
python -m benchmarks.wrapped_angular.gradient_ablation --output "$out/ablation.csv"
python -m benchmarks.wrapped_angular.gradient_strength --output "$out" --jobs 4
python -m benchmarks.wrapped_angular.gradient_detail --scratch results/gradient --tilt results/tilt --output "$out"
python -m benchmarks.wrapped_angular.gradient_cdf --scratch results/gradient --tilt results/tilt --output "$out/grid-cdf.csv"
python -m benchmarks.wrapped_angular.known --transport source-gradient --output "$out/known-volume.csv"
python -m benchmarks.wrapped_angular.known --transport tilt-only --output "$out/known-tilt.csv"
python -m benchmarks.wrapped_angular.gradient_forecast --train data/inputs/sakurajima-anei-p2-observations.csv --sha256 55a8951a70a7bcf21e2c7f4cf7815682585a7dd559170d3b99d57db394fb7f10 --output "$out/anei-frozen.csv"
```

A single fit uses `tephra-isopachs fit minoan --transport source-gradient --output results/gradient/minoan`. The native packet includes the posterior, coherent draws, fold membership, coverage, contour support, map and thickness–√area plot. A fresh fit without this option uses the released model.
