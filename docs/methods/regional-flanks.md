# Angular Reach with gap and flank thinning

**Regional Reach** is the short name for this method. It is the second choice after [Steered Phase Shapes](steered-single-field.md).
`angular-reach+regional-flanks` keeps the [wide-gap prior](gap-thinning.md) and steepens thinning
along unsampled flanks when the survey continues forward. A changing axis can support different
flanks at different distances. If forward evidence also ends, the method adds no further penalty.
Empty sectors can reflect field access, erosion or a coastline. Treat the smaller footprint as
a conservative extrapolation. The method does not identify the wind or impose zero thickness.

The Regional Reach `fit` produces one field for the registered fallout target. It also uses the gradual
[broad-to-narrow transition](crosswind.md) to reduce protrusions on thin contours.
Regional Reach is the second-choice single-field predictor. Use `--model angular-reach+regional-flanks` to run it.
Phase allocation, proposed lobe splits and the separate near-vent experiment remain development options.

```sh
tephra-isopachs fit spurr-1992 --output results/spurr-regional
tephra-isopachs benchmark --model angular-reach+gap-thinning --model angular-reach+regional-flanks --reference eruptions --output results/paired.csv
tephra-isopachs review spurr-1992 --model angular-reach+gap-thinning --reference eruptions --output results/spurr-flanks
tephra-isopachs joint mazama --phases BAB LPU DAB UPU CIA --from-sections --regional-flanks \
  --split-lobes LPU 67.5 ELPU NLPU --output results/mazama-flanks
```

## Publication comparison

The [first 52 Regional Reach reconstructions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/comparisons/principal-volumes.csv) and the
[gap-only edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6d05b152351c63cff0a05683373be0679166427b/comparisons/principal-volumes.csv)
use the same 5,961 observations. The reason to adopt flank thinning is to limit unsupported spread
while preserving the sampled lobe. Give the prediction losses below equal weight when judging a
particular reconstruction. These surveys informed development.

![Contours before and after flank thinning for Spurr, Aso-4, An-ei, Vesuvius and Mount St. Helens](regional-flanks.png)

Distances are outer crossings on vent-centred equal-area rays. The 1 cm An-ei and 0.1 cm St. Helens lines are diagnostics.
The [atlas](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/atlas-regional-flanks/three-scale-atlas.pdf)
uses the [supported plotting range](../OUTPUTS.md).

| Deposit | Change in reach | Median bulk km³, previous → current | Remaining concern |
| --- | --- | ---: | --- |
| [Spurr](../../eruptions/spurr-1992/README.md) | 1 cm west, 18.9 → 12.7 km | 0.719 → 0.603 | The longest radius still lies in the gap. Geographic loss on minima rises from 1.702 to 1.745. |
| [Aso-4](../../eruptions/aso-4/README.md) | 1 cm south, 1,379 → 836 km | 660 → 570 | The northeastern tip stays at 3,615 km. The southern edge remains poorly constrained. |
| [An-ei](../../eruptions/sakurajima-anei/README.md) | 1 cm west, 20.9 → 13.5 km | 2.856 → 2.740 | The 429 km northeastern tip persists. Western reach lacks field control. |
| [Vesuvius 1631](../../eruptions/vesuvius-1631/README.md) | 4 cm southwest, 22.6 → 12.4 km | 0.787 → 0.680 | The 214° gap still accounts for 39.8% of the volume. |
| [St. Helens](../../eruptions/mount-st-helens-1980/README.md) | The 0.1 cm spur disappears. The 1 cm tip stays near 440 km. | 0.841 → 0.794 | The secondary high remains. Volume where the median is thinner than 0.1 cm falls from 0.198 to 0.151 km³. |

The extra flank rule activates on 37 maps. The other 15, including Ōsumi and Tajogaite, retain their
median grids. Calbuco and St. Helens also use the gradual transport transition, so changes there
combine both effects. Seven median volumes fall by over 10%. The largest reductions are Reclús R1
(26%), Monte Burney MB2 (26%) and Firiplaka (21%), where about 85%, 91% and 75% of the new volumes lie outside the station hull.

**Visual and geological review.** Compare the thin tails, full deposits, intermediate and proximal
views, including how the inner contours join the main lobe. At 0.1 cm, 0.25 cm and doubling levels
from 0.5 cm to each peak, the [shape screen](../ADDING_METHOD.md#quantifying-contour-shape)
covers 553 levels. With a 2% perimeter step, inward bends of at least 20° fall from 32 to 24.
All four bends of at least 45° disappear. Outward turns of at least 90° rise from 16 to 17.
Calbuco gains one such turn and its 0.1 cm line conflicts with four limits or ranges, up from three.
At a 5% step two deep inward bends remain. No input changes sides of the 1 cm contour.
This last check measures consistency at known sites only.

**Held-out predictions.** Lower negative log scores are better. Average each metric over eligible
folds within a case, then give cases equal weight. The table compares the earlier and current models
on 436 identical splits with 13,251 test placements including repeats. Measured coverage uses nominal
95% predictive intervals. Minima use an exceedance score.

| Split | Cases with measurements | Measured loss | Measured coverage | Cases with minima | Minimum loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Geographic | 50 | 1.336 → 1.364 | 93.2% → 92.9% | 46 | 1.394 → 1.407 |
| Quadrants | 47 | 1.853 → 1.907 | 88.8% → 88.5% | 44 | 1.322 → 1.360 |
| Distal | 50 | 1.521 → 1.527 | 89.6% → 89.4% | 26 | 1.923 → 1.923 |

Measured loss worsens in every design on average. At [Hunga](../../eruptions/hunga-2022/README.md),
the all-site median volume barely changes but measured quadrant loss rises from 1.276 to 2.026.
Dropping a transect can turn an observed lobe into an empty sector. At St. Helens the distal
intervals cover 41 of 52 measurements, up from 40, while loss rises from 2.326 to 2.473.
Use the earlier fit as a sensitivity check where access or preservation could explain missing beds.

**Replay.** Each case records the earlier input and grid provenance in `report.json`. For an
unchanged transport law the new log₁₀ grid equals the signed gap-only grid minus the local
natural-log penalty divided by ln 10. Recheck active fits at stations and sampled nodes, recompute
the quartile integrals, and resample both changed transport fields on 720 rays. The prior stays
zero at all training positions. In each fold rebuild the axis and gaps from training positions
alone. The flank penalty affects 3,694 held-out positions in 237 folds. Of the 436 splits, 198
retain identical predictions, 36 reuse [paired fits](https://github.com/siyulai21/tephra-fallout-isopachs/pull/331)
with the same inputs and split identifiers and 202 use fresh refits. The benchmark command above
can recompute all the folds from scratch.

## Distinguishing a missing flank from a missing axis

The [regional rule](../../src/empirical_isopach/models/wrapped_angular/parsimonious.py) retains the
[crosswind](crosswind.md) transport transition and half-octave annuli.
Estimate a new bearing for each band from training positions at R to 4R. Keep the six-position,
concentration and three-forward-position checks. At least one positive constraint at 2R to 4R must
also lie within 15° of that bearing. A lower limit counts at threshold. Ceilings only guard their rays.
For a proposed lobe require at least half membership at this additional position.
This local axis is a proxy. It can follow a biased transect.

Use only bands starting at 6 km or farther. Increase the band weight from half at 6 km to full at 12 km.
Measurements inside 6 km still condition the underlying field. They cannot set this additional penalty.
Only an empty arc wider than 90° containing a perpendicular qualifies. All positions from R out protect their bearings.
Across that arc, use a smooth function of cosine distance from the edges and a second function that
saturates towards the rear. This closes a weakness in the earlier rule at 180°.
Accumulate each increment from R to 2R. Without continued forward support, earlier loss persists and
new steepening stops. The correction is zero at training coordinates, the vent and the antipode.
Three weighted bands set the scale of a smooth log penalty capped at ln 32. The squared penalty enters
new-bed log variance. This strong prior and the distance scales are exploratory choices.

## Accounting for individual lobes

For a [split](../../src/empirical_isopach/models/lobes.py), retain the pooled likelihood. Add a smooth
contrast to the two conditional logits only with forward support for both branches. Its angular factor
is sin³(θ) (1 − cos(θ)) relative to the declared bisector. This separates overlapping rear shoulders.
Normalize those two weights, apply each flank loss, then normalize all units to conserve the parent.
With an archived sequence and `--fixed-total`, `--regional-flanks` applies only to the split.
`Branches.free_logs(xy, total)` omits the final normalization. Recompute the full sum for this sensitivity
test. It can move the sequence away from whole-bed evidence.

On the earlier expanded Mazama parent (102.637 km³), 0.1 cm reaches in km changed as follows.
The free calculation also applies its own rule to the underlying field. Bearings run clockwise from north.

| Hypothetical lower-pumice lobe | Bearing | Fixed total, earlier → regional | Free sum, earlier → regional |
| --- | ---: | ---: | ---: |
| East | 180° | 628 → 420 | 522 → 209 |
| East | 270° | 181 → 95 | 147 → 64 |
| North | 315° | 300 → 127 | 279 → 103 |
| North | 180° | 146 → 50 | 120 → 42 |

Neither individual lobe has a ≥45° inward bend at a 2% perimeter step. Six remain on their sum.
At 225°, the fixed allocation increases upper-pumice reach from 177 to 246 km.
Across four geographic folds, pooled lower-pumice hits within a factor of two fall from 40/97 to 38/97
with fixed parent and 40/97 to 39/97 with free sum. No field report identifies a branch separately.
The section-based command above fits a different parent (108.060 km³).

## A separate near-vent test

Add `--proximal-shares` to a fixed partition to allow one regularized local logit per directly observed unit.
Require three distinct composition locations within 12 km and three at or beyond 24 km.
The bounded coefficient (±ln 2) multiplies 1 / (1 + (r / 12 km)²). Ten registers qualify.
As a sensitivity check, omit inner assignments within 12 km, keep the sequence and compare phase shares
on the parent 0.1 cm and 1 cm contours beyond 24 km. Mean total variation across bearings decreases in
six and seven of ten cases respectively. Pinatubo worsens at both levels. El Chichón B gains an unsupported
detached high. Keep this term optional.

## Development comparisons on 160b34e9

Against the earlier crosswind model the 0.1 cm area decreases on 32 of 48 principal maps and grows on two
(tolerance 0.000001%). Osumi and Tajogaite are unchanged. No 1 cm classification flips at 5,788 input positions.
Across 516 levels, ≥20° inward bends at 2% fall from 27 to 24. Both runs have zero ≥45° bends at that scale.
The St. Helens 1 cm reach stays at 440 km. Check the secondary high.

In 409 signed splits the extra penalty touches 3,634 of 12,917 test placements, previously 4,050.
Rescore the seven [targeted controls](crosswind.md#development-decision) on 59 splits (36 refits, 23 unchanged).
Equal-case measured negative log predictive density moves from 1.4224 to 1.4218 geographically,
1.9235 to 1.9262 by quadrant and 1.6718 to 1.6719 distally. Corresponding 95% coverage is 94.9%, 87.1% and 91.8%.

The 26 registers include 20 multi-unit tests and six single-package controls.
Of 119 individual components, 36 still require withholding. Sharp 2% inward bends fall from 20 to 18.
The optional local term returns the count to 20. Across 84 geographic section splits, exact component hits
rise from 1,247 to 1,249 of 3,592 (1,251 with the local term). Equal-case mean absolute log error worsens
from 1.2307 to 1.2429 (1.2425 with the local term). Section minima satisfied fall from 983 to 962 of 2,240.
These are development cases. Independent predictive skill and wind direction remain unresolved.
