# A conservative flank for a sampled dispersal axis

**Development only.** Use this scenario to ask how far a flank needs to spread given the available evidence.
A gap can be a survey boundary. Predictions into artificially emptied sectors and mapped shape are both reported.
Keep [Angular Reach + gap thinning](gap-thinning.md) for publication.

```sh
tephra-isopachs review spurr-1992 --model angular-reach+regional-flanks --reference eruptions --output results/spurr-flanks
tephra-isopachs joint mazama --phases BAB LPU DAB UPU CIA --from-sections --regional-flanks \
  --split-lobes LPU 67.5 ELPU NLPU --output results/mazama-flanks
```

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
