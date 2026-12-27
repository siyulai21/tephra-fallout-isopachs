# Steered Phase Shapes

**Experimental.** A fallout field can turn as it thins. [Phase Shapes with flank thinning](phase-flanks.md) can miss a long narrow distal deposit or spread too far across a changing dispersal axis. This variant lets the direction of peak thickness vary smoothly with radius. Use it to compare joint phase hypotheses. The [standalone single-field method](steered-single-field.md) uses the same steering mechanism for publication.

```sh
tephra-isopachs joint b-tm --phases P1 P2 --from-sections --phase-shapes \
  --phase-flanks --phase-transport --unresolved-ash --output results/steered-millennium
```

Omit `--phase-transport` for the matched flank control and use a fresh output path. The comparison arrays retain the original phase estimates and the section field. Read the intervention from `scenario_phase_log10_cm` in scenario name order. The two unassigned maps are alternatives. Never add them together or add either to the section map.

To test a survey as **one field**, use [phase_budget.fit_single](../../src/empirical_isopach/models/phase_budget.py) with accepted fitting observations, vent latitude and the training-only Regional Reach volume in km³. Compare `transport=False` and `True`. Each is a closed one-unit fit with the same scalar target. No phase assignments, section shape, synthetic sites or bearings are supplied. This tests geometry and leaves the geological interpretation open.

## What can turn

[The model](../../src/empirical_isopach/models/phase_transport.py) adds a smooth correction to log thickness before joint calibration.

1. Estimate a circular reference direction from unique positive positions, weighted by radius times square root of local thickness. Use the median log reading at duplicate positions and geometric midpoints for ranges. A narrow, sustained corridor gets finer forward resolution. The fitted maximum can move across that reference direction.
2. Use 24 overlapping windows in compressed log radius, each with an intercept and three sine/cosine pairs. Angular variation fades at the vent. Shrink corrections by coefficient size, number of positions and radial span. Skip steering with ≤16 positive positions, negligible radial leverage, no identifiable reference direction or a pooled split. The two hypothesized Mazama lower pumice lobes still share **one** observation operator.
3. Keep the flank penalty. Fit the correction against the guarded profile, allowing up to one more doubling before the thin tail steepens where regional evidence for an empty flank is weak. Add smooth attenuation for narrow corridors or a substantial predicted thickness near the chart boundary. Penalize rapid radial increases on 72 rays across 38 radii. Fit reported minima at threshold and retain ranges and upper limits.
4. Screen the proposed field on 180 rays at 145 radii before monotone calibration. At 0.35 log-unit steps below the thickness at the vent, measure inward turns on closed outer envelopes over 2% of their perimeter. An inward turn ≥18° or a sampled peak above the vent by more than 1e−8 log units restores the original geometry and taper. The JSON records the proposed turn and peak gain even on rejection. The screen can miss small or disconnected features. Inspect the calibrated contours at all scales.

Accepted corrections already include flank thinning during calibration. With a rejected or unsupported correction, apply the original guard after calibration. Calibrating the other units can still change the amplitudes. As in [the budget model](phase-shapes.md), only direct evidence sets a named shape. Package and section constraints enter calibration. Complete and partial sections remain distinct.

For unassigned fallout, freeze the mapped subtotal and fit the **observed sum** in linear cm, evaluating its log likelihood. Let evidence for positive excess set the support. Compare a freely fitted excess with allocating the remaining volume to that component, differentiating the normalization in the latter fit. The sum may have several peaks around a ring. It skips the single-unit rejection rule and needs separate review. A discrepancy can reflect co-ignimbrite ash, other missing units or bias in the mapped subtotal.

## Development evidence

Inputs at `130a6ac5` include 57 accepted surveys (6,498 fitting rows) and 57 companion registers (9,958 rows). Of 256 named targets, 110 meet map support in 32 registers, counting the lower pumice once. Leave 146 unmapped. Eleven registers have no named target. For five principal surveys with too few bounded positions, show a separate threshold sensitivity only (Askja, Aniakchak, Cerro Negro, El Chichón and Spurr). Count reported minima toward the four-position support requirement for those plates alone. Retain their qualifiers and the normal eligibility rule in prediction tests.

Treat every result as exploratory. Visual failures and scores informed revisions. Withhold all co-located rows together, refit and score common predictions only. Use mean absolute error in natural log cm for measured thickness. Score limits and ranges separately by distance outside the event. The first comparison isolates geometry before amplitude or volume calibration.

| Holdout | Named paired / offered | Flanks → steered | One field paired / offered | Flanks → steered |
|---|---:|---:|---:|---:|
| Four spatial folds | 3,771 / 4,307 | 0.813 → 0.802 | 3,206 / 3,241 | 0.892 → 0.885 |
| Rotated spatial folds | 3,676 / 4,307 | 0.820 → 0.813 | 3,188 / 3,241 | 0.875 → 0.888 |
| Outer quarter | 668 / 709 | 0.650 → 0.644 | 850 / 931 | 0.797 → 0.832 |
| Three sectors | 787 / 951 | 0.568 → 0.570 | 626 / 652 | 0.678 → 0.690 |

Use `spatial_folds(xy, 4)`, then repeat with axes rotated 37°. Hold out radii at or above the 75th percentile of unique chart radii or bearings modulo 120° below 30°. Four further checks take the first ceiling fifth of sorted unique XY permuted with NumPy default RNG seeds 26941, 185282, 992967 and 18473029. Both groups improve on each random fifth. The spatial scores still trail the unguarded fits (0.798 named and 0.880 whole). Spatial factor-two hits rise from 2,363 to 2,371 and 1,834 to 1,845 respectively. Minimum exceedances fall from 162 to 161 of 322 and 789 to 781 of 1,755.

Refitting the section field and amplitude on each training fold at Mazama, Millennium, Tambora, Aira, Taupō, Kikai and Vesuvius 1631 gives 0.702 → 0.695 on 1,866 of 1,978 named spatial targets with an open budget. Outer and sector errors rise slightly. On 163 of 187 complete total targets the steered subtotal plus excess scores 1.0694, closure 1.1111 and the section estimate 1.0691. Missing predictions are abstentions.

## Two single-field tests

* **Mount St. Helens 1980.** The 1 cm maximum chart radius increases from 284 to 431 km (Regional Reach 440). At 390–440 km the number of measured ≥1 cm sites enclosed increases from zero to two of seven, tying the reference. The 2 cm contour reaches 316 km against 84 for the reference. Inspect pointed ends at 0.25 and 2 cm. Calibrated spatial error worsens from 1.286 to 1.346 on 180 readings, versus 1.516 for Regional Reach. The outer holdout ties at 1.941.
* **Aso-4.** On 720 bearings the maximum changes from 130° at 300 km to 59.5° at 2,000 km clockwise from north. At 1 cm northwest reach falls from about 853 to 545 km (Regional Reach 548). Due north it still reaches 965 km against 811, and 0.1 cm reaches 3,332 km against 2,398. The northern Japan Sea flank remains uncertain. With all 119 inputs, calibrated spatial error falls from 1.322 to 1.097 on 89 measurements (Regional Reach 0.936). On the 26 outer measurements it falls from 1.628 to 1.045 (reference 1.258).

## Failure checks

Inspect the full footprint, regional view and vent together. Test at 1%, 2% and 5% of perimeter on 240 rays and refine selected cases to 480 rays and 385 radii. Use the registered reference grids. Across 905 named levels and 26 hypothetical lobe levels, each steered result has one vent-enclosing loop with no ≥20° inward or ≥90° outward turn at 2%. Across 582 whole-survey levels the only two such tips are at St. Helens. Unrestricted steering cut into Fuji A and displaced the Taupō HaA peak. Partial damping left an indentation at Fuji. The screen restored both. Some Ilopango and Novarupta units remain too round, and Aira AT3 and AT4 have broad arcs.

At 0.1, 0.25, 0.5 and doubling levels from 1 to 32 cm, compare common finite radial crossings where the previous guard shortened reach by ≥10%. Steering exceeds the guarded radius by >10% on 205 of 27,337 named rays and 332 of 8,250 whole-survey rays. Of these, 22 and 114 respectively extend beyond even the unguarded radius. Inspect Kikai A4a, An-ei and Bunmei. These rays are correlated. They measure changes in shape and cannot establish prediction error.

On the 275 unassigned levels a Campanian excess has an inward bend and a Millennium excess a sharp tip. A synthetic two-lobe test at ±60° improves hidden thickness error from 0.505 to 0.322 on 132 interleaved positions above 0.05 cm. Error remains 4.316 on all 192. In the [concealed-bed tests](phase-flanks.md#concealed-ash-recovery), free excess worsens from 0.740 to 0.819 at Minoan and improves from 0.956 to 0.924 at Pollena, where a fixed tenth of total still wins (0.678). Keep source identity and allocation open. Seek independent distal controls before promotion.

See [distal continuation](phase-continuation.md) for separate tests of the free excess tail and narrow plume crests, including the St. Helens transect and intermediate contour levels.
