# Phase flanks and unassigned fallout

See [Steered Phase Shapes](phase-transport.md) for the experimental extension that allows the dispersal direction to change with distance.

**Development only.** [Phase shapes](phase-shapes.md) sometimes spreads a proximal unit too far across the wind. Another problem arises if the last named unit completes the list but part of the fallout has no identifiable bed. Test these hypotheses separately. Retain the [Regional Reach](regional-flanks.md) section field for the whole sequence.

```sh
tephra-isopachs joint b-tm --phases P1 P2 --from-sections --phase-shapes \
  --phase-flanks --unresolved-ash --output results/millennium-conditional

tephra-isopachs joint mazama --phases BAB LPU DAB UPU CIA --from-sections \
  --phase-shapes --split-lobes LPU 67.5 ELPU NLPU --phase-flanks \
  --unresolved-ash --output results/mazama-conditional
```

For the original control omit both new flags. For a geometry-only test add just `--phase-flanks`. Both flags require `--from-sections --phase-shapes`. Use a fresh directory each time.

## Prediction decision and fresh tests

**Decline replacement of either predictive field.** The [review writer](../../src/empirical_isopach/models/joint_review.py) recomputes the original phase control from the same training inputs. Even with both flags, `names` and `phase_log10_cm` contain the original phase predictions and `sequence_log10_cm` remains the section prediction. Only `scenario_names` and `scenario_phase_log10_cm` carry the intervention. The phase plots, `budget` and phase review describe this scenario. Compare with `comparison.original_budget`. Use the scenario array when combining with either ash alternative. A test checks exact preservation of the control array.

**Adopt a paired diagnostic.** When both fits map the same inventory, `lower_excess_across_fits_cm` subtracts the larger of the two subtotals from the measured or lower endpoint. Preserve the sign. This asks whether a local discrepancy survives both assumptions, without treating it as a confidence bound. At ≥250 km both models explain less than half the thickness at 54/62 measured Millennium sections, 37/37 Mazama and 7/7 Tambora. Five Millennium sites lose even the sign of the excess under the control. A ceiling has no lower excess.

### Concealed ash recovery

Test an actual missing label at two additional registers, outside the seven above. Use Minoan A + CIA and Pollena 472_PRIM + 472_ASH. In each register sort unique paired XY lexicographically, permute with NumPy `default_rng(20261226)` and split with `array_split` into three folds. Withhold **every row** at test positions. Collapse each remaining complete pair to one unlabelled ALL measurement in linear cm. Omit every other occurrence of the hidden label, including packages. Refit the section model, mapped subtotal and ash scenarios from scratch. Other Minoan units P1–P4 lack independent map support. Score the concealed second bed alone. No candidate changes followed the test.

| Hidden layer | Sites | 10% of section | Positive subtraction | Excess | Closure |
|---|---:|---:|---:|---:|---:|
| Minoan CIA, mean absolute ln error | 22 | 1.134 | 0.974 | 0.740 | 0.754 |
| Within a factor of two | 22 | 3 | 5 | 12 | 10 |
| Mean absolute cm error | 22 | 5.21 | 8.97 | 5.83 | 6.00 |
| Pollena ash, mean absolute ln error | 37 | 0.678 | 0.853 on 12 only | 0.956 | 0.899 |
| Within a factor of two | 37 | 23 | 5 | 13 | 12 |
| Mean absolute cm error | 37 | 2.91 | 3.69 | 5.49 | 5.00 |

Simple subtraction takes the positive part of the predicted section minus the mapped sum. Its 25 zeros at Pollena count as misses and enter the cm score. The log score on its other 12 cannot be compared directly. The fixed fraction is a simple reference. The Minoan log improvement and Pollena failure support testing missing-layer hypotheses case by case. Even at Minoan the fixed fraction wins on absolute cm. These labels are register interpretations.

### New held-out positions

Freeze the candidate. For each of the seven registers independently permute all lexicographically sorted unique XY with the same seed and take the first ceiling of one fifth. Hold out co-located readings together. Refit on the remainder. This split is new but reuses familiar eruptions. The scenarios do not replace the controls.

| Target | Paired / offered | Original phases | Flanks | Selected scenario | Plus excess | Plus closure | Section |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seven registers, named | 388 / 392 | 0.4163 | 0.4183 | 0.4221 | — | — | — |
| Mazama, named | 52 / 52 | 0.4400 | 0.4399 | 0.4399 | — | — | — |
| Tambora, named | 32 / 32 | 0.4280 | 0.4281 | 0.4281 | — | — | — |
| Millennium, total | 16 / 16 | 1.5283 | 1.5352 | 6.4251 | 0.4775 | 0.4800 | 0.4631 |
| Mazama, total | 8 / 8 | 2.9628 | 3.2204 | 3.2204 | 0.8208 | 0.5962 | 0.5951 |
| Tambora, total | 3 / 3 | 3.7289 | 3.9254 | 3.9254 | 0.4553 | 0.5555 | 0.2901 |

Use mean absolute ln error. Named factor-two hits are 319, 319 and 318. On the 27 complete ALL or undifferentiated totals, the previous phase sum has three hits, adding the excess component gives 19 and adding the closure component gives 21. The section field also has 21 and the best mean log score. Never score the missing ash against a whole thickness by itself.

### Ash contour review

Inspect both choices at every level in full, regional and proximal views. The 40 levels on the six full-register ash maps and the 84 on the twelve concealed-label fits each form a single vent-enclosing loop with no 20° inward turn at the 2% scale. Smooth outlines alone provide no clearance.

* Millennium has long, similarly oriented eastern ellipses. At 0.1 cm the maximum radii are 3,666 and 3,738 km for excess and closure. The regional west side is steep. The broad core lacks direct proximal measurements of the missing material.
* Mazama has a diffuse northeast fan and broad proximal spacing in both. The 0.1 cm radius drops from 3,822 to 2,799 km under closure. At Tambora a very broad western fan contracts from 2,664 to 1,884 km. The smooth arcs extend far beyond the best support.
* Minoan's eastward 0.1 cm radius varies across folds from 3,116–3,180 km under excess and 1,877–1,903 km under closure. The proximal window resolves little structure. Pollena's excess radius varies almost twofold, 228–441 km, against 367–455 km for closure. The regional fan and compressed near-vent side depend on a small cluster. Withhold quantitative attribution and publication for both.

## Where to increase thinning

[Learn the correction](../../src/empirical_isopach/models/phase_flanks.py) separately for each mapped unit after joint calibration. Regional Reach needs a gap wider than 90°, a directional annulus and continuing axial measurements. No qualifying band means no change. This protects the marine sampling gap in the current Osumi AT1 register. Absence of a station supplies no thickness. This is a conservative extrapolation assumption. A genuine unobserved flank can be cut short.

* At each annulus protect the forward axis ±15°. Take the common rear arc of normals whose dot product with every protected direction is nonpositive. Use 13 equally spaced normals, including both ends. A turn can narrow or eliminate this arc. Two pooled lobes use their fitted fractions for directional evidence. Every pooled site protects both shapes, and its thickness constrains their sum only.
* Let `h` be the positive part of the projection of the query onto a normal minus the largest projection of any phase site or the vent. Use the unwarped equal-area chart in km. Add `Σ w h³/(h+s)` inside the **outer** squared norm in the [phase profile](../../src/empirical_isopach/models/footprints.py). Here `s` is the mean distinct band radius. Each extra norm coordinate is proportional to `h sqrt(h/(h+s))`, a nonnegative convex increasing function. The squared contribution joins zero with two continuous derivatives. Sublevel sets of the resulting distance remain convex. Neither the vent, the observed convex hull nor any protected ray moves. At fixed calibration the adjustment can only decrease thickness.
* Weight each normal by four times the common arc width divided by π, times the mean band-weighted Regional Reach gap-edge factor. Multiply by mean band strength and `min(1, distinct radii / 3)`. Overlapping annuli are dependent. This heuristic reduces the effect of a single weak gap. Freeze the mapped calibration before the correction so a volume penalty cannot expand a different flank to compensate. Report the new integral and any discrepancy.

The two transport vectors can turn with radius but share a cross-axis term and incur a penalty for separating. The bearing of maximum thickness at 5 and 25 km changes from 97.5° to 75° for Taupō RnD. Millennium P2 stays at 60°. Mazama ELPU moves from 115.5° to 118.5°. A nearly circular contour can have an unstable bearing. There is no freely bending centreline or mechanism to discover unsampled changes of wind.

## What a missing component can explain

`--unresolved-ash` [opens the volume budget](../../src/empirical_isopach/models/phase_budget.py) even if every declared unit has a map. At calibration, unused complete sections can cap the subtotal. Only a volume overshoot incurs a penalty. A complete ALL record cannot become a direct measurement of a lone named phase under this assumption. All informative sections still constrain the Regional Reach fit. Freeze the mapped subtotal M and compute D = sequence volume − mapped volume in bulk km³.

[Fit a separate, conditional component](../../src/empirical_isopach/models/unresolved_ash.py) only with positive D, a mapped subtotal and sufficient spatial support. Complete records containing unidentified, ambiguous, ALL or unmapped material can establish a direction if their measured value or interval low exceeds M. Use the difference in linear cm for initialization, directional penalties and the tail threshold. Require eight distinct such positions and the usual six non-collinear measured rows spanning at least four positions. This screen does not establish a separate eruption phase.

The likelihood evaluates the original section endpoints against M + U in linear thickness before scoring in log space. Retain overpredicted sections and upper limits. Eligible partial sections supply at most a minimum fitted at threshold. A complete stack of certain mapped beds alone provides only a ceiling here. The section model and this staged conditional analysis reuse evidence. They do not provide independent estimates or propagate uncertainty in M.

1. **Excess** fits U from these section constraints without forcing its integral.
2. **Closure** refits U with its own volume normalizer at every iteration, including the derivative of that normalizer. Midpoint quadrature uses 121 radial cells and 96 bearings. Reconcile the integral on the final continuous log-interpolated grid. The integral equals D by construction. Local totals can still disagree.

Inspect the signed excess endpoints in `review.json`. Negative values flag a conflict, with no conversion to a zero or a non-detection. Both optional surfaces have zero direct observations. Grey points locate sections. The two arrays `unresolved_excess_log10_cm` and `unresolved_closure_log10_cm` in `fields.npz` are alternatives. Add at most one to the scenario components in linear cm, never to the sequence. If support fails, inspect the reason in the report. Do not label the component co-ignimbrite ash without independent evidence. In particular, [Millennium P1 and P2](../../data/audits/B-Tm/two-phase/README.md) distinguish stratigraphy and composition. Either could already include ash from currents.

## Seven register checks

Use [edition b81bd082](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b81bd0829e330c6c13991a7c31b1fe7e966776de), the [declared partitions and folds](phase-shapes.md#seven-development-cases), the same 67.5° Mazama split and F1 F2 F3 F4 F5 SU_F5 F6 fine at Tambora. Rebuild the training section fit for each split. Use the flank correction throughout and test the open budget at Millennium, Mazama and Tambora. The other four compare flanks alone. Six development registers informed the revision. The updated Tambora register arrived after the revision was frozen. The eruption itself was familiar.

| At 0.1 cm, reach in km | Original | Flanks alone | Flanks and open budget |
|---|---:|---:|---:|
| Millennium P1 north | 342 | 153 | 88 |
| Millennium P1 east | 1,858 | 1,858 | 1,034 |
| Millennium P2 north | 466 | 272 | 94 |
| Mazama ELPU southwest | 61 | 32 | 32 |
| Mazama ELPU east | 124 | 124 | 124 |

At 1 cm the ELPU southwest ray contracts from 43 to 25 km. At 0.1 cm the NLPU northern ray stays at 484 km. The lower pumice saddle survives recombination, with eight inward turns ≥45° at the 5% scale. It belongs to the pooled geometry. In the 35 individual maps, 315 resolved levels enclose the vent with no holes, detached loops, 2% inward turns ≥20° or outward turns ≥90°. The six conditional surfaces add 40 resolved levels with the same outcome. Convexity enforces much of this. Full, regional and proximal review still shows overly round Taupō RnE contours, a long Aira AT4 tail and broad unresolved Tambora ash. Millennium P1 still reaches about 1,049 km against 43 km of direct support. Doubling radial and angular resolution changed each component integral by less than 0.1%.

| Bulk fallout in km³ | Sequence | Mapped | Excess fit | Closure fit | Positive positions |
|---|---:|---:|---:|---:|---:|
| Millennium | 41.51 | 9.33 | 30.93 | 32.17 | 88 |
| Mazama | 105.61 | 39.21 | 95.61 | 66.40 | 70 |
| Tambora | 61.02 | 3.27 | 86.88 | 57.75 | 18 |

At ≥250 km the mapped subtotal is below half the measured complete ALL or undifferentiated thickness at 59/62, 37/37 and 7/7 sections respectively. These are fitted-site comparisons. Tail assumptions matter. Holding the fitted excess shape parameters fixed and starting the taper at the 10th percentile of the positive log excesses instead of the minimum gives 23.08, 70.05 and 63.04 km³. The near agreement of Millennium integrals can disappear. See also the [Plinian tail counterexample](phase-shapes.md#can-excess-thickness-identify-a-missing-ash-phase).

| Held-out mean absolute natural-log error | Paired / offered | Original | Flanks alone | With selected budgets |
|---|---:|---:|---:|---:|
| Six registers, four geographic folds, named phase | 1,739 / 1,849 | 0.660 | 0.674 | 0.678 |
| Same, outer quarter | 306 / 338 | 0.485 | 0.485 | 0.485 |
| Same, three sectors | 416 / 417 | 0.505 | 0.507 | 0.507 |
| Updated Tambora, geographic | 127 / 129 | 0.801 | 0.853 | 0.853 |

An earlier narrower rule without the 15° buffer and persistence weighting scored 0.722 geographically. The revision followed inspection of these scores. On the six-register geographic comparison, factor-two hits fall from 1,226 to 1,202. Minima met fall from 77 to 76 of 157, with 13 of 84 ranges and 30 of 37 ceilings met in both. Package error rises from 0.522 to 0.592 on only 14 of 67. Opening the Millennium budget raises phase error from 0.262 to 1.054 on just seven of 25. Abstentions and geographic imbalance preclude a general prediction claim.

| Held-out complete ALL or undifferentiated measurements, geographic | Paired / offered | Sequence | Mapped alone | Mapped + excess | Mapped + closure |
|---|---:|---:|---:|---:|---:|
| Millennium | 66 / 67 | 0.705 | 4.714 | 0.683 | 0.687 |
| Mazama | 45 / 45 | 1.298 | 2.953 | 1.416 | 1.511 |
| Updated Tambora | 19 / 19 | 0.617 | 3.894 | 1.079 | 1.170 |

The ash alternatives improve on the subtotal but both lose to Regional Reach at Mazama and Tambora. One Millennium fold lacks a mapped subtotal. After holding out the Tambora outer quarter only two bounded positive positions remain, so both alternatives abstain on all 15 measured totals. Keep these as development scenarios. Preserve the principal products and seek independently assigned distal beds before choosing an ash fraction.
