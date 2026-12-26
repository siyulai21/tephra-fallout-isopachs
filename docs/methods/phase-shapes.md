# Phase shapes and the unresolved volume

**Development only.** [Regional Reach](regional-flanks.md) estimates the whole sequence from the section table. A phase has its own shape or remains unmapped. This is an alternative to [fixed fractions](fixed-fractions.md), where even a nearly constant fraction inherits the whole deposit's lobes. The two estimates can disagree locally and in volume. Use the sequence for the whole eruption.

```sh
tephra-isopachs joint mazama --from-sections --phase-shapes \
  --phases BAB LPU DAB UPU CIA --split-lobes LPU 67.5 ELPU NLPU \
  --output results/mazama-shapes
```

Declare missing packages in `--phases`. Omit the split for a single pooled unit. For the earlier control replace `--phase-shapes` with `--regional-flanks` and keep the same section table. Use a fresh output each time. The optional split supplies an orientation hypothesis, never site labels. All 98 Mazama LPU readings constrain the **sum** of the two lobes. Inspect `recombined.png` as well as both hypotheses.

## What the register constrains

1. Sum disjoint bed endpoints in cm once per physical [section](../../src/empirical_isopach/core/sections.py) before resolving phases. A complete section can give a measurement, minimum, range or ceiling, including unnamed, ambiguous and undifferentiated beds. A partial exposure gives at most a floor on the whole sequence. Upper-only partial exposures supply no whole thickness. Fit minima at threshold and score them as one-sided events. Deleting a component reopens its section.
2. Fit each [footprint](../../src/empirical_isopach/models/footprints.py) from that unit alone. Require eight distinct positive locations, four with measurements or ranges, radial spread and the usual non-collinear training support. A minimum counts as positive. A ceiling alone cannot establish a direction. Passing this screen still leaves direction and extent uncertain.
3. [Calibrate](../../src/empirical_isopach/models/phase_budget.py) all supported units together. Sum thicknesses before taking logs. Score explicit alternatives as an equal mixture, retaining a row only if all alternatives are evaluable. An uncorrelated local label earns no phase assignment. Repeated positions with the same operator share weight in calibration. Use disjoint package rows or the remaining section once in this step. With missing units a complete upper endpoint can limit the mapped subtotal. A deficit can belong to unmapped material, so there is no corresponding floor on that subtotal. Every informative section still enters step 1.
4. Pass only the integrated sequence volume to the phase optimizer. Penalize log volume mismatch on scale 0.04, penalizing only excess if any unit lacks support. This regularizer conveys neither independent evidence nor a 4% uncertainty estimate. Local measurements enter through the table, never a predicted sequence surface. The staged fit revisits direct observations during calibration. It has no joint posterior or exact pointwise closure.

In the equal-area chart the shape has log thickness `a − 2 log(1 + g₁ + g₂³)`. Each `g` is `(sqrt(x·x + (u·x)² + (w·x)²) − u·x) / L` with its own scale and transport vector and a shared cross-axis vector. Nonnegative convex distances give nested convex contours with a vent maximum. Two directions permit gradual rotation. Phase-specific gap and regional flank pressure penalize unsupported mass. Outer rings also penalize departure from occupied bearings and a distance × square-root thickness weighted direction. These are weak geological assumptions subject to sampling bias. They add no zeroes. The shape cannot represent a genuinely detached maximum or a concave single lobe.

Direct measurements use squared log residuals with scale ln 2 combined with reported log error. Ranges and ceilings retain their event likelihoods. Complete point totals in calibration use a pseudo-Huber loss to reduce the leverage of conflicting measurements. A smooth increasing transform about each phase's median fitted point thickness allows distinct inner and outer log slopes. Its derivative is a positive weighted average of the two slopes. Calibration can move a level between existing contours but cannot create a shoulder. The volume penalty uses midpoint quadrature. Reported volumes use the continuous grid integral, including thinner material.

`fields.npz` separates `sequence_log10_cm` from the named phase arrays. In `review.json` inspect the signed difference, any unallocated positive budget, withheld units, local mapped sums, evidence IDs, radial extrapolation ratios and contour warnings. Do not assign a residual to a specific phase by subtraction or draw a map from it. The difference includes errors in both the data and the fitted tails.

## Seven development cases

Register edition [4af6b9a1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4af6b9a10ccba851f34bbac43991d7cd3d952fb3). Both arms use the same Regional Reach field per training fold. Use the [spatial median split](../../src/empirical_isopach/core/validation.py) on register coordinates, four folds, no buffer. Keep co-located readings together, refit everything and score only certain singleton measurements, including the pooled LPU sum. Use 193 × 240 radial and angular nodes for full fields and 108 × 96 for prediction folds. For the fixed control only, use `--ghost fine` at Tambora. This is exploratory testing on familiar cases. The seven surveys were selected for contrasting failure modes.

| Register and declared partition | Paired / offered | Fixed mean absolute ln error | Phase shapes |
|---|---:|---:|---:|
| mazama · BAB LPU DAB UPU CIA | 280 / 280 | 0.821 | 0.658 |
| kikai-akahoya · A0 A1 A2 A3 A4a A4b D | 271 / 285 | 1.017 | 0.475 |
| aira-osumi · AT1 AT3 AT4 | 136 / 170 | 0.670 | 1.053 |
| taupo-232 · Y1 Y2 HaA–D RnA–F RnG1–3 Y5base Y5main | 954 / 998 | 1.489 | 0.774 |
| tambora · F1 F2 F3 F4 F5 SU_F5 F6 fine | 127 / 129 | 1.077 | 0.576 |
| b-tm · P1 P2 | 7 / 25 | 0.942 | 1.097 |
| vesuvius-1631 · main late_ash | 91 / 91 | 0.699 | 0.682 |

Within a factor of two, 653 versus 1,232 of 1,866 paired readings. The candidate abstained on 112. Taupō contributes over half. Separately, 38 versus 75 of 157 paired minima were met, 2 versus 13 of 84 ranges and 25 versus 31 of 38 ceilings. The whole-sequence scores are identical by design. On an additional outer-quarter holdout (at or above the 75th percentile of unique radii), individual error changed from 0.876 to 0.718 on 316 of 349 measurements. Package error **worsened** from 0.793 to 0.904 on 24 of 29. These tests overlap.

### Geological review

Inspect all modeled levels from 0.1 cm, 0.25 cm and doubling from 0.5 cm, in full, regional and proximal frames. For 33 units and two hypothetical lobes, 268 paired resolved levels had 103 versus zero inward turns of 20° or more at the [2% scale](contour-naturalness.md), including 12 versus zero at 45°. Five multiple-loop levels became single. Convexity explains much of this. The pooled LPU retains a sharp saddle, with seven versus ten 45° turns over all its levels. Ten unsupported units have no candidate map. Doubling mesh resolution changed each mapped volume by less than 0.1%.

* Mazama UPU eastward reach at 0.1 cm contracts from 1,974 to 377 km. The eastern and northern LPU hypotheses separate cleanly. Their division and extrapolated peaks remain uncertain.
* Kikai–Akahoya loses a shared westward lobe. A3 has only nine readings. Taupō loses a repeated southeastern shoulder, but several ash contours are very round and Y5main has only minima. Tambora F1–F4 retain westward dispersal. Their combined 1.93 km³ leaves most of the 48.61 km³ sequence unresolved.
* Aira AT1 turns east, with **worse** withheld prediction. Neither later unit retained adequate direct support on those paired measurement folds. AT4 extends about 5,579 km at 0.1 cm from observations reaching 906 km. Millennium P2 has an extrapolated 1,758 km tail and both units hit calibration bounds. Vesuvius main points east but extends 336 km from a 24 km survey. Withhold publication.

### Could most of the fallout be co-ignimbrite ash?

At [Mazama](../../data/audits/Mazama/PHASES.md), the five mapped components give 30.28 km³ against 105.61 km³ bulk fallout. A majority would require over 52.81 km³ of airborne co-ignimbrite ash, about 70% of the 75.34 km³ difference if the mapped component estimates stand. The subtotal is below half the reported thickness at 42 of 45 complete, measured undifferentiated sections beyond the direct data. This is consistent with substantial missing fallout. Changing the split bisector over 45°, 60°, 67.5°, 75° and 90° leaves 75.24–75.40 km³. Halving every calibrated outer log slope without refitting leaves only 40.95 km³ and still undershoots half the measured thickness at 30 sites. The stress test changes one assumption at a time and supplies no uncertainty interval.

[Aira](../../data/audits/aira-osumi/PHASES.md) provides a check with actual stratigraphy. Later AT3 + AT4 ash accounts for at least 85.7% of thickness in each of ten complete sections with all three certain labels, allowing for component ranges and ceilings. Masking AT3 and AT4 attributions while preserving section constraints leaves 247.98 km³ unresolved. With labels, those fields sum to 252.17 km³ and all mapped fields exceed the sequence by 4.24 km³. The shared volume constraint favors agreement. Local proportions do not establish a regional volume fraction or a transferable Mazama prior.
