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
4. Pass only the integrated sequence volume to the phase optimizer. Penalize log volume mismatch on scale 0.06, penalizing only excess if any unit lacks support. This regularizer conveys neither independent evidence nor a 6% uncertainty estimate. Local measurements enter through the table, never a predicted sequence surface. The staged fit revisits direct observations during calibration. It has no joint posterior or exact pointwise closure.

In the equal-area chart set `t = log(1 + g₁ + g₂³)`. Each `g` is `(sqrt(x·x + (u·x)² + (w·x)²) − u·x) / L` with its own scale and transport vector and a shared cross-axis vector. Nonnegative convex distances give nested convex contours with a vent maximum. Two directions permit gradual rotation. Phase-specific gap and regional flank pressure penalize unsupported mass. Outer rings also penalize departure from occupied bearings and a distance × square-root thickness weighted direction. These are weak geological assumptions subject to sampling bias. They add no zeroes. The shape cannot represent a genuinely detached maximum or a concave single lobe.

For a directly resolved unit, fit log thickness in cm as `a − 2t + 0.79 [softplus(2t − 4) − softplus(−4)]`, where `softplus(x) = log(1 + exp(x))`. Slower thinning at intermediate distances allows a broad fine-ash blanket. Before calibration, steepen the thin tail by subtracting `1.8 d²/(1+d)`, where d is the positive log shortfall below the least of 12 cm, the thinnest positive reading and a tenth of the thickest. For two unlabelled lobes retain the simpler `a − 2t` for each. Penalize positive second angular differences in **log summed** thickness over 48 bearings at nine radii. This suppresses sharp troughs while allowing two distinct lobes.

Scale log errors by ln 2 combined in quadrature with reported log error. Single-unit shape fits use pseudo-Huber loss with transition 1, pooled shapes and local calibration use squared residuals. Ranges and ceilings retain their event likelihoods. Whole-section terms in calibration have weight 0.4 and use pseudo-Huber loss with transition 1.5 for point totals. A smooth increasing transform about each phase's median fitted point thickness allows distinct inner and outer log slopes. Its derivative is a positive weighted average of the two slopes. Calibration can move a level between existing contours but cannot create a shoulder. The volume penalty uses midpoint quadrature. Reported volumes use the continuous grid integral, including thinner material.

`fields.npz` separates `sequence_log10_cm` from the named phase arrays. In `review.json` inspect the signed difference, any unallocated positive budget, withheld units, local mapped sums, evidence IDs, radial extrapolation ratios and contour warnings. Do not assign a residual to a specific phase by subtraction or draw a map from it. The difference includes errors in both the data and the fitted tails.

## Seven development cases

Register edition [4af6b9a1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4af6b9a10ccba851f34bbac43991d7cd3d952fb3). Both arms use the same Regional Reach field per training fold. Use the [spatial median split](../../src/empirical_isopach/core/validation.py) on register coordinates, four folds, no buffer. Keep co-located readings together, refit everything and score only certain singleton measurements, including the pooled LPU sum. Use 193 × 240 radial and angular nodes for full fields and 108 × 96 for prediction folds. For the fixed control only, use `--ghost fine` at Tambora. All comparisons are exploratory. The thinning law and trough penalty were revised after seeing the first results on these cases. The seven surveys were selected for contrasting failure modes.

| Register and declared partition | Paired / offered | Fixed mean absolute ln error | Phase shapes |
|---|---:|---:|---:|
| mazama · BAB LPU DAB UPU CIA | 280 / 280 | 0.821 | 0.778 |
| kikai-akahoya · A0 A1 A2 A3 A4a A4b D | 271 / 285 | 1.017 | 0.414 |
| aira-osumi · AT1 AT3 AT4 | 136 / 170 | 0.670 | 0.659 |
| taupo-232 · Y1 Y2 HaA–D RnA–F RnG1–3 Y5base Y5main | 954 / 998 | 1.489 | 0.696 |
| tambora · F1 F2 F3 F4 F5 SU_F5 F6 fine | 127 / 129 | 1.077 | 0.794 |
| b-tm · P1 P2 | 7 / 25 | 0.942 | 0.262 |
| vesuvius-1631 · main late_ash | 91 / 91 | 0.699 | 0.683 |

Mean absolute log error fell from 1.192 to 0.669. Within a factor of two, 653 versus 1,322 of 1,866 paired readings. The candidate abstained on 112. Taupō contributes over half. Separately, 38 versus 77 of 157 paired minima were met, 2 versus 13 of 84 ranges and 25 versus 30 of 38 ceilings. The whole-sequence scores are identical by design. On an outer-quarter holdout (at or above the 75th percentile of unique radii), individual error changed from 0.876 to 0.513 on 316 of 349 measurements. Package error fell from 0.793 to 0.437 on 24 of 29. One of two package ceilings now fails.

After revision, withhold three sectors together, bearings [0°, 30°), [120°, 150°) and [240°, 270°) clockwise from grid north. Phase error fell from 1.125 to 0.494 on 452 of 454 pairs but **rose** at Mazama (0.467 to 0.719, 94 pairs) and Millennium (1.595 to 1.654, two pairs). These overlapping tests expose the cost of parsimonious extrapolation. They cannot establish transfer to a new eruption.

### Geological review

Inspect all modeled levels from 0.1 cm, 0.25 cm and doubling from 0.5 cm, in full, regional and proximal frames. For 33 units and two hypothetical lobes, 261 paired resolved levels had 103 versus zero inward turns of 20° or more at the [2% scale](contour-naturalness.md), including 12 versus zero at 45°. Five multiple-loop levels became single. Convexity explains much of this. Across all pooled LPU levels, inward turns of 45° dropped from seven to zero at 2% but rose from seven to eight at 5%. The broad saddle remains. Ten unsupported units have no candidate map. Doubling mesh resolution changed each mapped volume by less than 0.1%.

* Mazama UPU eastward reach at 0.1 cm contracts from 1,974 to 648 km. The eastern and northern LPU hypotheses separate cleanly. Their division and extrapolated peaks remain uncertain.
* Kikai–Akahoya loses a shared westward lobe. A3 has only nine readings. Taupō loses a repeated southeastern shoulder, but several ash contours are very round and Y5main has only minima. Tambora F1–F4 retain westward dispersal. Their combined 3.47 km³ leaves most of the 48.61 km³ sequence unresolved.
* Aira AT1 turns east. Only AT1 supplied paired measurements in the spatial test. At 0.1 cm AT4 contracts from 5,579 km in the [first trial](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6783687e7b97d7c6db23a1fd3b40b7370ec15d61) to 3,739 km, still well beyond observations reaching 906 km. Millennium's dominant modeled volume switches from P2 to P1 across these trials. P1 reaches a calibration bound and extends 1,884 km against 43 km of direct support. Vesuvius main points east but extends 355 km from a 24 km survey. Withhold publication.

### Could most of the fallout be co-ignimbrite ash?

At [Mazama](../../data/audits/Mazama/PHASES.md), the five mapped components give 39.64 km³ against 105.61 km³ bulk fallout. A majority would require over 52.81 km³ of airborne co-ignimbrite ash, about 80% of the 65.97 km³ difference if the mapped component estimates stand. The subtotal is below half the reported thickness at 41 of 45 complete, measured undifferentiated sections beyond the direct data. This is consistent with substantial missing fallout. The volume of ground-hugging ignimbrite alone cannot determine the airborne fraction.

A follow-up by distance finds 173 undifferentiated sections beyond 123 km (rounded). At 250 km and farther, the mapped sum falls below half at **all 37 measured beds** and below half the low endpoint at all 26 additional positive bounds. Across the full distal set the mapped sum exceeds one of 99 upper limits, the sequence exceeds nine. Ceilings cannot establish a local deficit. These are fitted-site discrepancies. At Newberry only the 3 cm vitric cap provides an assignable conditional co-ignimbrite minimum. The 7 cm bed beneath it could mix sources. The [Mount Bachelor contact](../../comparisons/phase-fields/mazama/CONTACTS.md#mount-bachelor) is disputed.

Changing the split bisector over 45°, 60°, 67.5°, 75° and 90° leaves 65.13–65.98 km³. Reducing each calibrated outer log slope by 20% without refitting leaves only 52.43 km³, just below the majority threshold. Mean absolute log error on 280 fitted phase measurements barely changes (0.345 to 0.346) and the subtotal still undershoots half the observed thickness at 39 sites. Halving those slopes overshoots the entire sequence by 68.48 km³. These are sensitivity checks, with no probabilities attached.

[Aira](../../data/audits/aira-osumi/PHASES.md) provides a check with actual stratigraphy. Under the interpretation of [Kawai and Miyake (1999), Table 1](https://doi.org/10.5575/geosoc.105.597), later AT3 + AT4 ash accounts for at least 85.7% of thickness in each of ten complete sections with all three certain labels, allowing for component ranges and ceilings. Masking AT3 and AT4 attributions while preserving section constraints leaves 228.19 km³ unresolved. With labels, those fields sum to 223.52 km³ and all mapped fields exceed the sequence by 1.83 km³. The shared volume constraint favors agreement.

With those labels hidden, the local discrepancy fraction `1 − AT1 / sequence` exceeds 50% at all ten sections, yet falls within the observed values or ranges at only two. With labels, `(AT3 + AT4) / (AT1 + AT3 + AT4)` falls within them at five. This compares fitted sites with preserved stratigraphy. Local proportions do not establish a regional volume fraction or a transferable Mazama prior.
