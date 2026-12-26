# Distal continuation in Steered Phase Shapes

[Exponential map continuations without a volume target](phase-exponential.md)

**Two independent experiments.** Use the [steered fit](phase-transport.md) as the control. Neither switch changes the default or the published reconstructions. The section reconstruction still provides the scalar volume reference. Its contour geometry does not set a phase shape.

```sh
tephra-isopachs joint tambora --phases F1 F2 F3 F4 F5 F6 SU_F5 --from-sections \
  --phase-shapes --phase-flanks --phase-transport --unresolved-ash \
  --excess-continuation --phase-core --output results/tambora-continuation
```

## How much of the unassigned volume is extrapolation?

Keep the mapped fields fixed. The **free excess** follows section observations conditional on that subtotal. **Closure** refits the unassigned shape while allocating the remaining section budget. Their agreement is a sensitivity measure. Neither volume is a measured ash volume or a diagnostic of co-ignimbrite origin.

Split each Earth integral at the largest equal-area chart radius of **all sections**. Insert a ring there by linear interpolation in log thickness. Compare the signed exterior difference with the signed total difference, since absolute log ratios do not add across regions. This circle describes survey extent only. There can be angular sampling gaps inside it.

`--excess-continuation` adds [a third scenario](../../src/empirical_isopach/models/unresolved_ash.py) without replacing either control. Set R at the farthest **positive excess** in the scored constraints, including positive lower endpoints of ranges and minima. A mapped-only cap or an upper limit cannot extend R. Evaluate the original observation operators and abstain under the existing support and budget rules.

* Let f be the fraction of the free unassigned volume outside R. Set the added exponent b to twice the fraction of the way from f = 0.25 to 0.50, clipped to [0, 2].
* For u = max(0, ln(r/R)), subtract b × (u − 0.1 atan(10u)) from log thickness. Value, slope and curvature meet smoothly at R. At full strength the asymptotic extra inverse-square decay offsets area growth per log radius. This is an extrapolation assumption. It neither sets thickness to zero nor uses the closure target to determine the exponent.
* The change cannot increase thickness. It preserves the analytic fit at all positive excesses and the angular ordering on each ring. Coarse saved grids interpolate across R. Use `Scenario.log_cm` for point prediction and the saved grid for integrals.

Compare `unresolved_excess_log10_cm`, `unresolved_continued_log10_cm` and `unresolved_closure_log10_cm` in `fields.npz`. Choose at most one to combine with the scenario mapped subtotal. Never add any of these to the sequence map. The review gives both radii, exterior mass, fitted volumes, section predictions and contour diagnostics. No excess field has direct observations.

## Narrow plumes

`--phase-core` tests the [moving crest correction](../../src/empirical_isopach/models/phase_core.py) on directly supported units. For one complete survey use `phase_budget.fit_single(data, latitude, training_volume_km3, transport=True, core=True)`. Keep reported minima at their thresholds. Omit `core=True` to reproduce the steered control. Do not split the survey into invented phases.

1. Start from accepted steering with angular zoom ≥4. Beyond the median positive radius s, look within 1/zoom radians of the fitted pole. Require 16 distinct uncensored positions and at least four positive residuals each below and above 1.6s. Use median log readings at coincident positions.
2. Estimate a signed log residual around 2s, with Gaussian width 0.3 in log radius and a circular weight exp((cos Δ − 1) × zoom²). Clip residuals at ±1.5. Divide the weighted sum by one plus the squared norm of the weights. Require the sum to exceed ln(2) times the square root of that denominator. This regularizer is heuristic. Limit the gain to ln(1.5).
3. Follow the **height** of the steered crest on 129 log radii and 201 forward bearings, interpolating with a cubic spline. Round the top by reducing small log deficits below this height. Allow extra thickness as the crest drops past 80% of its value at s, fading beyond 2s. Both effects attenuate off the crest. Fade half the rounding with the same radial window to avoid blunt outer ends. The transform increases strictly with the original log thickness at fixed radius. It preserves the turning axis and cannot create a second angular maximum.
4. Reject a correction that fails to improve the original robust event loss, including ranges and upper limits, or fails the original peak and indentation screen. Then recalibrate as usual. Review final volumes, radial reversals and tips separately. An unchanged score may reflect abstention.

## Development checks on 8af3ff8b

These data informed the model. Use the [earlier split and sensitivity rules](phase-transport.md#development-evidence). Refit after removing whole positions. Use natural logs, paired measured rows and distance outside each bounded event. Tests on individual surveys and comparisons between dependent volume scenarios answer different questions.

* **Coverage.** Across 58 one-field surveys (6,535 rows, five threshold sensitivities) and 58 registers (9,995 rows), 111 of 258 named units map in 33 registers. Counting Mazama's two hypotheses separately gives 112 components. All 942 named and hypothetical component levels are unchanged, as are 57 one-field fits including Aso-4. The core only activates at Mount St. Helens on full data. Mean absolute log volume difference against the scalar reference across the one-field fits changes from 0.067 to 0.068. This comparison includes a budget constraint.
* **Unassigned fallout.** In 9 of 10 cases with an initial factor-of-two conflict, more than half the signed difference lies outside the survey circle. Over all 18 eligible registers the mean absolute log volume gap falls from 0.785 to 0.283. Four remain unchanged. The one remaining factor-of-two conflict is Ilopango (9.62 vs 3.75 km³), with only 15% of the original discrepancy outside. Tajogaite reverses sign (0.367 to 0.033 vs 0.067 km³). Avoid inferring an offshore limit. Refine 193 × 240 to 385 × 480 nodes. Continued volumes move by <0.2%. The Campanian inward bend and Millennium tip remain.
* **Prediction.** On the earlier seven-register panel the outer-quarter measured error changes from 0.807 to 0.806 (41 of 110). Stronger simple tapers reached 0.823. The 58 paired upper limits improve from 0.086 to 0.031 but 18 paired ranges worsen from 0.400 to 0.573, particularly Mazama. Spatial error is 1.069 either way (163 of 187). Concealed beds at Minoan and Pollena are unchanged. A random fifth across the 18 registers (seed 31415926) gives 0.617 to 0.619 on 174 of 233 measured totals. Only three predictions change. Do not claim improved predictive accuracy from the volume comparison.
* **Mount St. Helens 1980.** Use the whole 213-row survey. On 720 rays the 1 cm radius rises from 436 to 459 km. The number of measured ≥1 cm sites enclosed at 390–440 km rises from two to five of seven. Two thinner sites (0.64 and 0.95 cm) enter as well. The 0.1 cm radius falls from 920 to 890 km. The 2 cm radius falls from 317 to 301 km. Total volume rises from 0.864 to 0.883 km³. The 206-row survey at fd14634c also recovers five of seven.
* **Transfer and shape.** St. Helens measured spatial, rotated and outer errors tie at 1.098, 0.930 and 1.004 because the core abstains. Sector error worsens from 2.604 to 2.724 on four readings. Two grouped random fifths improve from 0.581 to 0.561 and 0.585 to 0.576 (38 each, seeds 31415926 and 20261226). The final fifth (seed 20261227) changes little on 36 measurements (0.594 to 0.593) and worsens on six minima (0.374 to 0.435). The two ≥90° outward turns at 2% of perimeter disappear at 480, 720 and 1,440 rays on the usual levels. A 240-ray view retains one warning. Testing 64 log-spaced levels from 0.095 to 4.6 cm at 720 rays reduces flags from 30 to two near 2.2–2.34 cm. Extending broad rounding toward the vent harmed fit. Retain a narrow correction there.

Keep both switches experimental. Prioritize independent distal transects and constrained ranges, especially across the sea, before adopting either.
