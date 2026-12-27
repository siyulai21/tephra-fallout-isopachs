# Can a complete section constrain the reach of a named bed?

**Optional [joint SPS](joint-sps.md) experiment.** Intact undifferentiated sections constrain the sum. Consistent overprediction on a flank can retract the named beds contributing there. Thickness alone cannot identify an unknown phase.

## From sections to geometry

1. Start from the published joint fit. Keep the unassigned seeds and shape, already constrained by complete sections with and without excess.
2. Remove each directly accounted package from both sides of a complete log. If 8 cm of A accompanies 2 cm of unresolved ash, the remaining fields have a 2 cm target even if fitted A is only 5 cm. Remove both Mazama lower pumice lobes together. Sum unmatched intervals in cm with their original limits. If all beds are allocated, score extra ash as log(1 + extra / accounted upper thickness).
3. With an unassigned field use both ends of the remaining interval. Without one, missing ash could explain a deficit, so only a finite ceiling guides named reach. A partial log supplies no ceiling on the sum. Keep its bed constraints and section lower bound in calibration.
4. Resolve groups, alternative attributions and guaranteed overlaps through the [existing operators](joint-sps.md#using-the-phase-register). Contrast directly measured beds within each log, including partial logs. Centering log residuals cancels a common multiplier. Direct readings resist deformation without repeating their absolute scores. Group visits by position. Keep identifiers and citations for provenance.

## Acceptance

Linearize each log sum using local component fractions. Solve for temporary amounts and five smooth radial adjustments per named component (constant and first two angular harmonics). Shift log radial odds by at most log(1.5), tapered by 4u/(1+u)² for radius divided by the median positive observation radius. Fix the vent and domain edge and check ray ordering.

For site contributions vᵢ to each coefficient vector, shrink it by max(0, 1 − Σ‖vᵢ‖² / ‖Σvᵢ‖²), using zero for a vanishing denominator. The numerator is the expected squared length under independent random sign changes. This heuristic prevents a lone site steering an entire lobe.

Rebuild support, area ranks and segmented tails. Refit all amounts on the original likelihood and soft volume prior. The remaining thicknesses and log contrasts guide one proposal without adding observations. Retain the original fit if any anchor fails, the loss including a half squared coefficient penalty fails to improve, a contour loses its single vent loop or a bend count increases. Compare candidate display levels and 0.1, 0.25 and 0.5 cm where present against the same thickness on each original field, pooled bed and sum. Test 20° and 45° inward bends and 90° tips separately at 1%, 2% and 5% of perimeter.

## Development comparison

[Input revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8f0c97e134a3935d5bf023a91ef84248ce45144f) included 8,677 readings in 44 eligible eruptions. There were 2,534 complete sections, 1,517 containing undifferentiated ash, 130 combining directly represented and other readings, and 803 partial sections with at least two represented readings. Categories overlap. Twenty-five eruptions had multiple mapped packages and 19 had one.

Mean absolute natural-log errors on paired measured observations follow. Smaller is better. The totals trial used intact unresolved totals directly for reach with no separate allocation of known beds. The combined trial uses the procedure above. Refit support, components, unassigned ash and the single-field reference from training data in each split.

| Target | Withheld | Matched / eligible | Published | Totals trial | Combined |
|---|---|---:|---:|---:|---:|
| Package | Spatial blocks | 4,376 / 5,118 | 0.855950 | 0.854727 | 0.854229 |
| Section | Spatial blocks | 1,936 / 2,071 | 1.005410 | 1.004912 | 1.005264 |
| Package | Outer quarter | 761 / 828 | 0.718297 | 0.718642 | 0.717840 |
| Section | Outer quarter | 673 / 673 | 1.811893 | 1.810146 | 1.810176 |
| Package | Central angular quarter | 1,250 / 1,431 | 0.534808 | 0.533462 | 0.533519 |
| Section | Central angular quarter | 492 / 509 | 0.614020 | 0.613845 | 0.613703 |
| Package | Interleaved sites | 927 / 1,044 | 0.474970 | 0.473747 | 0.474317 |
| Section | Interleaved sites | 417 / 424 | 0.628164 | 0.626528 | 0.627703 |
| Package | Identities and bed values only | 526 / 731 | 0.674807 | 0.669939 | 0.672322 |

The last test hid all bed assignments and values at selected sites but retained each combined thickness or bound. Seventeen eruptions supplied scorable beds. Removing the direct influence of undifferentiated sections on geometry raised error from 0.672322 to 0.673778 before the contour safeguard. The totals trial recovered hidden beds better but worsened distal predictions. For the 25 multiple-package cases alone, spatial package error fell from 0.871998 to 0.869976 and distal error from 0.764755 to 0.764115.

**Limits.** Distal package error improved in three eruptions and worsened in six. Upper-limit loss increased from 0.125181 to 0.126019 on 40 distal packages. Sakurajima–Satsuma had the largest spatial package regression (+0.00913). The same catalogue informed development and follow-up tests. The small gains need independent validation.

**Maps.** Nineteen fits changed. Eighteen had no coherent step and five failed the loss test. New bends on the pooled Mazama LPU and Novarupta subtotal persisted on finer meshes, so both retained their original fits. Review covered 222 layers at three scales. All 1,824 checks showed one vent loop, with 1,743 distinct loops after removing 81 repeated levels. Both fits had 212 bend flags after deduplication including 33 on named fields. The Askja D tip, Kelud footprint and offshore tails remain uncertain. The largest relative volume change was −2.70% at Cordón Caulle. Aira AT4 retracted 34.5 km near north at 2 cm (844.5 to 810.0 km on the calibrated map) versus 58 km for the underlying shape alone. Joint volume fell 0.99%.

## Reproduction

Run in a fresh destination. The CLI fits the reference from the supplied register. For a matched full-data publication comparison supply the corresponding published reference volume to `fit.assemble` only on the full table. The default procedure and catalogue are unchanged.

```sh
python -m empirical_isopach.joint_sps b-tm --output results/new-named --named-reach --validate --maps
```

The option restricts comparisons to segmented tails and includes one-package cases. The CLI runs spatial blocks and the outer quarter. The additional stress tests used seed 20261227, selecting every fifth shuffled unique site, the central quarter of ordered bearings after the widest gap, and two alternating groups of shuffled sites with complete stacks containing at least two certain readings. See [implementation](../../src/empirical_isopach/joint_sps/named_geometry.py) and [tests](../../tests/test_named_geometry.py).
