# Can a complete section constrain the reach of a named bed?

**Experimental option for [joint Steered Phase Shapes](joint-sps.md).** A 10 cm undifferentiated section constrains the local **sum**. If several complete logs are thinner than the model predicts on one flank, the model can retract a named bed that contributes there. A phase with negligible predicted thickness has little leverage. This is conditional evidence about existing lobes. The section cannot establish a new phase identity, a missing transport direction or the origin of unresolved fallout.

## Interpreting the register

1. Start from the published joint procedure, including the correction of unassigned geometry by complete sections with and without positive differences. Keep those seeds and that shape fixed for the named step. Refit all amounts afterwards.
2. At each intact SectionID remove a directly accounted package from both the observation and the prediction. For example, 8 cm of A and 2 cm of unresolved ash constrain the remaining fields to 2 cm even when fitted A is only 5 cm. Remove both Mazama lower pumice lobes together. Sum remaining disjoint endpoints in cm. With no named assignments this recovers the entire section. Preserve intervals, upper limits and minima. When all beds are accounted for, penalize additional ash smoothly as log(1 + extra / accounted upper thickness).
3. With an unassigned field, use both sides of the remaining interval. Without one, missing phases could explain a deficit. Only a finite ceiling can constrain the named subtotal through this step. A partial log cannot supply such a ceiling. Its bed constraints and section lower bound still enter joint calibration.
4. Use resolvable groups as sums, alternative attributions as mixtures and guaranteed overlaps as bounds under the existing [operators](joint-sps.md#using-the-phase-register). Use relative log thickness between directly measured packages at the same section, even in partial sections. Centering cancels any common multiplier. Direct observations also resist deformation. Do not repeat their absolute scores in the proposal. Coordinates group visits for weighting and agreement. Evidence identifiers, sites and references carry provenance. They do not quantify precision.

## Acceptance

Linearize the log of each relevant sum using the local component fractions. Solve jointly for temporary amounts and five smooth radial adjustments per named component (constant and the first two angular harmonics). On the SPS mesh, shift log radial odds by at most log(1.5), tapered by 4u/(1+u)² where u is radius divided by the median positive observation radius of that component. Keep vent and domain edge fixed. Check strict radial ordering.

Sum each coordinate's contributions before shrinking the step. For a given component, with site contributions vᵢ to the coefficient vector, multiply the vector by max(0, 1 − Σ‖vᵢ‖² / ‖Σvᵢ‖²), taking zero when the denominator vanishes. The numerator is the expected squared length under independent random sign changes. A single location cannot redirect a bed on its own. This is a stability heuristic.

Rebuild support, area ranks and segmented exponential tails. Discard temporary amounts and recalibrate on the original observation model with the same soft volume constraint when available. Compare the exact joint loss including a half squared coefficient penalty. The contrasts and remaining thicknesses guide a single proposal and never enter the final likelihood as extra readings. Retain the entire previous model if an anchor fails, loss fails to improve, a candidate contour loses its single vent loop or a bend count increases. Test candidate display levels plus 0.1, 0.25 and 0.5 cm where present, against the same thickness in the starting field. Compare inward 20° and 45° bends and outward 90° tips separately at 1%, 2% and 5% of perimeter. Check individual fields, pooled beds and sums.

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

For the last test retain only the combined thickness or bound of each selected complete stack and withhold other logs at the same coordinates. Seventeen eruptions yielded scorable measured beds. Removing the direct geometry contribution of undifferentiated logs raised error from 0.672322 to 0.673778 before the contour safeguard. The totals trial did better on hidden beds but worsened outer-quarter package predictions. Across the 25 multi-package cases alone, spatial package error changed from 0.871998 to 0.869976 and distal error from 0.764755 to 0.764115.

**Limits.** In the outer quarter, package error improved for three eruptions and worsened for six. Upper-limit loss increased from 0.125181 to 0.126019 on 40 distal packages. The largest spatial package regression was at Sakurajima–Satsuma (+0.00913). The measured gains are small, and the same catalogue informed development and follow-up tests. These comparisons provide no independent validation of the inferred phase split.

**Maps.** Nineteen fits changed. Eighteen had no coherent step, five failed the loss test and two retained the earlier geometry after new bends appeared in the pooled Mazama LPU and Novarupta subtotal. Finer meshes confirmed the bends. Review covered 222 layers at full, regional and near-vent scales. All 1,824 combined level checks had a single vent loop. The display and thin checks overlap at 81 levels. Counting each layer and thickness once leaves 1,743 distinct loops. Both fits recorded 212 bend flags across scales after deduplication, including 33 on named fields (231 and 34 counting both check sets). Existing concerns remain, including the Askja D tip, the westward extent at Kelud and unsampled offshore tails. The largest relative volume change was −2.70% at Cordón Caulle. At Aira, the largest northward contraction of AT4 at 2 cm was 34.5 km on the calibrated segmented map (844.5 to 810.0 km in projection). The underlying shape alone suggested a 58 km retreat. The joint volume fell only 0.99%.

## Reproduction

Run in a fresh destination. The CLI fits the reference from the supplied register. For a matched full-data publication comparison supply the corresponding published reference volume to `fit.assemble` only on the full table. The default procedure and catalogue are unchanged.

```sh
python -m empirical_isopach.joint_sps b-tm --output results/new-named --named-reach --validate --maps
```

The option restricts comparisons to segmented tails and includes one-package cases. The CLI runs spatial blocks and the outer quarter. The additional stress tests used seed 20261227, selecting every fifth shuffled unique site, the central quarter of ordered bearings after the widest gap, and two alternating groups of shuffled sites with complete stacks containing at least two certain readings. See [implementation](../../src/empirical_isopach/joint_sps/named_geometry.py) and [tests](../../tests/test_named_geometry.py).
