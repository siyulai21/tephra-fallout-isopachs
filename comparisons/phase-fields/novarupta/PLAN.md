# Do thin ash layers tell us where the entire 1912 deposit is thick?

Development experiment, 19 December 2026. Starting tree `c64d02e550935efb298b2d383e10b493d1b525b2`. The director has seen the observations, earlier endpoint failures, layer reconstructions, first readings and contradictory scales. Freeze before calculating these predictions. No validation set is being opened.

## Evidence and exclusions

Use the Novarupta [survey](../../../data/audits/novarupta-1912/README.md), all primary airfall, cm, within 60 km by ledger distance. Keep the 12 measured totals including provisional scopes and seven exposed minima. Use minima at the stated depth in training and test only for shortfall. Leave the S65 interval out. Preserve the input edition by checking the following SHA-256 digests. The locality ledger at this revision has a suspect S76H link to S7. Ignore `accepted_id` for isolated layers. Use the corrected ledger only after checking other cells.

| File in the Novarupta case | SHA-256 |
| --- | --- |
| reported input | `a8be5e597512a4a9ea3b30680a6f03b797547bba35ab6c7d3e96d0acc8809176` |
| localities.csv | `3bbb0eaff732be01ac1ffeda5cbeed5fa1478b4ec9ae4a8c6de8c55de1215c26` |
| contacts.csv | `25324e6855e899b06dd7bd3778c17bc1052dce85b1a2da6b53dd74f7552f1c66` |
| stations.csv | `06ce66f91f12c0581f78c09fbd8d2673435b8ed8723bf88c41ee102c4f2ced7f` |
| field.csv | `b61c07a09fcd89ba42eb904b34815fac7aa58ccb3c61200dad194cb9b16d5340` |

* Paired readings use the total and any separately resolved E and H from [Fig. 20](../../../data/audits/novarupta-1912/PLATE.md) at S1–7, using the existing cm per point and no rounding. Include PP45 E 9 and H 4, PP25 E 4. The remainder need not have been observed in full. S1–2 scaled bands may be schematic. No zero for any unresolved layer.
* Add the 13 positions from 1992 Table 3a with isolated E or H, including both at S70. Omit S76H throughout because of potential duplication and positional coincidence, irrespective of sample identity. Use the published polar proxies. Keep S37 with S4 and S84 with PP45 in every exclusion. Sensitivity to removing the two possible overlaps entirely.
* Test a disputed **additional training minimum** at 3.5 km, 240°, 99-P-2. Use 230 or 920 cm C–H in separate runs. No B-ig or implicit A–B. This tests scale leverage only. [I–2778](https://doi.org/10.3133/i2778) p. 17 Fig. 2 PDF SHA-256 `ec03efca4cd1f117309c1674e91ec2b8839e3aa15e1e0f670ec1d865ae386063`. [Houghton et al.](https://doi.org/10.1007/s00445-003-0297-7) Figs. 4 and 5 preview images `f50c5c4e42a1dc89d564fbfaf7faaeefae82560ccef2f4f65cb4a720bb58e368` and `46fc27b86703567cd601fa5eba263a7d095b39b2d4a40f41607bbae6f2386971`. Resolve the contradictory scale with field evidence before adopting a value.

## Competing mechanisms

Fine material deposited during and after eruptive breaks could form a relatively uniform blanket decoupled from the coarser units, or share local transport and preservation with them. Represent the deposit as three positive fields, other fallout W plus E plus H. This groups several distinct processes into W. It assumes a thickness exists for each layer even where no boundary is visible.

Let independent standardized Gaussian spatial fields be X, Y and Z. At radius r km, median W is `100 ((1+r)/11)^(-1.5)` cm, E 6 cm and H 8 cm. Add deviations on natural log scale `1.5 X`, `0.65 (ρX + sqrt(1−ρ²) Y)` and `0.65 (ρX + sqrt(1−ρ²) Z)`. These fixed exploratory scales cover large directional contrasts in the rest and a smaller spread for the caps. They are process assumptions, with no assigned observation error. Use ρ = 0, 0.5 and 0.9 and an opposing −0.5. Use common correlation

`0.15 + 0.25 cos(azimuth difference) + 0.40 exp(−d²/(2 L²)) + 0.20 I(same station)`

with d Euclidean km in vent-centred polar coordinates mapped to the plane, L = 8 km. Repeat at L = 3 and 20. No parameter fitting. Compare within each law

1. **Totals** alone.
2. **Paired** adds only the layers resolved at stations with a cumulative reading.
3. **Layers** adds isolated E and H to paired.
4. **Endpoints** adds isolated layers to paired as if complete, summing once at S70. Deliberately wrong scope control.

Project each held log reading linearly on all supplied log observations using their joint prior moments, including within-site dependence. Predict log T for T = W + E + H via bivariate Hermite quadrature in the two log contrasts. Score layer logs separately. These marginal predictors need not add after exponentiation. Retain projected root mean square uncertainties and empirical errors. They provide no calibrated intervals.

## Comparisons and decision

Hold each target and every station within 2 km of it out of training, regardless of readings. Withhold **all** layers and totals there. Also withhold S5–8 together and their 2 km neighbours, testing the same named sections as the earlier endpoint challenge in this smaller domain. Run all four treatments and four couplings for each of these settings, changing one thing at a time from the main test.

* Main, L = 3, L = 20, 5 km buffer, omit S37 and S84, omit all minima and their pairs from training, keep totals but suppress S1–2 splits and set S3 H to 4.5 cm, Cerberus 230, Cerberus 920.
* Keep target sets fixed including isolated layers when omitted from training. Save training identities and contributions by site. Separate measured totals, one-sided minima, isolated E, isolated H and the four-section gap. Report signed log error, mean absolute log error (positive part of log minimum minus log prediction for shortfall), twofold misses and paired changes. Assess extrapolation relative to training totals. Check influential individual sites and leave-one-target-out changes in the comparison. Sites and folds overlap. Do not pool layers with totals or interpret counts as independent trials.

Primary contrast is layers minus paired for measured totals. Advance isolated ash as a useful constraint here if mean absolute log error drops by at least 0.05 (about 5% in geometric factor), a majority of measured targets improve, the four-site gap does not worsen and there is no reversal across the nonnegative couplings or sensitivity settings. Check whether useful layer forecasts coexist with inconclusive total forecasts. A ≥0.05 change in mean error or ≥25% change in any predicted total between Cerberus scales merits renewed source work. Do not change general defaults or treat withheld scores as independent validation.

Check the complete roster, covariance and projection, invariance to changing a withheld reading, direct quadrature or simulation and convergence from quadrature order 40 / total degree 20 to 80 / 40. Require all predicted log readings to agree within 0.001. Refine if needed and report failures before interpreting. Preserve negative outcomes and any protocol changes.
