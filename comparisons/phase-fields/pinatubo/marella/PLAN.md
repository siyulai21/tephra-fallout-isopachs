# Can the mapped Pinatubo field account for a new Marella section?

**18 December 2026 UTC, design before these predictions.** Begin at `c91544d281076a596eb21e624b75cf55b92fc2ff`. The director has seen the 1991 survey, site readings in the southwest, earlier studies, the published reconstruction and the additional field paper. Two readers have separate assignments on the paper. Another is checking the geographic screen from the locality ledger. This is a development diagnostic. The additional report may share a locality or a survey lineage. It provides no independent validation test.

## Evidence

[Rosi, Paladio-Melosantos, Di Muro, Leoni and Bacolcol (2001)](https://doi.org/10.1007/s004450000118), pp. 550–556, 560, describe section 3 on the southwest side about 12 km from the crater. They report 28 cm of climactic fall C, seven 4 cm intervals and a reworked upper cover. Check the contacts and sample order. Treat 28 cm as a preserved thickness. Test 31 cm separately as a hypothetical restoration of 3 cm of loss. The nearby estimate does not prove loss at the site. Do not add A, B, D, surges, flows or any other section to this reading. Do not infer an exact location from thickness or assign any new observation to a fit.

| Source | SHA-256 |
|---|---|
| Rosi et al. PDF, 18 pages | `fda8cbf927d2279b4ccf0366c9ec1d8d05293a06270feade30f3dcf7106c8283` |
| [Localities](../../../../data/audits/Pinatubo-1991/reaudit/localities.csv) | `3c4e2992297c6fa95f029e18f1b127313bea26f8f1e1067791548927e59bcab0` |
| [Reported](../../../../data/inputs/pinatubo-1991-layer-c-field-review-reported.csv) | `2f895e0a143a0097a651cd25458059eff7c1b4e939ac70193b2b64a53ef4e8e8` |
| [Fitting](../../../../data/inputs/pinatubo-1991-layer-c-field-review-fitting.csv) | `f2726bad82f67bfc76cb74c83e6fa2499b36d9a25cfcc04e7cb9626a1d292aed` |
| [Posterior](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/pinatubo-1991-layer-c-posterior.npz) | `2a361ff85d91ed1cff9d71a8a8ce16249914347a1a75902741b08018c84de022` |
| [Report](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/report.json) | `19b5708a6b56cb5009e14ddc8db18c688673f38d0bb004fc3ecc752b7833a27f` |

## Geographic comparison

Use WGS84 geodesics around the registered vent. The paper locates the eruptive source near the pre-climactic dome. Its crater reference need not equal the catalogue origin. Use three deliberately nested windows, inclusive on both axes. These are sensitivity choices for words in a field account. Neither a probability distribution nor a georeferencing claim is intended.

1. Nominal southwest sector, 11–13 km, 202.5–247.5° clockwise from north.
2. Expanded sector, 10–14 km, 195–255°.
3. Withholding region, 8–16 km, 180–270°.

Inventory all 235 registered positions. Keep all nearby IDs and source qualifiers, including co-located or potentially related reports. Compare the full fit with removing both nominal candidates (K-27 and P7-091), then all eight records in the outer window (also K-28, P7-093 through P7-097). Recompute directional support, screening and bound integration on retained observations alone. Keep the published point policy for the remaining minima. As a distinct check predict the eight excluded observations from the outer removal. Show measured-bed and minimum results separately. Verify by changing withheld values while preserving IDs and coordinates.

## Decision and precision

At grid nodes report the regional median in cm, the median of a new bed reading in cm and the probability of a reading at least 28 or 31 cm. Include local scatter in bed predictions. The new measurement has no supplied instrument error. Report ranges across nodes. Do not average over an invented location law. If the chance of reaching 28 cm stays below 0.05 at every nominal node under all three treatments, prioritize a regional underprediction. If it exceeds 0.95 throughout, investigate the converse only for the exact-reading interpretation. A failed threshold or reversal under changes of location, loss or training makes the explanation conditional. Flag a median response of 20% or more to group removal for further study.

Use the default wrapped likelihood, two native seeds and powers 12 and 13 for each fit. Compare regular grids with radial increments 1 and 0.5 km and azimuth increments 5 and 2.5 degrees, nesting the full boundary of each window. Compare minima and maxima across resolutions and compare the fine-grid predictions across powers. Require differences ≤0.5 cm in medians and ≤0.02 in probabilities for an unqualified comparison. Check relative effective sample sizes above 0.05 in each population and report the least retained screen mass. Reconcile the full power-12 field against the signed archive on the same grid, aiming at 0.01 cm. Keep warnings and failures. Withhold unsupported conclusions, preserve both levels and refine once if a numerical discrepancy could change the decision. No change of default, fit evidence or survey membership follows directly from this test.
