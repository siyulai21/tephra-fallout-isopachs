# Why do the incomplete sections matter?

Exploratory follow-up, 18 December 2026 UTC. The [release comparison](README.md) has already shown a large change from excluding the six minima. The initial reference integral is 0.04600 km³. The accelerated complete-section fit gives 0.08943 km³. Omitting site 62 alone gives 0.04557 km³. We also know the first polar, site 45 and generic vent results, station geometry and published field interpretation. This follow-up can diagnose a sensitivity. It cannot validate a correction.

## Test fixed before the two intermediate fits

Split the six minima by the maximum radius of the 31 complete sections (including intervals). Use the [37 registered rows](../plan.csv), the Main Crater vent and the [released fitting convention](../../../../docs/methods/reported-minimum-fitting.md). At fixed complete sections add or omit each group in a two-by-two comparison. Keep all other inputs and settings the same as in the accelerated fit. Use the original survey order. No predictive tests or selection of a new preferred input.

| Group | Sites | Radial coverage |
|---|---|---|
| Inner | 46, 47, 62 | Within the complete survey radius |
| Outer | 52, 53, 66 | Beyond that radius |

For each group calculate the change in the median-map integral from omitting it, once with the other group present and once without. Attribute half of the interaction to each by averaging those two changes. If both changes are positive and the average accounts for more than half the total increase, call that group the principal contributor. Report all four contrasts and any dependence on omission order. A geographic split also changes depth, direction, exposure and the set of repaired sites. It cannot identify a causal effect of distance.

Independently of the group result, locate the volume change. Integrate the four maps on the same equal-area annuli, cut at the outermost complete site and the outermost principal site. Use the exact unscaled chart radii, with extra quadrature boundaries at 3, 30 and 300 km. If more than half of the total increase falls beyond even the principal observations, interpret it mainly as a change in extrapolation. Otherwise report the partition without that conclusion.

Use the standard two global quadrature orders and seeds. Check regional diagnostics, mode and training identities. Require less than 1% change in each of the three band integrals on refinement and agreement of the two endpoint totals with their signed study fits to 0.1%. Check each majority on both grids. Retain failures and qualify any affected inference. Compare site 38 and the geological limits in the original study regardless of the result.
