# Numerical boundary cases in the probe comparison

[Original study](MARGINALS.md) · [Geometry correction](MARGINAL-GEOMETRY.md)

This note follows an input-range check before evaluating the geometric transfers. Preserve every original number. Among the 1,015 archived comparisons, seven packet CDFs exceed one in floating point, by at most $4.0\times10^{-15}$. Three direct full sums exceed one by at most $1.2\times10^{-14}$. These pass the earlier explicit $10^{-10}$ numerical range check. A literal intersection of $[1+\epsilon,1+\epsilon]$ with $[0,1]$ for $\epsilon>0$ is empty. A tiny signed discrepancy at such an endpoint is especially uninformative.

In exact arithmetic the deterministic transfer in [the amendment](MARGINAL-GEOMETRY.md) still applies. For the numerical tables retain the following two versions, using the original packet CDF $q$, estimate $f$, full-law simulation interval $[\ell,u]$ or direct point $[f,f]$, and geometric allowance $W$. All locations, thresholds and draws stay fixed.

1. **Geometry alone.** Preserve $q$ and $f$. Record the endpoints $\ell-W,u+W$ and whether the interval misses $[0,1]$. Where the intersection is nonempty use its two endpoints. Flag as numerically unresolved any empty intersection or packet CDF outside $[0,1]$. For those entries use the vacuous $[-1,1]$ signed and $[0,1]$ absolute limits and no directional decision. Retain the prior decision for audit. These geometry-only labels are diagnostics.
2. **Numerical sensitivity.** Set $\tau=10^{-10}$, the original tolerance. For interpretation allow a change of at most $\tau$ in each reported CDF or interval endpoint independently. Use
   $P=[\max(0,\ell-W-\tau),\min(1,u+W+\tau)]$
   and
   $Q=[\max(0,q-\tau),\min(1,q+\tau)]$.
   Require both nonempty. Use opposite endpoints for the signed range, then compute absolute extrema. For the mass of a central interval use the upper and lower threshold ranges for $P$ with opposite endpoints. Retain the original nominal value 0.95. Use the same role, maximum, mean and contrast summaries as before. For the descriptive plotted centres only, project the two original estimates onto $[0,1]$ before subtraction. Keep the raw estimates in the archived tables.

Verify that no sensitivity decision is stronger than the original unadjusted one. Show any lost decisions, empty intersections and boundary cases. Withhold interpretations depending on separation under the unadjusted arithmetic alone. For the six repeated cases check overlap using the widened $P$ and the repeat's analogous CDF range with $\tau$ and no geometry adjustment. Record the raw point-estimate shifts and component digests too. Retain the original familywise error statement, including the dependence of the repeat and no additional sign claims from it.

This is a stated tolerance sensitivity. It does **not** prove the floating-point implementation achieved that accuracy. The method does not round a true value outside the admissible probability range into a verified observation.
