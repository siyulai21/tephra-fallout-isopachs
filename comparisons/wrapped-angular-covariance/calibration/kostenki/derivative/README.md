# A sharper bound for the unresolved Kostenki spacing case

[Amendment and proof](PLAN.md) · [Original spacing results](../spacing/README.md) · [Numerical replay](REPLAY.md) · [Source assessment](../SOURCES.md)

**The tail probability at 1.35 cm is at most 2.45713% when sections may lie anywhere within 1 km of the register point.** This is below 2.5%, so the revised bound retains the high miss even under this combination of hypothetical location and rounding allowances. The conclusion uses the historical finite posterior approximation and the conditional section model of the [original calculation](../spacing/PLAN.md).

This is a post hoc check of the **one unresolved comparison** among twelve. Its selection followed inspection of the original results. The initial estimate and classification stay in [the first table](../spacing/survival.csv).

| Probability bound at 1.35 cm within 1 km | Lower limit for strict exceedance | Upper limit including a tie | Decision |
|---|---:|---:|---|
| Original geometric bound | 0.45018% | 2.52281% | Open |
| Sharper derivative bound | 0.46644% | 2.45713% | High |

The displayed percentages round outward after the numerical allowance. The earlier high endpoint measured how little the previous upper bound ruled out. It never showed that a particular averaging mechanism could attain 2.5%. By monotonicity in the threshold, the new upper limit also applies throughout a hypothetical rounding range of 1.35 to 1.45 cm.

## What changed?

The probability model, training sites, 8,192 weighted posterior entries and 8,192 integration cells stay fixed. In the original geometric estimate, a small change in probe location could move the regional basis vector by up to 0.006227 in Euclidean norm. Matched sine and cosine pairs make the radial and transverse derivatives orthogonal. Taking that constraint into account reduces the uniform limit to 0.002233. The [new proof](PLAN.md) uses this property only for the unconditioned regional basis. The conditional calculation retains the full correlation with the local process.

The [limit table](limits.csv) shows how this tightening propagates. For example, the weighted average bound on the change of the conditional log mean falls from 0.03107 to 0.01341. The numerical bracket for the upper probability limit itself is [2.44506% to 2.45713%](survival.csv), including the outward allowance. This bracket is distinct from the range for a typical arithmetic mean.

## Checks and interpretation

* All [384 derivative checks](derivatives.csv) passed. The maximum discrepancy against centred finite differences was below $1.14\times10^{-12}$ per km. The normalized analytic inner products were within $3.16\times10^{-17}$ of zero. The largest analytic norm at the sampled points was 95.46% or less of its upper bound.
* Each of the [eight adaptive integrals](controls.csv) lay inside its monotone brackets. All [eight one-bed probes](probes.csv) on the 1 km circle satisfied the updated limits. Their exceedance probabilities range from 1.2261% to 1.2325%. The [receipt](receipt.json) records no warnings. These are floating-point checks of real-arithmetic inequalities.
* The result allows arbitrary fixed nonnegative averaging weights summing to one, finite section counts and the prescribed conditional marginal laws. The location and averaging assumptions have not been verified for this excavation. It does not establish how much of the reported material was primary fallout.
* The [unscreened comparison](../unscreened/PLAN.md) concerns co-located sections. This derivative check does not extend its simulation bounds to other positions.
