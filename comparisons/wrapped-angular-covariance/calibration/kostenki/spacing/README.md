# Averaging sections at different locations near Kostenki 14

[Design and proof](PLAN.md) · [Source assessment](../SOURCES.md) · [Co-located sections](../README.md) · [Reproduce the comparison](REPLAY.md)

**The reported 1.4 cm still exceeds the 97.5th percentile even if the sections can be anywhere within 1 km of the register point.** The calculated probability of reaching at least that thickness is at most 2.4129%. This holds under the archived fit and the conditional marginal model for each section. It does not establish a 1 km limit on the real locations or a primary depositional thickness.

The [inherited catalogue entry](../SOURCES.md) describes a mean over archaeological sections. Treating the number as a weighted arithmetic mean is a hypothesis. Even the threshold is uncertain if the source rounded to the nearest 0.1 cm. Taking 1.35 cm as the lower end of that hypothetical range, the same high miss holds throughout a 100 m disk. **The original bound left 1.35 cm and 1 km unresolved.** A [post hoc derivative bound](../derivative/) now retains the high miss in that case under the same assumptions. No plausible section layout producing a reversal has been identified here.

![Integration intervals for upper bounds on tail probabilities at three thresholds and four allowed location radii. Eleven lie below 2.5 percent, and the 1.35 cm bound within 1 km lies above it.](spacing.png)

## What the intervals mean

Each entry below is a conservative range for the probability of an arithmetic mean exceeding the threshold. The lower endpoint bounds strict exceedance from below. The upper endpoint also covers an exact tie. Percentages in this table round outward to four decimal places.

| Allowed distance from register point | 1.35 cm | **1.40 cm** | 1.45 cm |
|---|---:|---:|---:|
| Same position | 0.4798–2.4069% | **0.4533–2.3010%** | 0.4290–2.2025% |
| Within 10 m | 0.4795–2.4080% | **0.4530–2.3021%** | 0.4288–2.2035% |
| Within 100 m | 0.4769–2.4178% | **0.4506–2.3115%** | 0.4264–2.2127% |
| Within 1 km | 0.4501–2.5229% | **0.4251–2.4129%** | 0.4021–2.3106% |

The [table](survival.csv) includes the numerical allowance of $10^{-9}$ in probability. The chart instead displays the numerical integration brackets for the upper bound alone. At 1.35 cm and 1 km, even the left integration sum for this bound exceeds 2.51%. Refining that integral would leave the bound above 2.5%. It would take a sharper bound or additional assumptions to resolve the comparison. An upper bound above a cutoff cannot show that any averaging mechanism reaches the cutoff.

## What varies and what stays fixed

All calculations use [Campanian geographic fold 3](../../borshchevo/). The nominal section is report 121 at 39.0358° E, 51.3953° N. The training set and posterior weights stay fixed. The analysis permits any finite number of sections, with positions in the indicated closed geodesic disk and nonnegative weights summing to one, fixed before observing the section values. Positions may coincide.

The [calculation](PLAN.md) conditions on the common log thickness at the register point, including the spatial preservation process. It bounds conditional means and variances throughout the disk. It then applies Jensen's inequality to positive parts of thickness. The resulting limits permit arbitrary dependence preserving the required conditional marginals, including dependence from a shared regional field. For a nonzero disk the proof can combine worst cases from different locations and different values of the common log thickness. One fixed set of sections need not realize them.

To check the scale of position effects, the [24 off-centre probes](probes.csv) use the same single-bed law as the original forecast. At 1.4 cm the eight one-bed exceedance probabilities on the 1 km circle range from about 1.1682% to 1.1742%, versus 1.1712% at the centre. These are finite spot checks. The uniform bound includes every position in the disk and accounts for averaging.

## Verification and limitations

* The additional fit regenerated all 8,192 ordered conditional components at the centre, with the earlier numerical identities unchanged. The [zero-distance integrations](grids.csv) exactly matched all retained digits of the original sums. All 12 comparisons used 2,048 and 8,192 cells. None met the trigger for another refinement.
* The [independent chart calculation](sites.csv) differed from the model coordinates by less than $2.7\times10^{-12}$ km. The direct covariance and model marginal calculations agreed within $4.3\times10^{-13}$ in log mean and $6.2\times10^{-14}$ in log variance. The largest negative slack was about $-4.8\times10^{-13}$ in the centre mean comparison, inside the $10^{-8}$ guard.
* All [96 scalar quadratures](controls.csv) lay inside the monotone sums. These check both signs at three thicknesses and four radii for the largest weight in each of four represented noise, spatial fraction and correlation-length groups. The [receipt](receipt.json) records no warnings. The inequalities are real-arithmetic results evaluated with ordinary floating-point checks.
* The test retains the archived finite posterior approximation and excludes variation of the vent, movement of training sites and selection of sections by the observed deposit. The extent of reworking, the actual statistic and the individual excavation locations remain unknown. No additional independent field validation follows from this reuse of a known forecast error.
