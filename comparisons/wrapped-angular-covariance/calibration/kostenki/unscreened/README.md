# The Kostenki comparison before posterior screening

[Registered question](PLAN.md) · [Averaging law](../AVERAGES.md) · [Original forecast](../README.md) · [Evidence at the site](../SOURCES.md) · [Reproduce the calculation](REPLAY.md) · [Finer comparator](../refinement/)

**The reported 1.4 cm still lies above the 97.5th percentile.** For one bed, the upper probability of reaching 1.4 cm is 1.16896%. Allowing any finite fixed arithmetic average of co-located sections with the specified conditional marginals raises the limit to 2.28929%. At 1.35 cm, the lower end of a hypothetical nearest-tenth rounding range, that limit is 2.39556%. It stays below 2.5% throughout the range by monotonicity.

These are simultaneous 95% Monte Carlo statements for the full likelihood, conditional on the fixed inputs and model and subject to the numerical checks below. They cannot determine the statistic used by the excavation team, the spread of the sections, the extent of reworking or the initial fallout thickness. The exercise revisits a known forecast error on one geographic fold.

## What changes when the whole mixture is included?

The full law $P$ uses all 225,792 original labels with the joint likelihood of 118 point and 12 bounded training reports. The estimate includes uncertainty from the twelve latent readings. The historical approximation $Q$ retains 2,899 labels and represents the conditional law by 8,192 weighted entries. Both retain the original policy of using 31 reported minima as point observations. Their difference combines the numerical choices between the full joint target and that finite approximation. No individual screening or sampling step is isolated by this comparison.

| Quantity | Thickness | Full law $P$ | Archived $Q$ | $P-Q$ in percentage points |
|---|---:|---:|---:|---:|
| Upper limit for averages | 1.35 cm | 2.37751–2.39556% | 2.39477–2.40685% | −0.02933 to +0.00079 |
| Upper limit for averages | 1.40 cm | 2.27185–2.28929% | 2.28888–2.30096% | −0.02910 to +0.00041 |
| Lower limit for averages | 1.40 cm | 0.44476–0.45061% | 0.45337–0.45351% | −0.00874 to −0.00276 |
| One bed | 1.40 cm | 1.15852–1.16896% | 1.17120–1.17121% | −0.01268 to −0.00225 |

The [comparison table](comparisons.csv) retains unadjusted and decision ranges. These displayed endpoints round outward. Each upper- or lower-limit row brackets a **single extremum** over dependence structures and counts. A particular mean need not have a probability inside either row by itself. At 1.4 cm, its strict exceedance probability is at least 0.44476%, and its chance of reaching or exceeding the report is at most 2.28929%. Those inequalities retain their distinct treatment of ties.

The full one-bed probability and the lower extremum for averages are strictly smaller under this calculation. **Neither upper-extremum difference has a resolved sign.** At 1.35 cm, the upper endpoint under $P$ is about 0.10444 percentage points below the high-miss cutoff, while remaining about 0.00078 points above the lower integration endpoint of the corresponding $Q$ limit. These comparisons ask different questions. The original quadrature brackets on $Q$ remain unchanged.

For [the one-bed rounding check](decisions.csv) an analytical bound using the minimum independent log standard deviation and the upper estimate at 1.4 cm gives at most 1.80525% at 1.35 cm. This bound and the averaging comparison use the same marginal predictive law. The calculation concerns co-located sections. The [spatial sensitivity](../spacing/README.md) instead considers different locations under the archived approximation. Neither result combines both changes.

## Sampling precision and checks

* Every [covariance and shape label](groups.csv) contributed to the proposal construction. The fixed 1,048,576 pairs of draws sampled 1,756 distinct labels in 39 of 256 covariance groups. A label absent from a finite sample can have positive mass. The mean ratio between joint-event importance weights and their envelopes was 0.9967634. There was no underflow among sampled ratios.
* The observed dispersion $D(\hat t)/B$ ranged from 0.0000662 to 0.000929. At 1.35 cm the raw simultaneous interval width was 0.01805 percentage points. The [sample-size scenarios](planning.csv) were planning calculations. Their assumed dispersions are not upper bounds on the actual variances.
* The [run record](fit.json) reports 101,483 underflows in normalized binary64 proposal probabilities and 53,173 in the extended calculation. A total of 200,986 binary64 cumulative bins for individual labels had zero width. Their summed probability in the extended calculation was about $4.31\times10^{-14}$. The summed absolute discrepancy of all increments was $5.29\times10^{-13}$ or less. The conservative CDF sensitivity of $2.65\times10^{-9}$ or less fits inside the $10^{-8}$ probability allowance for $P$. The $Q$ allowance is $10^{-9}$.
* All point and independent-event log comparisons met the mixed absolute and relative tolerances. Their largest absolute discrepancies were $3.62\times10^{-6}$ and $6.86\times10^{-6}$ or less, respectively. The largest absolute conditional moment discrepancy was below $1.17\times10^{-9}$. The [second inversion](receipt.json) differed by less than $3.5\times10^{-18}$, and the run recorded no warnings.

The simultaneous guarantee assumes ideal independent streams within the paired-bin design and exact arithmetic. The floating-point comparisons and sensitivity allowances are separate checks. The guarantee applies to this family of four quantities, without conditioning on passing the numerical checks. It does not address misidentification of layers or model adequacy.
