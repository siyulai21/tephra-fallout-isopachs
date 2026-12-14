# How much do transport assumptions change Enco’s large-volume probabilities?

**The original model puts more probability above 100 km³ than tapered advection. At 10,000 km³ all three models separate, with the original above planar normalization and normalization above tapering.** Adding volume from disjoint regions of the same field resolves two previously open comparisons. The remaining two comparisons at 100 km³ are still open.

These statements concern the complete conditional distributions of the fitted models. They do not establish that Enco actually produced either volume or which transport predicts missing deposits best. The extreme upper tail in the original model is a warning about extrapolation.

## What the bounds establish

The [full results](probabilities.csv) give probabilities of strictly exceeding the threshold. In this table each lower bound is rounded down and each upper bound up. A ceiling of one gives no information beyond probability being at most one.

| Threshold in km³ | Transport | Earlier floor | Improved floor | Previous ceiling |
|---:|---|---:|---:|---:|
| 100 | Original | 0.043827 | 0.050254 | 1 |
| 100 | Normalized | 0.0099744 | 0.013342 | 0.072118 |
| 100 | Tapered | 0.00056446 | 0.0010269 | 0.044879 |
| 10,000 | Original | 0.018783 | 0.019913 | 1 |
| 10,000 | Normalized | 0.00067028 | 0.0010022 | 0.0066334 |
| 10,000 | Tapered | 0.000013998 | 0.000028556 | 0.00073984 |

The [pairwise checks](ordering.csv) compare each floor with another model's ceiling. At 100 km³ the original probability is at least **1.1197 times** the tapered probability. At 10,000 km³ the normalized probability is at least **1.3546 times** the tapered one. The original model already exceeded both alternatives at 10,000 km³. The stronger floors put its probability at least 3.002 times as high as under normalization and 26.916 times as high as under tapering. Ratios use the unrounded bounds.

Each model has 225,792 labels. The additional calculation examined 8,445 original, 8,194 normalized and 9,223 tapered labels, representing 42.59%, 40.21% and 38.22% of their respective posterior masses. A [separate check](../../../tests/test_enco_sector_receipts.py) discards all earlier floors and counts only the new contributions of those selected labels, still divided by the full evidence. Even this gives an original floor above 0.048262 at 100 km³ and a normalized floor above 0.00094463 at 10,000 km³. Both suffice for the new comparisons against tapering.

## What follows for volume percentiles

The **registered 97.5th-percentile decisions are unchanged**. The original percentile is above 100 km³ and its position relative to 10,000 km³ remains unresolved. Both alternatives have 97.5th percentiles at most 10,000 km³, with their positions relative to 100 km³ unresolved.

The following consequences were identified **after** the pilot. They combine the improved floors with [earlier bounds at higher thresholds](../enco-interpolation/decisions.csv). Let $Q(p)$ be the least volume with cumulative probability at least $p$. A strict exceedance probability greater than $1-p$ puts $Q(p)$ above that threshold. A probability at most $1-p$ puts $Q(p)$ at or below it.

At the 95th percentile the original model is above 100 km³ and the tapered model is at most 100 km³. Every percentile from **99.9 through 99.925** has the following separation, with all volumes in km³.

| Transport | Lower limit on $Q(p)$ | Upper limit on $Q(p)$ |
|---|---:|---:|
| Original | Greater than the volume of Earth | Unresolved |
| Normalized | Greater than 10,000 | 1,000,000 |
| Tapered | Greater than 100 | 10,000 |

Indeed $1-p$ ranges from 0.00075 to 0.001. All three lower-limit thresholds have exceedance floors above 0.001. The original model's floor above Earth is over 0.002413. Both finite upper limits have ceilings below 0.00075, including the normalized ceiling below 0.000322 at one million km³. The smallest clearance over 0.001 is about $2.216\times10^{-6}$ for normalization at 10,000 km³. That part of the result uses the combined old and new contributions. The post hoc checks use a $10^{-7}$ absolute sensitivity margin. These calculations imply no ordering at every percentile and provide no physical justification for planetary volumes.

## What enters each comparison

The [registered exploratory design](design.md) followed the [single-sector calculation](../enco-moments/README.md) and the [interpolated probability ceilings](../enco-interpolation/README.md). Both the case and the thresholds were chosen with those results known. The target is the strict probability that the integrated regional field exceeds a specified volume under each transport law, keeping all 42 historical point reports. This includes one minimum fitted as a point. No mixture filter, field subsample or posterior quantile map defines the target.

For each law, re-evaluate all 225,792 label weights and all earlier 32-sector bounds. Keeping the previous floor on a label always remains valid. Try to improve it on up to 48 labels in each covariance group, using the registered union of three rankings. A candidate improvement cannot be extrapolated to any untested label. If $p_i$ denotes the earlier conditional floor and $q_i$ the best candidate on selected labels $S$, the new bound is

$$
L=\sum_i w_i p_i+\sum_{i\in S}w_i(q_i-p_i)_+ .
$$

The weights in **both** sums are normalized by the complete evidence for that transport. This also explains how a limited computation can improve a statement about the full posterior. The [label records](labels.csv.gz) include the zero-based group and shape IDs, selection flags, full log weights, competing log probabilities and the winning rule at each threshold. The [group counts](checks.csv) include every group and the probability mass selected within it, still using the complete denominator.

## Why disjoint areas help

For every selected label, use the same Gaussian coefficient draw across 240 disjoint sectors of the downwind half-disk between 12 and 2,700 km in equal-area coordinates. The unsampled remainder of Earth contributes nonnegative volume. First take the area average of log thickness within each sector. Jensen's inequality gives a lower bound on that sector's volume. Adding the sector volumes uses geographic disjointness. The events that those volumes exceed a particular threshold can overlap.

With cell log-volume bounds $m_i+u_i Z$ and standard normal vector $Z$, each fixed vector of nonnegative weights summing to one gives

$$
\log V\ge\sum_i \lambda_i(m_i-\log\lambda_i) + \bigg(\sum_i\lambda_i u_i\bigg) Z .
$$

The random part retains both dependence and cancellation. [A projection search](../../../benchmarks/wrapped_angular/enco_sector.py) chooses candidate weights before drawing $Z$. It starts from the normalized exponential of the mean bounds and a single preferred cell, then can update the direction once. Every candidate is evaluated at both thresholds. A name such as `t1-cell-2` means the second search starting from the preferred cell for threshold index 1, which is 10,000 km³. The reported probabilities use the combined Gaussian row with the [enclosure for its deviation](design.md#the-lower-bound). Maximizing among valid lower bounds is safe even when the search misses an optimum.

### How planar normalization enters the regional calculation

The [earlier point-data audit](../enco-tail/methods.md#what-planar-normalization-changes-after-fitting) verified the mean and evidence identities below across the full Enco prior. We give an equivalent derivation and a two-cell counterexample as interpretation after registration. For a fixed label, let $N(b,C)$ be the conditional law of the original whitened coefficients. Write $e_0$ for the first coordinate vector. The first basis column is 4 everywhere, including all observation locations. Planar normalization subtracts a label-specific constant $\delta$ from the original log transport. In the coordinate system of the original field this replaces the standard normal prior on the coefficients by a standard normal shifted by $-\delta e_0/4$. Point likelihoods given those common coordinates agree. Thus the new within-label density is proportional to the old one times

$$
\exp(-\delta\beta_0/4-\delta^2/32).
$$

Completing the square gives the revised mean $b-\delta C e_0/4$ in the common coordinates. The covariance remains $C$. The log evidence difference is $-\delta b_0/4-\delta^2(1-C_{00})/32$. At a row $w$ the corresponding log-field mean difference is $-\delta w C e_0/4$. It need not equal the prior shift, even in sign. The reported study recomputes all conditional means and weights using each transport. The identities explain why changing a regional prior cannot be assessed by rescaling an already fitted map. The tapered transport has a position-dependent correction and the constant-shift identity does not apply.

As a [synthetic check](../../../tests/test_enco_sector_receipts.py), consider two equal-area cells with zero baseline log trends and rows $(4,1)$ and $(4,2)$. The only log reading is zero in the first cell with error variance $1/4$. The conditional covariance has entries $C_{00}=5/69$, $C_{01}=-16/69$ and $C_{11}=65/69$. Lower both prior log trends by $\delta$. Up to a common area factor, the conditional expected volume becomes

$$
e^{17/138-\delta/69}+e^{84/138+3\delta/69}.
$$

It increases strictly for $\delta\ge0$ because the second cell's conditional mean rises. This is a generic Gaussian counterexample to ordering the conditional means of volume by the sign of a prior adjustment. It gives no ranking on the wrapped grid.

## Numerical controls and limits

The [exact checks](exact.csv) use one deterministic cell, two separate deterministic cells, a shared lognormal loading before and after splitting an area, and two equal and opposite loadings. In the latter case the exact volume is $2\cosh Z$. For $T>2$ the true strict probability is $2\Phi(-\operatorname{arcosh}(T/2))$. A single tangent can miss an entire direction of exceedance. The same small example shows why an unresolved comparison need not signal a failure of numerical convergence.

For example, at $T=3$ the two-sided probability is about 0.33584 and the best searched affine bound gives about 0.16792. At $T=2$ the true probability is one because equality requires $Z=0$, a set of probability zero. The finite search gives about 0.49995 there. A deterministic sum exactly equal to the threshold has strict exceedance probability zero.

The [geographic checks](geometry.csv) use 14- and 24-point product quadrature against the production basis and transport without replacing the spatial enclosures. They include a nonunit axis factor and both signs of angular offset. The original polar kernel uses the `crosswind-polar` mode at zero local support and `local-direction` when nonzero support is included in the synthetic control. Both altered kernels permit either support. Enco itself uses zero support.

All 48 geographic checks stayed within the enclosures. The largest differences between quadrature orders were below $1.78\times10^{-15}$ for basis coordinates and $1.82\times10^{-12}$ for deterministic log transport. The three field comparisons checked 202,191 passing projection scores. Recomputed earlier floors differed from the recorded values by less than $1.39\times10^{-13}$ in log probability. Direct totals and the calculation by weighted gains agreed within $2.58\times10^{-14}$ in the same units. The entire pilot used 160.59 CPU seconds and reached 322,364 KiB peak resident memory on Linux, with one thread per numerical library.

The calculations use binary64 arithmetic. Candidate probabilities are checked in log units with a $10^{-8}$ tolerance. A projected row is checked against the combined-row guarantee for every passing score with at least that much slack. The code uses a strict comparison to the tolerance. For these thresholds equality is impossible. Nearby log scores lie in the same binary exponent range as $\log(100)$ or $\log(10000)$ and their exact difference is a multiple of $2^{-50}$ or coarser. The binary64 tolerance has reduced denominator $2^{78}$. Repeated proposals can repeat a check. The check count does not measure the number of distinct directions. The covariance tests allow $10^{-12}$ roundoff in the contraction check. Tiny probabilities may round to zero, changing a ranking, or a candidate weight may underflow. The score search remains a proposal. The combined-row entropy uses the weights left after normalization. No calculation claims directed rounding.

## Reproduction

Restore [the historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence). Set OpenBLAS, OpenMP and MKL to one thread. Run the first commands before the field pilot. The final test uses the published receipts.

~~~sh
python -m pytest -q tests/test_enco_sector.py tests/test_enco_sector_geometry.py \
  tests/test_enco_sector_samples.py tests/test_enco_sector_study.py
python -m benchmarks.wrapped_angular.enco_sector_study \
  --root "$old" --output "$out/sector-sums"
python -m pytest -q tests/test_enco_sector_receipts.py
~~~

Each checkpoint covers 16 consecutive covariance groups. Use `--resume` only with the same survey and numerical sources. The study checks hashes of the numerical code, historical controls and design. The [receipt tests](../../../tests/test_enco_sector_receipts.py) independently recompute expansion probabilities with the complementary error function, add the gains to the earlier probability floors and reconstruct every comparison.
