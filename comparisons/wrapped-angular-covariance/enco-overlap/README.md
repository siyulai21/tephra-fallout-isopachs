# A large change in mean volume with little change in probability

At Huilo, planar normalization divided the modeled mean volume by **more than 1,421**. Yet for any one event defined identically on the two regional fields, the change in probability is below **0.975 percentage points**. A small change in probability can move an enormous contribution to a mean when a model permits extreme volumes.

At Enco the comparison puts the original model's **97.5th volume percentile above 100 and at most one million km³**. It remains unclear which side of 10,000 km³ that percentile occupies. These are limits on two mathematical models under the same training data. Volumes comparable to Earth's are evidence of problematic tails. These calculations supply no geological volume estimate.

## What the data change in each model

Let $P$ denote the original transport and $Q$ planar normalization. The evidence ratio compares marginal likelihoods of the same observed readings, including the joint probability of any bounded readings conditional on the measured points. Total variation compares posterior probabilities after fitting. Values below round outwards from the numerical formulas. Huilo and Satsuma use the finer event partition.

| Survey | Evidence $Q/P$ | Label total variation | Complete state total variation |
|---|---:|---:|---:|
| Enco | 0.94869–0.94870 | 0.04557–0.04558 | 0.04707–0.04708 |
| Huilo | 0.98634–0.98667 | 0.00960–0.00973 | 0.00960–0.00975 |
| Satsuma | 0.99108–0.99532 | 0.00590–0.00706 | 0.00590–0.00842 |

Enco has point reports only under this likelihood. Its exact Gaussian comparison gives state distance about 0.04707025. An [independent derivative integral](derivatives.csv) brackets this between 0.0470596 and 0.0470809. The two bounded surveys require inequalities. At Satsuma the coarse 64-cell calculation left the evidence ratio on either side of one and gave a state ceiling of 0.01797. The 256-cell calculation puts the ratio below one and more than halves that ceiling. No decision about a 97.5th percentile changes between those partitions. Prior development used these same readings. The evidence comparison addresses fit to this sample only.

## Transferring a probability ceiling

Suppose a source model assigns probability at most $r$ to an event. Adding the total variation ceiling gives one bound for the target. A smaller value can follow from the conditional Gaussian slopes within labels. For any $\lambda\ge0$, upper-bound the target probability minus $\lambda$ times the source probability separately in every label, sum the bounds, then add $\lambda r$. Write $p_i,q_i$ for **source and target** weights in this formula, regardless of the direction of transfer. A source probability $x_i$ within one label gives a target probability at most $G_{d_i}(x_i)=\Phi(\Phi^{-1}(x_i)+d_i)$. The displacement $d_i$ equals the magnitude of the prior shift in the whitened intercept times its standard deviation after point readings. The [derivation](design.md) gives

$$
\text{target probability}\le\lambda r+
  \sum_i \max_{0\le x\le1}\{q_i^+G_{d_i}(x)-\lambda p_i^-x\},
$$

using the upper target and lower source masses. The [candidate ledger](multipliers.csv) retains the prices tried. Each price gives an upper bound even if the search misses the best one.

![Enco exceedance probability intervals compared with the 2.5 percent line and the bound obtained by adding total variation](transfers.png)

At Enco the [earlier original upper limits](../enco-interpolation/decisions.csv) were all one. Starting from the normalized model and adding total variation would still leave the probability ceilings above 0.025 at all four volumes. The tighter calculation resolves the million-km³ and Earth-volume comparisons. The [earlier lower limits](../enco-sector-sums/probabilities.csv) already imply the percentile exceeds 100 km³.

| Enco volume threshold | Source $Q$ ceiling | $P$ ceiling by addition | Transferred $P$ ceiling | Existing $P$ floor |
|---|---:|---:|---:|---:|
| 100 km³ | 0.072118 | 0.11919 | 0.11911 | 0.050254 |
| 10,000 km³ | 0.006634 | 0.05371 | 0.04358 | 0.019913 |
| One million km³ | 0.000322 | 0.04740 | 0.01906 | 0.013605 |
| Earth volume | $7.563\times10^{-11}$ | 0.04708 | 0.01301 | 0.0024137 |

At Huilo and Satsuma the [transfer](transfers.csv) goes the other way, from the [original limits](../enco-convex-events/decisions.csv) to the normalized model. All values below are upper limits on survival probabilities. Earth volume here is about $1.0832\times10^{12}$ km³.

| Volume threshold | Huilo source $P$ | Huilo target $Q$ | Satsuma source $P$ | Satsuma target $Q$ |
|---|---:|---:|---:|---:|
| 100 km³ | 0.009552 | 0.009687 | 0.05794 | 0.06010 |
| 10,000 km³ | 0.00005010 | 0.00005115 | 0.00008314 | 0.0001120 |
| One million km³ | 0.00003259 | 0.00003336 | 0.00002386 | 0.00003445 |
| Earth volume | 0.00001033 | 0.00001070 | 0.00001003 | 0.00001517 |

Huilo's 99th volume percentile is at most 100 km³ under either law. At Satsuma the same percentile is at most 10,000 km³. The 100 km³ limits at Satsuma leave even the 97.5th percentile unresolved there.

## How a rare tail affects the Huilo mean

The [original mean floor](../enco-huilo/populations.csv) is above 26,121 km³. The [normalized upper bound](means.csv) is below 18.37 km³, or below 18.38 km³ with the coarser event partition. Both include every prior component. The [earlier original-model analysis](../enco-convex-events/README.md) puts more than 99% of its mean above one million km³. A bound on event probabilities alone cannot stabilize the mean.

As a post hoc implication, Markov's inequality gives $Q(V>T)\le18.37/T$ with $T$ in km³. At one million km³ this is 0.00001837 and at Earth volume less than $1.696\times10^{-11}$. Both improve the corresponding generic transfers in the table. They use the volume itself, whereas the transfer applies to any common event with the given source ceiling.

## Can small numerical changes affect the conclusions?

A large multiplier can amplify an input error. For instance, at Earth volume the Enco multiplier is about 73,349. A post hoc [sensitivity check](sensitivity.csv) increases each source ceiling by $10^{-8}$ in absolute probability, subtracts the same amount from existing floors, and adds it to the transferred ceilings. The additive comparison allows for both the source and the total variation ceiling. All 20 percentile decisions, including the eight coarser checks, survive even at the original prices.

The adjusted Enco ceiling at Earth volume reaches 0.01374 at the original prices. That leaves open how much probability must lie between one million km³ and Earth volume. Repeating the [same price search](stress_prices.csv) on all four larger Enco budgets reduces the last ceiling to below 0.013026. Subtracting each adjusted ceiling from the adjusted lower bound at the preceding threshold then forces positive probability in every intervening band.

| Volume band in the original Enco model | Probability exceeds |
|---|---:|
| Above 100 through 10,000 km³ | 0.668% |
| Above 10,000 through one million km³ | 0.0854% |
| Above one million through Earth volume | 0.0579% |

The limits in the earlier tables refer to the original budgets in the [registered calculation](design.md). This additional sensitivity assigns the same absolute perturbation even to source ceilings much smaller than $10^{-8}$. It tests conclusions at that scale without claiming a formal floating-point enclosure.

## What is being compared?

The [registered design](design.md) fixes both the question and the prior. Let $P$ denote the original crosswind-polar model and $Q$ the planar-normalized model. For each transport, normalization subtracts a spatially constant quantity $4u_i$ from log thickness. In the original coefficient coordinates this changes the Gaussian prior on the standardized intercept by $-u_i$. It preserves the map from state to log thickness, including the interior continuation, and the likelihood of every reading. The normalization refers to an advected kernel on the tangent plane. It does not prescribe the final volume on Earth.

Total variation is the largest probability difference over events. For instance, a distance of 0.05 permits at most a five-percentage-point change for any fixed volume threshold. It gives no upper limit on the ratio of small probabilities or on a change in an unbounded expectation. The two laws include every label, with distinct posterior weights under each model. Neither the preliminary label screen nor the recorded posterior weights enter the comparison. The historical packets establish geometry and serve as controls.

The [survey inventory](surveys.csv) records the input and packet digests, the number of rows used at their minimum endpoint and the discrepancy between archived and newly computed angular variances. The archived geometry is used throughout, including the Satsuma correction. The [group table](groups.csv) checks the common-coordinate conditioning identities against separate fits with the original and revised means. The unnormalized log weights incorporate the shape and archive priors. Common constants for the other discrete choices and Gaussian point normalizer cancel. The group table retains their omission. The log event probabilities in [variation.csv](variation.csv) condition on the point data under each law separately. The reported likelihood ratio includes both the point and censored contributions.

### Why censoring matters

For a fixed label the point-only comparison is an exact Gaussian shift. At Huilo and Satsuma two additional readings impose a rectangle in the latent log readings. Each contributes a positive-width interval or a one-sided half-line. Independent reading scatter gives a positive density after conditioning on the other observations. The rectangle remains convex with positive probability throughout the intercept tilt, also with correlated readings. A centered scalar under each such tilted conditional law is dominated in convex order by its pre-event centered Gaussian. Applying this to a positive part bounds the rate of change of **any** event probability on the normal quantile scale. This argument allows a nonconvex target event. It requires convexity of the conditioning event.

For example, the [correlated one-sided control](tilts.csv) at correlation 0.8 and upper reading −2 moves the chance that a standardized intercept exceeds 0.5 from approximately 0.0000751 to 0.000781 after a unit shift. The upper comparison gives 0.00263. In a [disconnected conditioning example](nonconvex.csv), selecting only $|X|>3$ from a unit Gaussian and shifting its mean by 0.25 raises the chance of $X>0$ from 0.5 to 0.838. Applying the convex-event curve there would give a false upper bound of 0.599.

The complete-state comparison adds the effects of moving probability between labels and shifting the distribution within each label. A [two-label example](curves.csv) has label weights $(0.8,0.2)$ and $(0.2,0.8)$ and identical standard-normal outputs inside both labels. The state distance is 0.6 with no displacement within labels, while that scalar output has distance zero. The [post hoc field argument](FIELD.md) explains why the specific ideal regional field in this comparison preserves the state distance and why integrating it strictly reduces that distance.

## Checks and limits

* The [group records](groups.csv) cover 256 covariance groups of 882 shapes per survey. For the packet cross-check the covariance after completing all readings identifies each saved group's label. At bounded sites the fitted coefficient displacement independently reconstructs the two latent readings by least squares. The resulting labels must reproduce the [earlier assignment hashes](../enco-huilo/checks.csv). This test concerns the packet. The analysis itself conditions each of the 225,792 labels on the reading event without completing it at sampled values.
* At the two bounded surveys, equal-conditional-mass partitions with 64 and 256 cells bracket the joint event probabilities. The numerical reference uses separate Schur conditioning and order-128 quadrature with the same Gaussian CDF transformation. The original event probabilities are compared with the [earlier study](../enco-huilo/populations.csv). Enco repeats the [point-only identity](../enco-tail/normalization.json), and [32 and 128 subintervals](derivatives.csv) independently check the total variation formula by integrating a unimodal derivative.
* The [multipliers](multipliers.csv) give all three evaluated dual proposals for every transfer, including an unoptimized value of one. Every proposal is valid independently of optimality. At a zero-displacement tie the search selects zero mass. A jump can leave a small positive gap to the optimum. The [positive-integral checks](weighted.csv) include ties, unequal and zero masses, tiny shifts and large shifts. The [alternate arithmetic](arithmetic.csv) repeats aggregate calculations using scaled probabilities and direct differences. Its underflow counts are losses of resolution in that independent calculation.
* The main implementation evaluates small normal tails logarithmically. It reserves an explicit allowance for unresolved increments and finite tiny probabilities. A remaining log-mass cutoff of −700 contributes a reserve of $\exp(-700)$ for every counted term. The arithmetic width in [variation.csv](variation.csv) describes those reserves. It excludes ordinary rounding. The affinity check separately lowers the log affinity by $10^{-13}$ on converting to a variation upper bound. The diagnostic derivative calculation requires representable subdivisions. For instance, a tied shift equal to the smallest binary64 subnormal yields a rejected nonfinite derivative check, while the main formula returns a positive allowance.
* The [manufactured geometry](geometry.csv) compares direct positive quadrature on the disk with the first-moment ceiling and checks the common-coordinate field representation. For the [mean comparison](means.csv), 2,112 perturbed vertices cover the full equal-area disk. The normalized numerator replaces the joint first moment with the larger or equal pre-event first moment at each label. The denominator retains the lower evidence including the bounded event. Enco checks the calculation against the [matched vertex ceiling](../enco-interpolation/expectations.csv).
* Use the inequalities as analytical statements with floating-point evaluations. There is no directed rounding guarantee. Even a manufactured transfer with exact optimum 0.8 gives a numerical value one rounding step lower on this platform. Component log discrepancies above $10^{-7}$ and aggregate probability or integral-log discrepancies above $10^{-8}$ require investigation. The indicated strict comparisons exclude margins within those sensitivities.

The maximum discrepancy in a point log weight was below $1.07\times10^{-8}$, within the component log tolerance. The largest excess of the order-128 reference over a component log-event bracket was below $1.88\times10^{-9}$. Across 145 alternate probability calculations, the largest discrepancy was below $2.67\times10^{-15}$. A separate decimal replay of 93 grouped evidence, mean and price calculations found no difference above $2.64\times10^{-14}$. The three-survey calculation through the main tables used 229 CPU seconds on one thread.

## Reproduction

Restore the [historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence) from the same revision for all three surveys. Use an installed environment in the repository root and an empty output directory. The [source file inventory](sources.csv) lists the historical comparisons and implementation hashes used by the main calculation. Library versions and per-survey CPU seconds appear in [surveys.csv](surveys.csv).

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.wrapped_angular.enco_overlap_study \
  --root "$old" --output "$out/overlap"
python -m benchmarks.wrapped_angular.enco_overlap_verify --input "$out/overlap"
python -m benchmarks.wrapped_angular.enco_overlap_margin --input "$out/overlap"
python -m benchmarks.wrapped_angular.enco_overlap_plot \
  --input "$out/overlap" --output "$out/overlap/transfers.png"
python -m pytest -q tests/test_enco_overlap.py tests/test_enco_overlap_data.py \
  tests/test_enco_overlap_field.py tests/test_enco_overlap_study.py
~~~

The [main driver](../../../benchmarks/wrapped_angular/enco_overlap_study.py) first runs the [manufactured controls](../../../benchmarks/wrapped_angular/enco_overlap_check.py). It then applies the [conditioning checks](../../../benchmarks/wrapped_angular/enco_overlap_data.py) and [probability calculations](../../../benchmarks/wrapped_angular/enco_overlap.py). A completed survey leaves one numerical block with a SHA-256 receipt. Add `--resume` with the same sources and inputs to reuse verified blocks. The [arithmetic replay](../../../benchmarks/wrapped_angular/enco_overlap_verify.py) uses these local blocks and the aggregate tables. Recreate the blocks before running it on a clean installation. The [sensitivity calculation](../../../benchmarks/wrapped_angular/enco_overlap_margin.py) uses the same blocks and compares the 12 new price evaluations at Enco with the direct formula. The tests exercise the published tables and small controls without requiring the historical packets.
