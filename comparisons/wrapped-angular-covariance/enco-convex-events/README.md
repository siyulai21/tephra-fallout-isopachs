# At Huilo, how can the mean volume exceed 26,000 km³ when the 99th percentile is at most 100?

**The historical model puts at most 0.956% probability above 100 km³ at Huilo. Yet more than 99% of its mean volume comes from fields exceeding one million km³.** The latter fields have probability at most 32.585 parts per million. The same model and the same conditioning on the observations give both results. The extreme discrepancy makes the posterior mean a poor guide to the bulk of this distribution.

These are diagnostics of a regional field model, with no claim that such enormous deposits are physically plausible. The calculation leaves the field observations, stored fits and catalogue volumes unchanged. At the Satsuma control the bounds still leave the 97.5th percentile relative to 100 km³ unresolved.

## How the upper bounds changed

The [registered experiment](design.md) asks about the probability that a coherent field integral **strictly exceeds** each threshold after conditioning on the point readings and two censored readings. The table gives the best available **upper bounds**, rounded up. They are probabilities between zero and one. The Earth benchmark is the volume of the sphere with the model's authalic radius, about $1.0832\times10^{12}$ km³.

| Survey | Threshold in km³ | Full posterior | Prefix | Retained | Occupied |
|---|---:|---:|---:|---:|---:|
| Huilo | 100 | 0.0095519 | 0.0095423 | 0.0095222 | 0.0090768 |
| Huilo | 10,000 | 0.000050097 | 0.00004035 | 0.000020046 | 0.0000044661 |
| Huilo | 1,000,000 | 0.000032585 | 0.000022837 | 0.0000025318 | 4.9788e−10 |
| Huilo | Earth | 0.000010327 | 5.7902e−7 | 2.4946e−8 | 2.7889e−25 |
| Satsuma | 100 | 0.057934 | 0.057925 | 0.057912 | 0.052225 |
| Satsuma | 10,000 | 0.000083138 | 0.000073121 | 0.000059302 | 0.000049327 |
| Satsuma | 1,000,000 | 0.000023854 | 0.000013834 | 9.1097e−9 | 6.3191e−9 |
| Satsuma | Earth | 0.000010021 | 4.308e−11 | 1.7585e−25 | 6.9765e−27 |

The [32 decisions](decisions.csv) preserve both old and new controls. At Huilo the previous mean-based Markov calculation put the 97.5th percentile at or below the stated threshold in 6 of 16 comparisons. The new bounds establish all 16, including all four versions at 100 km³. At Satsuma the count remains 12 of 16. A smaller ceiling on one distribution cannot by itself rank the actual probabilities of two distributions.

At Huilo and 100 km³, the full-posterior Markov control was 0.28542, rounding up. Applying a first-moment limit separately to each label brought that to 0.20103. The shifted Gaussian comparison on 2,048 cells gave 0.04975. Interpolation over 2,112 vertices reduced it to 0.009552. Only the last of these calculations places the 97.5th percentile at or below 100. The additional 99th-percentile conclusion follows from the upper bound falling below 0.01.

At Satsuma the full-posterior vertex calculation at 100 km³ also gives a lower check of 0.05765 on its own implicit ceiling. Refining only the scalar Gaussian grid in that calculation cannot reduce this ceiling below 0.025 with its other ingredients fixed. The lower check concerns the limit of this particular inequality. It gives no lower bound on the actual probability.

At the Earth threshold the older Markov control is stronger on both full and prefix populations for both surveys. The newer calculation allows every earlier excluded label a conditional probability of one, which can dominate a very small tail. On the complete Huilo posterior the excluded labels alone carry an upper probability close to 30.053 parts per million. The older calculation can instead use a mean bound for the whole prefix, leaving fewer labels to charge at one.

## Which fields contribute to the mean?

This is a **post hoc consequence** of the [previous mean floors](../enco-huilo/populations.csv) and the new probability ceilings. The [decimal checks](../../../tests/test_enco_convex_study.py) match the survey, conditional label populations and evidence intervals. Neither the stored draw mixture nor its map integral enters.

For nonnegative volume $V$ and $T=10^6$ km³, let $u_t$ be the upper bound on $P(V>t)$. Pointwise,

$$
\min(V,T)\le100+9{,}900\,\mathbf1_{\{V>100\}}+
990{,}000\,\mathbf1_{\{V>10{,}000\}} .
$$

Thus $E[\min(V,T)]\le B=100+9{,}900u_{100}+990{,}000u_{10{,}000}$. For the full Huilo posterior this gives $B=244.15984$ km³ from the displayed upper bounds. The earlier mean floor $L=26{,}121$ km³ exceeds this cap. The model mean is finite because each of finitely many labels has bounded deterministic log trend and basis on a finite disk, Gaussian coefficients before the positive-probability event, and a finite first exponential moment.

Write $p=P(V>T)$. Since $L>B$, it follows that $p>0$. The exact identity

$$
E[V\,\mathbf1_{\{V>T\}}]=E[V]-E[\min(V,T)]+Tp
$$

puts at least $1-B/L$ of the mean above $T$. It also implies $E[V\mid V>T]\ge T+(L-B)/u_T$. These consequences apply separately to each row below. The occupied mean floor is too small for this argument.

| Huilo population | Lower mean in km³ | Cap $B$ in km³ | Upper probability in parts per million | Lower share of the mean | Lower conditional mean in km³ |
|---|---:|---:|---:|---:|---:|
| Full | 26,121 | 244.15984 | 32.585 | 99.06% | 795,000,000 |
| Prefix | 10,514 | 234.41527 | 22.837 | 97.77% | 451,000,000 |
| Retained | 6,017 | 214.11532 | 2.5318 | 96.44% | 2,290,000,000 |

The high contribution of very large fields therefore persists through the first two selection steps. It concerns the model's extrapolation and supplies no independent evidence for those volumes.

## What is conditioned on

The [registered comparison](design.md) holds the original all-site crosswind transport, surveys and complete Gaussian hierarchy fixed. The physical observations, angular continuation and covariance checks are those of the [Huilo and Satsuma expectation comparison](../enco-huilo/README.md). The full calculation reweights 225,792 labels using the recorded point values and the **joint event** on the two remaining log readings. Satsuma's five historical minima enter at their recorded values. Exact here describes the conditioning target. Event probabilities are enclosed numerically and are not treated as known constants.

The four [population definitions](populations.csv) use the same event law and the same stored continuation within each survey. The historical proposal prefix from a product of marginal event probabilities, post-cutoff labels and occupied labels are nested restrictions of the full exact target. Each distinct occupied label is counted once. Its archived multiplicity and coefficient completion never set its conditional weight. The stored draw mixture and the numerical volume grid answer separate questions.

## Why a shifted Gaussian provides an upper bound

Fix one prior label. Condition on the point values first. In the coefficient coordinates the prior is standard Gaussian and the first basis column is 4, giving the log amplitude prior variance 16. The coefficient posterior at this stage has mean $b$ and covariance $0\preceq C\preceq I$. Write the two residual readings as $Y=\mu+HZ$ with standard normal whitened coordinates $Z=H^{-1}(Y-\mu)$ and lower triangular $H$. Their cross-covariance with the coefficients is $HD$. For a positive-probability event $A$ the new coefficient mean is

$$
b+D^\top E[Z\mid A],\qquad E[Z\mid A]=H^\top\nabla_\mu\log P(A).
$$

Here $C$ is **before** seeing the event. The comparison Gaussian keeps this covariance and moves to the conditional mean. For each scalar log thickness the conditional density relative to the comparison Gaussian is log-concave, by Prékopa's marginal theorem. Equal mass and equal mean imply that the conditional density can exceed the Gaussian density on only one bounded interval, unless they agree. Subtracting the chord of a convex function through the two crossings gives the [convex expectation inequality](design.md#scalar-convex-order-within-one-label). A deterministic scalar is unchanged.

For completeness, the marginal theorem needed here follows by integrating one Gaussian residual coordinate at a time. Let $f(x,z)$ be the joint log-concave integrand with scalar $z$, including the indicator of the convex event. At two fixed vectors $x_i$, write $F_i=\int f(x_i,z)\,dz>0$ and let $z_i(u)$ be the quantile of $f(x_i,z)/F_i$. For $0<r<1$ put $x_r=(1-r)x_0+rx_1$ and $z_r=(1-r)z_0+r z_1$. On $0<u<1$ the conditional densities are positive and continuous inside their supporting intervals. Thus $z_i'=F_i/f(x_i,z_i)$. The arithmetic-geometric mean inequality on the derivatives, followed by log-concavity, gives

$$
f(x_r,z_r)z_r'\ge f(x_0,z_0)^{1-r} f(x_1,z_1)^r
                  (z_0')^{1-r}(z_1')^r=F_0^{1-r}F_1^r.
$$

Integrating over $u$ covers a subset of the $z$ axis and proves the marginal inequality. A zero integral on either side gives the result immediately. Here the standardized Gaussian residual after conditioning on $X=x$ enters the readings affinely, so its density times the event indicator is log-concave jointly with $x$. Dividing the original scalar Gaussian density by its translated counterpart adds only an affine term to the log ratio.

The theorem controls $g(X)=(\exp X-t)_+$ for one scalar log thickness $X$. For an event of conditional probability $q$ its expected contribution at that point is at most $tq+E[g(X)\mid A]$. Optimizing the Gaussian upper in $t$ gives the [rearrangement limit](../enco-rearrangement/design.md). Integrating over positive area and using strict exceedance when $q>0$ gives the probability ceiling. Seven exponential moments give a separate control through Minkowski's inequality. The same comparison Gaussian is used for all spatial rows of the label. Its convex functions of the basis admit the earlier [vertex interpolation](../enco-interpolation/design.md). This proof neither treats log integrated thickness as Gaussian nor orders the survival probabilities of the two scalar laws.

## Numerical enclosures

The [group checks](groups.csv) record the largest log width of the 256-interval event bracket over each 882-shape group. Shift diagnostics concern the retained labels used for the spatial envelopes. For each reading multiply its marginal density at each finite endpoint by the other reading's conditional interval mass at that endpoint. The derivative with respect to the mean of the reading equals the lower endpoint product minus the upper endpoint product. Infinite endpoints contribute zero. Propagate both signs through the transposed Cholesky factor using interval arithmetic.

The independent entropy inequality $\|E[Z\mid A]\|\le\sqrt{-2\log p^-}$ holds for any lower event probability $p^->0$. It clips overly wide boxes and supplies a full fallback box when the signed difference is unresolved. A finite endpoint implies $P(A)<1$ even if an ordinary log sum rounds to zero. In the **derivative calculation only** use $\min(\log p^-,-4\times10^{-15})$ for such nontrivial events to avoid a spurious zero radius. Neither the archived evidence comparison nor the ratios below are changed by this guard. An exact zero event never defines a conditional law. A positive unresolved weight would retain a unit probability ceiling.

The [bounds](bounds.csv) compare 18 calculations at each population and threshold. For each retained label, take the smallest of three valid probability ceilings before mixing. One uses the exponential-tilt first moment. The other two combine rearrangement and seven moments over 2,048 cells or 2,112 perturbed vertices respectively. Restoring the original transport adds back exactly the shape-specific planar normalization to the deterministic log field. Earlier exclusions retain ceiling one and their weight intervals. They never disappear from the denominator of the full target.

The robust endpoint maximizes the resulting weighted average over the independent evidence intervals. Sort the ceilings descending, put upper weights on a prefix and lower weights on the rest, and keep the largest ratio with positive denominator. Labels assigned the same default value one can share a single weight interval. The simpler check divides an upper numerator by a lower denominator. The chord rows refer only to the maximized **implicit ceiling**, using the same fixed spatial envelopes. They are not probability floors. Even the maximizing prefix can differ across methods. The [decisions](decisions.csv) also include a previous Markov control for each nested restriction, charging one for its discarded probability. A conclusion at the 0.025 boundary requires the stated numerical margin.

An additional [arithmetic check](ratio-checks.csv) uses no sorting and keeps all omitted labels separate. At a proposed optimum $q$, maximize $\sum_i w_i(u_i-q)$ over the evidence intervals. Use the upper endpoint of $w_i$ where $u_i\ge q$ and the lower endpoint elsewhere. At the true optimum the maximum is zero. Evaluate this identity by comparing the log of the resulting weighted ratio with $\log q$, including separate handling of exact zeros. This checks the summation and optimization on the saved label-level inputs. It does not independently verify each spatial envelope.

The check agreed within $1.30\times10^{-13}$ in log units on all 576 ratios. The [historical controls](checks.csv) recovered both ordered label assignments. A separate calculation of the older Markov bounds used decimal differences of nested upper evidence sums and the later population's lower evidence. The largest absolute probability difference was below $1.6\times10^{-13}$.

All 20,925 retained Huilo labels and 14,297 retained Satsuma labels had resolved shifts, without fallback or entropy clipping. The largest width of an individual whitened-coordinate mean interval was below 0.000756 at Huilo and 0.004051 at Satsuma. Across the entire prior the largest event log-probability gaps were about 0.0691 and 108.10 respectively. A small discrepancy with a separate quadrature does not make such a wide interval narrow. The order-128 reference fell outside the brackets by at most $1.88\times10^{-9}$ in log units. At the Earth threshold only, the secant controls left up to 299 and 162 individual crossings unresolved. Those missing lower endpoints of an implicit ceiling contribute zero to the chord check. No corresponding upper probability was set to zero.

The field calculations took 121.75 CPU seconds for Huilo and 95.27 for Satsuma. The independent ratio check took another 7.47 CPU seconds. These times use one thread per numerical library and exclude setup of the original historical archive.

## Controls and replay

The manufactured [matched-mean example](matched.csv) has positive-part expectations below the Gaussian controls while the two survival functions cross. The [two-region example](finite.csv) uses direct positive integration to test both coefficient shifts and the volume inequalities. The [geometry controls](geometry.csv) verify the transport offset and positive area weights at the seam, vent and antipode. The [rare orthants](rare.csv) expose a limitation of an event bracket that is accurate only in absolute probability. At 40 standard deviations and correlation 0.5, the 256-interval upper and lower log probabilities differ by more than 260, even though comparison with rescaled positive quadrature recovers the derivative using the reference probability. The same conditional bound can be much less informative when divided by a broad probability bracket. The arithmetic uses floating point without a guarantee of directed rounding.

Restore the [historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence) and use one thread per numerical library. From the repository root run

~~~sh
python -m benchmarks.wrapped_angular.enco_convex_check --output "$out/convex-controls"
python -m benchmarks.wrapped_angular.enco_convex_study --root "$old" --output "$out/convex"
python -m benchmarks.wrapped_angular.enco_convex_verify --input "$out/convex"
python -m pytest -q tests/test_enco_convex.py tests/test_enco_convex_nested.py \
  tests/test_enco_convex_study.py
~~~

The study preserves native-order component arrays locally under the output directory. With the same inputs and numerical code, `--resume` reuses completed surveys after checking each saved digest, membership assignment and threshold vector. Only the numerical summaries, checks and reproducible code are needed to review the public comparisons.
