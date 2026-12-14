# A direction of prior sensitivity that holds for every survey

**Moving the proposed volume distribution to larger sizes necessarily increases every posterior volume quantile in the point model.** This holds even with fixed correlated observation errors and when exact Gaussian readings are reported through fixed intervals. The statement compares common shifts of the [same independent-volume law](DESIGN.md). It cannot rank alternative spatial shapes, establish which shift is physical or say whether a survey puts the 97.5th percentile above 100 km³.

For example, increase every prior component's central volume by a factor of 100. Compare the posterior odds of more than 10,000 km³ to at most 100 km³, leaving the middle out of this particular ratio. Those odds must increase by **at least a factor of 2.10** whenever both events have positive mass. A very rare event can still be very rare afterwards. A large change in distant odds can coexist with nearly identical medians.

The [registered claim and checks](ORDER-PLAN.md) were motivated by these [pilot results](README.md). The two refinements and quantitative shift floor below were developed afterwards. There is no new field evidence in this argument. This is one way to audit the direction of a comparison even when the Monte Carlo error is too large to measure its size.

## Check without a fit

Run at the repository root. Both independent arithmetic implementations use only the Python standard library. The optional tests connect them to the numerical model.

```sh
python -IS benchmarks/wrapped_angular/volume_order.py --verify
python -IS benchmarks/wrapped_angular/volume_order_decimal.py
python -m pytest -q tests/test_volume_order.py
```

[Exact calculation](../../../benchmarks/wrapped_angular/volume_order.py) · [Rational margins and boxes](order.json) · [Separate decimal enclosure](../../../benchmarks/wrapped_angular/volume_order_decimal.py) · [Tests and counterexample](../../../tests/test_volume_order.py)

## Likelihood ratio and separated odds

Let $X$ be log volume in km³. Write $p$ for the density of the 24-component Gaussian mixture with equal weights, common variance 16 and [still-air centres](DESIGN.md#reference-prior-without-a-fitted-eruption-size-distribution) $\mu_j$. With $w_j(x)=\exp(-(x-\mu_j)^2/32)$ and $P_x(j)=w_j/\sum_i w_i$, differentiating gives

$$
(\log p)''(x)=\frac{\operatorname{Var}_{P_x}(\mu)-16}{256}.
$$

The calculation below proves $\operatorname{Var}_{P_x}(\mu)\le 7$ on the entire real line. Thus for any shifts $h,h+\delta$ with $\delta>0$,

$$
\frac{9\delta}{256} \le
\frac{d}{dx}\log\frac{p(x-h-\delta)}{p(x-h)}
\le \frac{\delta}{16}.
$$

Use the same nonnegative likelihood for both laws, with the same conditional distribution of any other parameters given $X$. More generally use a common nonnegative measure multiplied by the two prior densities. Require both normalizing constants to be finite and positive. The likelihood cancels on its support and the ratio of normalizing constants is independent of $x$. Integrating gives **monotone likelihood ratio order** for the posteriors. For lower and upper sets $A,B$ with positive mass and $0\le d\le b-a\le D_*$ for every $a\in A,b\in B$,

$$
 e^{9\delta d/256}\le
 \frac{\Pr_{h+\delta}(B)/\Pr_{h+\delta}(A)}
      {\Pr_h(B)/\Pr_h(A)}
 \le e^{\delta D_*/16}.
$$

To see this, bound the ratio pointwise at $a,b$, multiply by the two original posterior masses and integrate over their product. Only the lower inequality needs the minimum gap. In the example $\delta=d=\log 100$, giving 2.10766. For ordinary lower and upper tails meeting at one cut, the ratio is still strictly increasing between distinct points. Every nontrivial exceedance increases. Quantiles cannot decrease. They increase strictly for continuous posterior distributions with positive density everywhere. Atoms can produce ties.

For an equal pair of Gaussians centred at −8 and 8 with the same variance 16 this claim fails. Put equal likelihood mass at $x=\pm 1$ and increase the shift from zero to 0.2. The change in log odds of +1 versus −1 is $0.025+\log(\cosh(0.4)/\cosh(0.6))\approx-0.06718$. The test compares that expression to direct summation. A preliminary test incorrectly required a change below −0.07. The exact expression and negative sign replace that arbitrary magnitude check. Equal component variance alone does not imply the ordering.

## Three checks of the curvature

The WGS84 authalic diameter exceeds 12,000 km since even the polar radius exceeds 6,000 km and the ellipsoid has at least the area of that inscribed sphere. Use $q_D=\sqrt{D^2+s^2}\ge12000$ in the finite-disk formula. The four groups of six centres for increasing core scale lie in $[-3,-2.8]$, $[-0.5,0]$, $[1.7,2.7]$ and $[3.4,5.5]$. In the last two groups, the five longer reaches have respective lower bounds 2.2 and 4.3. These follow using the rim factor between $1-s/12000$ and 1, and reach at least 30 km or 100 km as appropriate. The arithmetic uses Machin's identity with alternating series bounds for $\pi$. For $x\ge0$, a rational Taylor sum through degree $n$ for $e^x$ is a lower bound. When $x<n+2$, add the next term divided by $1-x/(n+2)$ for the upper. Use reciprocals for negative arguments.

### Registered check

Upper-bound a variance by its second moment about any chosen $c$. On $[-3,5.5]$ set $c=1.25$. In $\sum w_j((\mu_j-c)^2-16)$ the twelve outer terms contribute at most $12((17/4)^2-16)$ in total. Each middle term has distance at most 2 from $c$ and at most 6 from $x$, hence weight at least 1/4 and contribution at most −3. The sum is at most −11.25.

On the left or right exterior use $c=-3$ or $5.5$ respectively. Increasing $x$ exponentially tilts the normalized weights towards larger centres. Squared distance to the left endpoint is increasing in the centre, and squared distance to the right endpoint is decreasing. The largest **normalized moment** on each exterior therefore occurs at that endpoint. At the endpoint any positive excess is bounded by $\max_{r\ge4}(r^2-16)e^{-r^2/32}=32e^{-3/2}<7.2$ and there are at most twelve positive terms. For distances at most $r<4$, the deficit is at least $(16-r^2)(1-r^2/32)$. On the left take six at 0.2. On the right take one at 2.1, five at 1.2, one at 3.8 and five at 3.3. The resulting margins are 9.2403 and 10.82781875. All three margins exceed 8. Since $\sum w_j\le24$, this already gives the proposed variance bound $16-1/3$.

### Independent block argument

An independent reviewer supplied a second argument after seeing the plan. Sort the centres. Each nonempty superlevel set of the weights is a contiguous block containing a chosen maximum. If the maximum lies in group 1, 2, 3 or 4, use $c=0.25,0.75,1.75,2.25$ respectively. For each possible block containing that peak bound the average squared distance by replacing each centre with the farther endpoint of its box. All 2,600 choices of peak and block give averages below 13. Since $w_j=\int_0^1 \mathbf1_{\{w_j\ge t\}}\,dt$, integration also bounds the weighted moment by 13.

### Refined individual enclosures

The direct [rational check](order.json) proves the stronger bound 7. It encloses each centre in thousandths by using a lower rim factor of $1-(s/12000)\exp(-(12000-s)/L)$. It bounds the last exponential above by the reciprocal of a positive Taylor sum. This proof uses no approximate evaluations of logarithms.

Cover $[-8,10]$ with 180 closed intervals of width 0.1. Use nearest and farthest distances between each interval and each centre box to bound its weight. For $y$ equal to squared distance divided by 32 and $n=2^{18}>y$, use

$$
(1-y/n)^n\le e^{-y}\le(1+y/n)^{-n}.
$$

Round the bases and every square outwards in $10^{-12}$ units using integer arithmetic. For each interval choose a single anchor $c$ near a weighted mean. Use the farther endpoint of each centre box to bound $(\mu-c)^2-7$ and multiply by the appropriate weight bound for its sign. The closest approach of the sum to zero is still below −0.679 on $[0.8,0.9]$. At −8 and 10 use $c=-3$ and $5.5$. The same normalized-moment argument as above handles both unbounded tails.

A separate 55-digit implementation checked the centre boxes and divided positive numerator upper bounds by denominator lower bounds, with outward expansion of rounded exponentials. Its width 0.1 calculation gives 7.04053 and is inconclusive. Widths 0.05 and 0.025 reduce the maximum upper bounds to 6.97679 and 6.94509 or less. This review shares the centre formula and mathematical reduction. The exact certificate is the basis of the reported bound.

## A quantitative floor for the regional observation model

This last implication requires the exact Gaussian observation hierarchy. It need not hold after changing component screens, conditioning approximations, error models or priors on other parameters. It does not cover the separate source-section model.

Fix the kernel, shape coefficients, mixture centre and all latent Gaussian log readings. The observation means have coefficient one on $X$. The [error covariance](../../../benchmarks/wrapped_angular/volume_labels.py) $E$ is a positive semidefinite kernel plus a diagonal with variance at least $0.3^2(1-0.5)=0.045$. For $n$ rows the conditional posterior variance of $X$ is

$$
(1/16+\mathbf 1^TE^{-1}\mathbf 1)^{-1}\ \ge\ v=(1/16+n/0.045)^{-1}.
$$

Integrating over the nuisance variables, including exact latent readings in any fixed reporting intervals, gives a Gaussian mixture with common variance floor $v$. Split off that variance from every component. The first log-volume posterior has a representation $M+\sqrt v Z$ with $Z$ standard normal independent of $M$.

Set $\eta=9\delta/256$. Tilting the first posterior by $e^{\eta X}$ increases $M$ in stochastic order and translates the independent Gaussian term by $v\eta$. The tilt exists since the likelihood is bounded for fixed measurements and the prior has all exponential moments. By the slope bound the second posterior likelihood ratio relative to this tilted law is nondecreasing. Thus the second posterior dominates the first translated by $v\eta$. Every interior log quantile increases by at least that amount. With $\delta=\log 100$ the lower shifts at 42, 123 and 76 rows are only about 0.000173, 0.000059 and 0.000096. The size of a scientifically meaningful change still has to be estimated.

Uniform prior shifts cannot teach us which centre is plausible in nature. The [fresh simulation design](replication/DESIGN.md) asks about numerical precision. Transfer requires [a separate predictive test](../calibration/BLIND.md).
