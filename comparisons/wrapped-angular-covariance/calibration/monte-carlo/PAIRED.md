# Can shared sampling bins sharpen the precision check?

This retrospective extension follows the [fixed-threshold check](PLAN.md). Its 29 archives and 42 historical targets stay unchanged. The original ranges and the two unresolved cases are known. This protocol precedes examining the numbers of discordant draw pairs.

## Where the pairs come from

At each sample budget the [sampler](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/field.py) repeats the same equal-probability bins in two independent populations. For each group its selected row indices are restored to their original positions by `CoherentFields.__call__`. The [volume integrator](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/integrate.py) preserves that order in both arrays. Pair the two draws at the same index **before** any sorting.

Hold fixed the fitted posterior, final spatial integration rule, budget and a volume threshold. In bin $i$ let $X_i$ and $Y_i$ indicate draws at or below the threshold. Under the usual independent random variate assumption they are independent Bernoulli variables with the same mean $u_i$. Different bins are independent, with possibly different means. Let $N=2m$ be the number of draws, $p=m^{-1}\sum u_i$ the true mixture CDF there, $K=\sum(X_i+Y_i)$ the total count, and $D=\sum 1(X_i\ne Y_i)$ the number of discordant pairs.

## Direct bound using discordance

For $0<t<1$, set $c(t)=-t-\log(1-t)$. Then

$$
\mathrm E\left[\exp\{\pm t(K-Np)-c(t)D\}\right]\le1.
$$

To see this, take one pair with success probability $u$. Before centering, the positive exponential moment is

$$
H(u)=(1-u)^2+2(1-t)e^{2t}u(1-u)+e^{2t}u^2 .
$$

This is the quadratic matching $f(u)=e^{2tu}$ at 0 and 1 and matching $f'(1)$ at 1. The Hermite interpolation error $f(u)-H(u)=f'''(\xi)u(u-1)^2/6$ is nonnegative. Center, then multiply the bounds for the independent pairs. Replacing successes by failures gives the other sign. Markov's inequality now gives $|K-Np|\le (L+c(t)D)/t$ except on a set of probability at most $2e^{-L}$.

For $T$ fixed targets and five budgets put $L=\log(2\cdot5T/\alpha)$. The tilt $t$ minimizes the width at a predetermined proxy count $D_0=Nq(1-q)$, so it solves

$$
\frac{t}{1-t}+\log(1-t)=L/D_0.
$$

Use the quantile probability as $q$ for each archive target. For historical CDF bounds use $q=0.025$ in all cases, matching the variance at either inclusion threshold. The tilt uses no observed count, volume or pair differences. The five-budget union covers adaptive stopping.

## Independent comparison by variance

The variance per draw of the sum is $v=m^{-1}\sum u_i(1-u_i)$. The discordance indicators are independent with average success probability $2v$. Put $B=\log(3\cdot5T/\alpha)$. At the fixed threshold compute the upper Chernoff confidence limit for $2v$ using $D$ successes in $m$ trials with one-tail penalty $B$. Take $w$ to be half this upper limit, capped at $1/4$. When testing a specified quantile with known probability $p$, additionally cap $w$ at $p(1-p)$ by concavity.

For either tail of the centered sum, Bennett's inequality for independent centered variables bounded above by one gives an exponent $Nv\, h(|K/N-p|/v)$ where $h(a)=(1+a)\log(1+a)-a$. This exponent decreases as its variance argument increases. Use $w$ for that argument and retain a proposed $p$ when the resulting exponent is at most $B$. If the variance bound holds, any rejection entails a rejection under the fixed true variance. The three one-sided error allowances cover variance underestimation and both tails. No independence between $K$ and $D$ is required. The limiting zero-variance case uses the deterministic mean.

## Verification and interpretation

Use all 87 archive endpoints simultaneously ($T=87$), and separately all 42 historical CDFs simultaneously ($T=42$). Compare each construction at $\alpha=0.05$ to the original Chernoff ranges at the same level. Report a further combination, intersecting original Chernoff and direct paired tests at $\alpha=0.025$ each. This reserves a joint error allowance of 0.05 for the combination. The variance approach is a separate benchmark. Never select whichever separate range happened to be narrowest and call it a 95% result.

At a true continuous quantile the event count and discordance are unknown. Enumerate **every attainable count**, including zero and $N$. Compute discordance in the original pairs at each ordered cut. Keep all accepted cuts, including any disconnected parts. For minimum and maximum accepted count $l,r$, the outer quantile limits are the $l$-th and $(r+1)$-st order statistics, using zero or infinity at the edges. For the combination intersect the sets before taking outer limits. An empty set is a conflict to report, with no resolved result. This procedure protects the fixed true quantile. It makes no claim of coverage over a continuum of arbitrary thresholds. The actual truth threshold in the historical trials is known, so use its own count and discordance.

Compare log widths by archive endpoint, with the number narrower, median paired width ratio and range of ratios. Report historical inclusion classifications and any change. Check the direct moment inequality numerically, enumerate a small heterogeneous example exactly, and compare discordance after sorting against direct threshold counts, including ties. Report inconclusive or wider bounds. All conclusions remain conditional on the fitted model, numerical grid and sampling assumptions in the [original plan](PLAN.md).
