# Can the available summaries determine the probability of several reports together?

**Three sites can have independent pairs and still disagree on the chance of three simultaneous detections.** This matters when checking whether a reconstructed field could give a pattern of upper limits, lower limits or other binary reports. The chance of a joint event depends on what the sites share.

[Synthetic exercise without dependencies](../research/SHORT.md#a-three-site-calculation-with-no-case-files) · [Exact calculator](../../benchmarks/report_moments.py) · [Independent checks](../../tests/test_report_moments.py)

This is a mathematical diagnostic developed on invented inputs. It neither fits a tephra deposit nor changes the [treatment of reported bounds](reported-minimum-fitting.md). The formulas below give sharp bounds **within a stated class of laws**. They are identification limits for fixed probabilities. They do not incorporate uncertainty in those probabilities.

## Start from the question the observation can answer

Let $R_i$ indicate that report $i$ has the specified outcome. A measurement exceeding a known instrument threshold is one example. A note that a section is incomplete may instead describe a selection process. Before coding it as a binary trial, establish why those events are comparable, what was observed, what was held out and what was known beforehand. Use fixed sites and targets. All probabilities below condition on the same training evidence.

If all reports are independent conditional on a shared state $Z$, and $h_i(Z)$ is the conditional probability of a match at site $i$, then

$$
P(\text{all match})=E\!\left[\prod_i h_i(Z)\right].
$$

Draw the shared state **once per joint prediction**. Integrate any remaining dependent errors jointly. Using a new state for each location can erase dependence. Multiplying the resulting marginal probabilities would address a different model. The formula also requires that the state is sufficiently informative to give conditional independence. A field coarsened to a list of signs may fail this condition.

## A continuous check of the three-site example

1. Let the three signs be a fair pair of independent signs and their product, or a fair pair and the negative of their product. In either construction every pair has the same law. One construction has one or three positive signs. The other has zero or two.
2. Give each sign an independent absolute standard normal magnitude. The three variables now represent signed log-depth deviations from a threshold. Each pair has two independent standard normal variables. The triple is dependent because its sign product is fixed.
3. Add independent standard normal errors and report a positive deviation. Given a positive latent sign, the probability of a positive report is $3/4$. Given a negative sign it is $1/4$. To see this, compare the two independent identically distributed magnitudes when the signs oppose. Each magnitude has probability $1/2$ of winning. The errors and magnitudes are independent across sites, conditional on the signs.
4. Every reported pair of continuous deviations is bivariate normal with independent components of variance two. Yet the three-report probability is $7/64$ or $9/64$. Under a **jointly multivariate normal** field with the same pairs, the diagonal covariance implies independence and the probability would be $8/64$. Joint normality is a substantive extra assumption. Mixtures of Gaussian fields need a separate check.

One can also retain every proper marginal of a correlated Gaussian without fixing the joint event. For dimension $n\ge3$, take any nonsingular Gaussian density $g$ and $h(x)=1_{(0,1]}(x)-1_{[-1,0)}(x)$. Add or subtract $\epsilon\prod_i h(x_i)$ with $0<\epsilon<\min_{[-1,1]^n}g$. The densities stay nonnegative. Integrating out any coordinate eliminates the perturbation, since $h$ has integral zero. The all-positive probability moves up or down by $\epsilon$. This construction concerns a continuous law without the binary observation restriction below.

## What can be bounded from two moments?

Take $n\ge2$. At each site a binary state $S_i$ takes value one if the latent condition holds. The expected fraction of ones is $p$. The average of $P(S_i=S_j=1)$ over distinct pairs is $b$. For the total $K=\sum_i S_i$ the two known moments are

$$
m=E K=np,\qquad s=E[K(K-1)]=n(n-1)b.
$$

First suppose that given the complete binary vector the reports are independent with match probabilities $q_0$ and $q_1$ determined by the site's own state. Then the required probability is $E f(K)$, where $f(k)=q_1^k q_0^{n-k}$. A factor with exponent zero is one. This reduction permits different latent dependencies with common reporting rules.

The following three interpretations give different answers even for the same reported marginal $1/2$ and pair probability $1/4$ at three sites.

| Information available | Sharp range for all three |
|---|---|
| Only the two reported moments | $[0,1/4]$ |
| Also the common independent reporting process with $q_0=1/4$, $q_1=3/4$ | $[7/64,9/64]$ |
| Mutual independence of all three reports with equal marginal $1/2$ | $1/8$ |

To use only report moments, count reports directly with $q_0=0,q_1=1$. With a known common reporting process write $r$ and $t$ for the reported counterparts of $p$ and $b$. For $d=q_1-q_0\ne0$,

$$
p=\frac{r-q_0}{d},\qquad b=\frac{t-2q_0 r+q_0^2}{d^2}.
$$

Check the implied latent probabilities and moment feasibility. If $d=0$, consistency requires $r=q_0,t=q_0^2$ and the joint probability is $q_0^n$. The calculator's `from_reports` implements these cases. Treating uncertain or rounded moments as exact can produce a spurious incompatibility. Revisit their precision and conditioning when a check fails.

### Constructing the two extremal count laws

For $k=\lfloor m\rfloor$, feasibility requires $0\le m\le n$ and

$$
2k m-k(k+1)\ \le\ s\ \le\ (n-1)m.
$$

The lower inequality follows from $(K-k)(K-k-1)\ge0$ for integer counts. The upper follows from $K(n-K)\ge0$. Both are attainable at fixed $m$ by mixing the two adjacent counts or mixing zero with $n$. A mixture of these laws fills the interval.

For $m>0$ take $a=\min(n-1,\lfloor1+s/m\rfloor)$. Use the count law

$$
w_a=\frac{a m-s}{a},\qquad
w_{a+1}=\frac{s-(a-1)m}{a+1},\qquad
w_0=1-w_a-w_{a+1}.
$$

These masses recover both moments. The definition of $a$ gives the two nonnegative interior weights. The remaining numerator in $w_0$ is $s-2am+a(a+1)\ge0$, by the same integer inequality. At $m=0$ use a point mass at zero. Obtain the other law by repeating this construction for $n-K$ with moments $n-m$ and $s-2(n-1)m+n(n-1)$, then reflecting the counts back.

Each law is attainable by selecting a uniform subset conditional on the count. In fact this construction realizes the common marginal $p$ at every site and the common joint $b$ at every pair. Thus the bounds are sharp for the averages alone and also for equal specified site and pair values. If known site-specific moments are unequal, their averages still give valid outer bounds for common reporting rules. The uniform witnesses may then violate the additional constraints.

### Why the bounds hold

Suppose $f$ has nonnegative third forward differences on the integer grid. Interpolate $f$ by a quadratic through $0,a,a+1$. At any other integer $x$ the remainder is a third divided difference times $x(x-a)(x-a-1)\ge0$. Thus the quadratic is a lower bound. For the reflected support the factor is $(x-n)(x-j)(x-j-1)\le0$ for some adjacent counts $j,j+1$, giving an upper bound. Expectations of these quadratics depend only on the known moments. The constructed laws attain those expectations exactly because their support lies at interpolation nodes.

For completeness, the sign on adjacent nodes suffices. In any nonconsecutive quartet of nodes with endpoints $u,v$, insert a missing integer $z$ strictly between them. The third divided difference is a convex combination of the two third divided differences obtained by replacing $v$ or $u$ with $z$, with respective weights $(z-u)/(v-u)$ and $(v-z)/(v-u)$. This follows by collecting coefficients in the divided-difference formula. Both spans decrease. On consecutive nodes the divided difference is the third forward difference divided by six. If there are only three nodes in the entire grid, the moments already determine every count probability.

For common channels, $\Delta^3 f(k)=q_1^k q_0^{n-k-3}(q_1-q_0)^3$. Hence the first law minimizes the probability when $q_1\ge q_0$. Reverse the two roles for decreasing channels. The formulas include zero, one, identical reporting probabilities and count laws with fewer than three support points.

## Different thresholds or reporting processes

With different site probabilities $q_{0i},q_{1i}$, assume the latent state vector is **exchangeable** so every subset of size $k$ is equally likely conditional on $K=k$. Now

$$
f(k)=\frac{[z^k]\prod_{i=1}^{n}(q_{0i}+q_{1i}z)}{\binom{n}{k}}.
$$

Here $[z^k]$ selects a coefficient. The calculator multiplies the polynomials using exact fractions. When every response is increasing in its local state, expand each factor of the conditional success probability as $q_{0i}+(q_{1i}-q_{0i})S_i$. The expected product given $K=k$ is a nonnegative combination of $\binom{k}{j}/\binom{n}{j}$ for $j=0,\ldots,n$. Taking three forward differences leaves each term nonnegative by Pascal's identity. For decreasing channels consider the complemented state.

Mixed directions need care. If the third differences change sign the calculator enumerates every feasible count law supported on at most three counts. There are only three linear constraints including normalization. Any feasible law with more than three positive masses admits a nonzero perturbation preserving all constraints in both directions, so it cannot be an extreme point. The finite linear objective attains its bounds at extreme points.

For example let $n=4$, $p=1/2$, $b=1/4$. Require success at the first two sites and failure at the other two, with error-free reports. Given the count, the joint probability is zero except at $K=2$, where it is $1/6$. Both three-count interpolation laws give $1/12$, missing **both** extremes.

| Counts | Probabilities in that order | Joint event |
|---|---|---|
| 1, 3 | 1/2, 1/2 | 0 |
| 0, 2, 4 | 1/8, 3/4, 1/8 | 1/8 |

Both laws have mean two and variance one. At least a quarter of the mass must lie away from two since squared deviations cannot exceed four. The second law attains this minimum. To code some observations in the opposite direction, transform the relevant individual probabilities first or keep the original states and use mixed response functions. An average pair statistic alone need not determine the average after selective reversal.

## When would the calculation be inappropriate?

- **Conditional independence at the wrong level.** Let $Z,G_1,G_2,G_3$ be independent standard normals. Put $S_i=1\{Z>0\}$ and $R_i=1\{G_i<Z\}$. The conditional match probabilities given the binary vector are $1/4$ or $3/4$, by symmetry. The reports share the magnitude of $Z$. Their actual joint probability is $1/4$ because $Z$ must be the largest of four. Incorrectly imposing independent reports given only the signs would force $7/32$. Knowing the two conditional probabilities is insufficient.
- **Spatial asymmetry.** A distal sector and a near-vent transect need not be interchangeable. Even equal pair probabilities do not justify exchangeability. For heterogeneous reporting and known nonuniform geometry use the full joint law or preserve the individual constraints in a larger optimization.
- **Spatially varying prediction error.** A mathematical witness says nothing about plausible physical correlation length, survey timing or preservation. Compare to joint predictions under a common model with held-out responses removed, explicit local variation and a documented repeated-observation law. Separate the probability of a pattern chosen after inspection from performance on a predeclared prediction.

A [separate exact calculation](report-selection.md) shows how naming the sites can change the ranking of two models. For eight sites a reversal can persist when every six-site distribution agrees. Matching all seven-site distributions prevents it for the stated fixed targets.

## Reproduce and challenge

~~~sh
python -IS benchmarks/report_moments.py
python -IS benchmarks/report_moments.py --sites 4 --both 1/3
python -m pytest -q tests/test_report_moments.py
~~~

The default command gives the $7/64$ and $9/64$ example. The second uses a correlated pair constraint and gives $55/768$ and $29/256$. `--p` and `--both` take the latent moments. The Python functions accept fractions, integers or decimal and fractional strings. Supply exact inputs. For the mixed example use

~~~python
from benchmarks.report_moments import exchangeable_bounds

low, high = exchangeable_bounds("1/2", "1/4", [(0, 1), (0, 1), (1, 0), (1, 0)])
print(low.probability, high.probability)
~~~

The [checks](../../tests/test_report_moments.py) enumerate distinct three-count bases on small grids, construct all reported triples from two latent bits plus three errors, and independently compare nonidentical channels against quadratic bounds over every integer count. A separate derivation with rational arithmetic found the common-channel formulas and identified the common-factor and mixed-direction counterexamples. These are algebraic and implementation checks. They leave field validation open.
