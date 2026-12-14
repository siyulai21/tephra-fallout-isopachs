# Conditional simulation precision on the 252 prospective runs

The [original challenge](../DESIGN.md) scores interpolated empirical quantiles from the production draws. Keep those scores and all failure statuses. The [historical follow-up](conditional/) showed that numerical variation can reverse a threshold decision. This supplementary protocol is fixed during the prospective fits, after seeing progress counts and numerical pass flags but before inspecting any prospective accuracy or inclusion outcomes. Run the comparison only after all 252 receipts have passed the [checkpoint audit](../RUNS.md#restart-and-verify).

## What is fixed and what is random?

For each survey and requested model, condition on all of the following.

* The fitted all-site regional posterior, including the screening and censor-correction approximations, mixture weights, geometry, numerical covariance eigensystems and any eigenvalue clipping. Treat these as fixed, even if a posterior check reports a warning.
* The final annular integration grid and summation method for a coherent field. A field has one component and one coefficient vector everywhere. Its volume is one random variable. Its many grid cells and the two grids on which it was integrated do not contribute independent draws.
* The analytic total $v$ and the fixed survey inputs. Only the conditional simulation of whole volumes is considered. The generator, sites, empirical knowledge of a physical eruption, model uncertainty, accuracy of the fitted posterior and spatial integration error are outside this calculation.

The [fixed fitter](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/fitting.py) supplies no separately sampled local source excess in these runs. Check that every saved source refinement is zero. For each fixed budget $m=256,1024,4096,16384,65536$, the [coherent sampler](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/field.py) draws two populations, with generators seeded from 72821 and the population index. Each uses one independent uniform in each of $m$ equal-probability bins of the component CDF and a fresh independent normal vector for that selection. Normals are generated in batches by selected covariance group. Conditional on the selection indices those disjoint vectors are still independent. The assignment chooses their transforms, with no vector shared across fields. Under the idealized independence of the generator outputs the $n=2m$ fields at a fixed budget are independent. They are generally **not identically distributed**. Their mean probability of any fixed event equals that event's probability in the target mixture because the bins tile its CDF.

The dependence within a coherent field is intentional. Reusing random streams across budgets, models and surveys induces other dependencies. The simultaneous argument needs no independence across those comparisons. The bound does require independent draws within a fixed budget, conditional on the fitted numerical model. Earlier randomized Sobol likelihood calculations and the two Sobol footprint grids are never counted here. An ensemble sharing a stochastic coefficient vector or scrambled net across draws would require its own argument.

## One error budget

Protect five quantities per run simultaneously at 95% against conditional simulation error. These are $F_{<}(v)=P(V<v)$, $F_{\le}(v)=P(V\le v)$ and the lower generalized-inverse quantiles $Q_p$ at $p=0.025,0.5,0.975$. Keep both versions of the truth event to handle a possible mass at a threshold. For each one-sided bound use

$$
B=\log(2\cdot5\cdot252\cdot5/0.05).
$$

The factors cover two tails, five candidate budgets, 252 runs and five targets. The same budget applies irrespective of which draw count passed the [stopping checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/integrate.py). Potential results at all five budgets are defined by the fixed simulation procedure even when only the stopping budget is retained.

For an indicator with bin probabilities $p_i$ and average $p$, concavity of $\log(1-p_i+p_i e^t)$ in $p_i$ bounds the log moment generating function of its sum by $n\log(1-p+p e^t)$. Use the [binary Chernoff inversion](PLAN.md) $n\,\mathrm{KL}(k/n\Vert p)\le B$ for each truth count $k$. For quantile $Q_p$ the mean probability of $V\le Q_p$ is at least $p$ and that of $V<Q_p$ at most $p$. Thus the lower tail of the former count and the upper tail of the latter are each bounded by the corresponding inequality at $p$. This requires no strict monotonicity of the volume CDF.

For each $p$ let $i$ be the smallest accepted integer $k$ and $j$ one plus the largest. With one-based order statistics, report $[V_{(i)},V_{(j)}]$, using zero and infinity at ranks zero and $n+1$. Cross-check integer ranks against the independent fixed-threshold CDF inversion. These inequalities allow ties. Never multiply the effective sample size by the number of sites, scramble points or model settings.

## Interval consequences

Let $l_q,h_q$ be the confidence limits on each quantile $Q_q$ and $a,b$ the limits on $F_{\le}(v)$, $c,d$ the limits on $F_{<}(v)$. Apply the following rules for the conditional equal-tail interval.

* The truth lies below the lower endpoint if $b<0.025$ or $v<l_{.025}$. It lies above the upper endpoint if $c>0.975$ or $v>h_{.975}$.
* It lies inside if $(a\ge0.025\ \text{or}\ v\ge h_{.025})$ and $(d<0.975\ \text{or}\ v\le l_{.975})$. An equality at an endpoint counts as inclusion.
* Otherwise the decision is unresolved. Code lower and upper possible inclusion as 1 and 1 for inside, 0 and 0 for either exclusion, 0 and 1 for unresolved. Check for incompatible statuses.

For $x=\log Q_{.025}$, $y=\log Q_{.975}$ and $z=\log v$, the registered log interval score for the underlying quantiles is

$$
(z-x)+40(x-z)_+ +(y-z)+40(z-y)_+,\qquad x\le y.
$$

Bound each of the two terms in its own endpoint range. Its minimum occurs at $z$ clipped to that range, its maximum at one of the endpoints. Add the lower limits and the upper limits. This gives a valid enclosure even when ordering excludes a corner. Similarly bound log width by endpoint differences, with zero as a lower limit, and bound the exploratory absolute log error of the coherent median. Retain zero or infinite bounds explicitly if an endpoint rank is unavailable. The integrated pointwise median map and its point error are unchanged.

For the original arm and model contrasts use opposite corners for lower and upper differences. Average lower limits and upper limits separately within each predeclared group. Report all runs, and separately those meeting the original numerical checks. For a paired group the restricted subset requires both checks. Simultaneous coverage protects statistics of these observed subsets without claiming the converged surveys are representative. Use the original equal weights, show denominators and retain missing summaries for empty subsets. Mark only ranges entirely on one side of zero as numerically separated. These bounds permit dependence, including shared seeds across the compared runs. A lack of separation is inconclusive.

If archives are incomplete, inconsistent or unverifiable, delay the comparison and identify the missing evidence. For a valid archive with an inapplicable independence argument, numerical failure, inconsistent inversion or incompatible inclusion decisions, report the problem and use vacuous limits for the affected trial. Use $[0,1]$ for probabilities and inclusion, $[0,\infty]$ for positive endpoints and nonnegative scores, and propagate these through all paired summaries. Retain and label original numerical warnings. No protected claim about the entire simultaneous family follows from an unresolved failure of the probability calculation. This procedure supplies conditional numerical error limits only and leaves the primary assessment intact.
