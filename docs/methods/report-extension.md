# Which joint reporting laws are still possible?

In the [eight-site exercise](report-refitting.md) all distributions on seven sites or fewer are known exactly. Is that enough to tell a forecaster which side of a threshold is more likely at site 8, after seeing the other seven? **Even positive association leaves some predictions ambiguous.** In this example conditional independence given a common reporting probability fixes these predictions. Some survey error probabilities still vary.

[Exact bounds and certificates](../../benchmarks/report_extension.py) · [Checks](../../tests/test_report_refitting.py) · [Portable checks](../../scripts/README.md#research-packets)

All numbers are for invented binary reports. The mathematics concerns population laws. The integer $m$ below measures the strength of a symmetry assumption. It has no interpretation as a target sample size or a count of independent validation stations. Location, preservation and survey practice can make exchangeability implausible for fallout observations.

## The assumptions matter

For $j$ positives let $p_j$ be the probability of **one specified raw vector** under the reference mixture, with rates $(i+1)/10$ and weights $(10-i)/54$ for $i=0,\ldots,8$. Its probability under any compatible binary law is $u_j(t)=p_j+(-1)^j t$. The change in probability of all eight positive is therefore $t$. Write $\mu_j$ for the reference probability of positives at $j$ designated sites irrespective of the rest, including $\mu_0=1$. Only $\mu_8$ can change. It starts at $28456613/900000000$.

Here are the sharp limits on $t$, rounded for comparison and scaled by one million. Each row has the same seven-site constraints.

| Additional assumption | Lower × 10⁶ | Upper × 10⁶ |
|---|---:|---:|
| None | −1763.703 | 1837.330 |
| Nonnegative pair association given each setting of the other six | −215.968 | 203.808 |
| Extend to 50 exchangeable reports | −19.562 | 37.287 |
| Extend to 51 exchangeable reports | −19.181 | 36.570 |
| Independent given a shared rate on [0,1] | −5.649 | 19.067 |
| Independent given a rate on the original nine values | −0.640 | 0.667 |

The program gives exact rational endpoints. The seven-site constraints already force the raw eight-report law to be exchangeable here. Extending it to a larger exchangeable law is stronger.

### When does a prediction change?

If $j$ of the other seven reports are positive, the conditional probability at the held site is

$$
u_{j+1}(t) / (u_j(t)+u_{j+1}(t)).
$$

The denominator is fixed and positive. For a unique optimal binary classifier under equal error costs, compare the numerator with half the denominator. The same strict-majority decision is uniquely optimal for **every** input exactly when

$$
-13783/25000000 < t < 2761/75000000 .
$$

The upper threshold is about 36.813 per million, between the 50- and 51-report upper limits. The lower one is about −551.320 per million. Thus extension to 51 reports forces all these modes to remain unique and unchanged, whereas 50 still permits a reversal at four positives. Dropping a site from a larger exchangeable law gives a smaller one, so the transition is sharp. For a learner using at most **six** other reports, the probability of a target and its training vector together is fixed by the assumed proper marginals. These smaller-information decisions need no extension assumption.

For the association row, fix the other six reports with $j$ positives. The nonnegative determinant condition on the two remaining bits is

$$
u_j(t)u_{j+2}(t) - u_{j+1}(t)^2 \ge 0 .
$$

The quadratic terms cancel. Intersect the seven resulting linear inequalities with the feasible range. Their intersection is $[-6168591/28562500000,16546673/81187500000]$. All cells here are positive. Equivalently these are the elementary face conditions for multivariate total positivity of order two. Here is why the face condition gives positive association, meaning nonnegative covariance between any two increasing functions. Use induction on the number of bits, starting with a single bit. Conditional on the last bit, both slices inherit the face inequalities. The likelihood ratio of the 1 slice to the 0 slice is increasing coordinate by coordinate. By association in the 0 slice, reweighting by that ratio increases or preserves expectations of increasing functions. Hence both conditional expectations are increasing in the last bit. The conditional covariance and the covariance of those expectations are both nonnegative.

Nonnegative **unconditional** correlations alone would be weaker. They are already fixed by the marginals. Requiring extension to 15 reports forces all strict face inequalities here, while extension to 14 can violate them. The 50-report counterexample to majority therefore survives even strong positive dependence.

## Check a finite population without trusting the search

Let $K$ be the total number positive among $m$ exchangeable reports. Conditional on $K$, all assignments with that count have equal probability. The probability that a specified subset of $j$ reports are all positive is

$$
E\binom{K}{j} / \binom{m}{j}.
$$

Equalities for $j=0,\ldots,7$ fix all expectations of polynomials in $K$ through degree seven. They also give every required proper marginal by inclusion and exclusion. The eighth ratio is $\mu_8+t$. This is a finite linear optimization over nonnegative masses on the integers $0,\ldots,m$.

Each endpoint in the [program](../../benchmarks/report_extension.py) comes with eight distinct integer nodes $a_i$ and masses $w_i$. A reader can check optimality without repeating the optimization.

1. Check nonnegativity, total mass one, seven prescribed moments and the proposed eighth moment using the displayed formula.
2. Evaluate $P(k)=\prod_i(k-a_i)$ on **every integer** from 0 to $m$. A lower certificate requires $P\ge 0$ everywhere on this grid and an upper certificate requires $P\le 0$. This holds on the integers even if the sign differs between them.
3. The candidate has $E P(K)=0$. For any two feasible laws, the change in $E P(K)$ equals $8!\binom{m}{8}$ times the change in $t$, since lower powers cancel. The sign check proves the bound. Allocating the positives uniformly at each count proves attainability. Mixtures give all intermediate values.

For example, the active counts for the upper limit at $m=50$ are 0, 8, 9, 22, 23, 39, 40, 50. At 51 they are 0, 8, 9, 23, 24, 39, 40, 51. The two upper shifts are $1559885381/41834700000000$ and $124527707/3405150000000$.

The solver starts from the reference mixture of binomials. On any nine distinct nodes the signed direction with entries $1/\prod_{j\ne i}(a_i-a_j)$ annihilates polynomials through degree seven and integrates the leading coefficient at degree eight. This follows by comparing the leading term of Lagrange interpolation. Eliminate mass until at most eight nodes remain. A count violating the sign test can enter along a direction increasing or decreasing the eighth moment as requested. The simplex pivots take the lowest-index eligible entering count and the lowest-index leaving count among ties. The tests independently project the resulting laws to the raw eight-bit cells by sampling without replacement and reconstruct masses using Lagrange interpolation.

## Allow a common reporting probability

For independent Bernoulli reports given $Q$, the moments are ordinary moments $E Q^j$. Matching the first seven still leaves the eighth variable.

**Nine prescribed rates.** There is a one-dimensional null space for changes to nine weights satisfying the eight moment equations, including normalization. The alternating coefficients $(-1)^i\binom{8}{i}$ span it. The eighth moment changes by $8!/10^8$ per unit coefficient. Nonnegative weights give $[-1/1562500,1/1500000]$. An endpoint drops a rate. If all nine weights must stay positive, these two endpoints are excluded.

**Any rate in [0,1].** Let $R$ be the monic quartic orthogonal to all lower powers under the reference measure, and $S$ the monic cubic orthogonal to all lower powers under the measure weighted by $Q(1-Q)$. The script constructs their values by orthogonalizing monomials with exact fractions. The reference has nine distinct interior atoms, so both constructions are nonsingular. Nonnegativity under any competing measure gives

$$
-E_0 R(Q)^2 \le t \le E_0[Q(1-Q)S(Q)^2].
$$

The two integrands have leading coefficients +1 and −1, respectively. Their lower-degree terms have unchanged integrals. The endpoints are $-143/25312500$ and $143/7500000$.

To see that these bounds are sharp, each monic polynomial has as many distinct sign changes inside (0,1) as its degree. Otherwise its product with the factors at the sign changes would have a nonzero integral of one sign, contradicting orthogonality to that lower-degree product. For the lower endpoint interpolate at the four roots of $R$. For the upper endpoint use the three roots of $S$ and 0 and 1. In each rule use the integrals of the cardinal interpolation polynomials as weights.

Polynomial division by $R$ or by $Q(1-Q)S$ makes the remainder small enough to interpolate, and the discarded term integrates to zero through total degree seven. Thus both rules match the proper marginals. For the first rule, integrating squared cardinal polynomials shows each mass is positive. For the second, use $Q(1-Q)$ times the squared cardinal polynomials on the three interior nodes for their masses. For 0 and 1 use $(1-Q)S^2$ and $QS^2$ respectively. Each test polynomial is nonnegative, has positive reference integral and is nonzero at only the chosen node. These probability measures make the corresponding bound an equality. Their support need not be on the original grid.

## Refitting the rule under each law

The [pooled examples](report-refitting.md) use a common rule. What if the forecasting procedure itself uses the rival joint law? Consider leave-one-out prediction, now using each law's own conditional mode. At a tie select 0. The expected cost of an individual optimal decision is continuous at the tie, since either choice incurs the same conditional error. A joint count can jump.

For a raw vector with $r$ positives, a positive site sees $r-1$ other positives while a negative site sees $r$. Write $g_j=1$ when $u_{j+1}>u_j$ and 0 otherwise. Omit empty terms at the endpoints. The error count is

$$
r(1-g_{r-1})+(8-r)g_r .
$$

For this family there are no vectors with exactly seven errors. The following are the raw counts producing all eight wrong, in order across the feasible range. Let $t_j=(-1)^j(p_{j+1}-p_j)/2$ denote a switch. Here $L,U$ are the two unrestricted endpoints.

| Range of $t$ | Counts $r$ giving eight errors |
|---|---|
| $[L,t_2)$ | 2, 4, 6 |
| $[t_2,t_5]$ | 4, 6 |
| $(t_5,t_4)$ | 4 |
| $[t_4,t_3]$ | 5 |
| $(t_3,U]$ | 3, 5 |

For each row sum $\binom{8}{r} u_r(t)$ over the indicated counts. At $t_3=30371/75000000$ the tail probability is $601601/7500000$ (about 8.02%). Immediately to the right it approaches $756217/3750000$ (about 20.17%). That upper limit is never attained. The final row spans the entire sharp probability range $[19327/468750,756217/3750000)$ and the other rows lie inside it. An interval computation that plugs in only the two endpoints of the raw law would miss the jump.

## Reproduce and challenge

~~~sh
python -IS benchmarks/report_extension.py
python -m pytest -q tests/test_report_refitting.py
~~~

The first command requires the script and standard Python 3.11 or 3.12. The exact-arithmetic checks cover the two boundaries of the feasible shift, each interior tie and both side limits. The reported law and criteria were chosen for mathematical study. The finite threshold and switching cases arose during independent exploration. They do not estimate their frequency in volcanic surveys.

A useful extension is to change the loss of underprediction relative to overprediction. Derive the new decision threshold before testing it, then compare one fixed held block with overlapping training sets. Decide what field evidence would justify treating sites as interchangeable.
