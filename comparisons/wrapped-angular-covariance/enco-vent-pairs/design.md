# Can pairwise dependence settle more of the vent comparisons?

[Marginal calculation](../enco-vent/README.md) · [Finite contrasts](../enco-vent/design.md#separate-finite-contrasts) · [Frozen evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence)

The earlier marginal bounds leave seven of 29 historical models on both sides of probability one half for any outward increase from the vent to 1 km. Adjacent bearings may have similar contrasts, while opposing rays can respond very differently to the same local dipole. Use selected bivariate probabilities to tighten the bounds. This is a development supplement based on that result. Preserve the first calculation unchanged.

## Population and estimand

Use the same 29 historical regional Gaussian mixtures, with input and packet digests, training rows and component checks as in the [earlier design](../enco-vent/design.md). Use all positive stored weights and the stored coefficient means and covariance matrices. No prior or fitted model changes. Work conditionally on one mixture component before any averaging.

Keep the 16 bearings at 22.5° increments clockwise from north. Test the four contrasts shown in the earlier figure, from 0 to 0.1, 0 to 1, 1 to 3 and 3 to 10 km on the authalic sphere. For each, and separately for $f=1,2$, let $A_i$ be the event that the log thickness increase on ray $i$ strictly exceeds $\log f$. Our target is $\Pr(\bigcup_i A_i)$ on these 16 rays. No independence among rays, interpolation, physical crater radius or observation of thickness at the vent is assumed.

Use the 16 adjacent pairs including the seam and the eight diametrically opposed pairs. For each edge write $p_i=\Pr(A_i)$ and $I_{ij}=\Pr(A_i\cap A_j)$. Retain the following bounds, allowing a pair enclosure $I^-_{ij}\le I_{ij}\le I^+_{ij}$.

## From pairs to a union

1. Repeat the original lower and upper endpoints $\max_i p_i$ and $\min(1,\sum_i p_i)$ for comparison.
2. Raise the lower endpoint to at least the largest $p_i+p_j-I^+_{ij}$ over all checked pairs. Retain the adjacent-only result separately.
3. For any spanning tree $T$, the Hunter–Worsley bound gives an upper endpoint
$$
\min\left(1,\sum_i p_i-\sum_{ij\in T}I^-_{ij}\right).
$$
Indeed, if $k$ events occur, at most $k-1$ tree edges have both events occur when $k>0$, and none do for $k=0$. Subtract these edge indicators from $k$ and take expectations. A star is the Kounias special case. Subtracting all the edges of a cycle is not valid in general.
4. On the cycle, delete exactly one edge of smallest $I^-_{ij}$. Then use a maximum-weight spanning tree on the full 24-edge graph with weights $I^-_{ij}$. Compare both results. Use stable edge order for ties, starting with adjacent pairs in bearing order and then the eight opposing pairs in order of the smaller index. Optimize separately in each component. Maximizing the subtracted sum cannot weaken the bound.

Integrate each endpoint separately with the component probabilities. Classify each of the 232 cases relative to 0.5, keeping the classifications of the marginal, adjacent and 24-edge calculations. Treat equality or a distance of at most $10^{-8}$ from the decision boundary as unresolved. Report changes in bracket width and in classifications, retaining ties, inconclusive cases, and results for the two union bounds even if they coincide. A reduction is a consequence of the model's conditional covariance. It provides no new geological evidence.

## Bivariate calculation

For the log contrast minus $\log f$, let $m_i$ denote the conditional mean and $u_i$ its coefficient basis difference times a Cholesky factor of the conditional covariance. Then $s_i=\|u_i\|$ and $p_i=\Phi(m_i/s_i)$. A zero deviation uses the exact deterministic strict comparison. Otherwise the correlation is the inner product of the normalized rows. Near either perfect correlation compute $1\mp\rho$ from half the squared norm of the difference or sum of unit rows, avoiding cancellation. Keep both $\log p_i$ and $\log(1-p_i)$ from separate normal tails.

For each ray use the less probable of $A_i$ and its complement, taking $A_i$ on a tie. For the two chosen outcomes the joint probability is $R=\Phi_2(a,b;\rho')$, with $a=-|m_i/s_i|$, $b=-|m_j/s_j|$ and the sign of $\rho'$ reversed from $\rho$ if exactly one outcome was complemented. Write $u=\Phi(a)$ and $v=\Phi(b)$. The other three cells have probabilities $u-R,v-R,1-u-v+R$. This recovers every pair event and its complement without using an independence approximation.

Use Owen's $T(h,t)=(2\pi)^{-1}\int_0^t\exp[-h^2(1+w^2)/2]/(1+w^2)\,dw$. With $a,b<0$ and $s=\sqrt{1-\rho'^2}>0$ the same-sign identity is

$$
R=(u+v)/2-T(a,(b/a-\rho')/s)-T(b,(a/b-\rho')/s).
$$

For $a=0$ use $R=v/2+T(b,\rho'/s)$, and interchange coordinates for $b=0$. For two zeros use $1/4+\arcsin(\rho')/(2\pi)$. Perfect positive correlation gives $\min(u,v)$ and perfect negative correlation gives zero for these two rare outcomes.

For $u$ or $v$ below $10^{-12}$ retain the full Fréchet interval $[0,\min(u,v)]$ for $R$, including exact zeros. This loses at most $10^{-12}$ per pair while preserving very small tails in natural logs. Else widen nondegenerate Owen estimates by $10^{-12}$ on both sides and intersect with the Fréchet interval. Investigate raw violations larger than $10^{-12}$ before clipping. Record the number of tail substitutions. This is a numerical allowance, without a directed-rounding guarantee.

Compute small sums and differences in log space or after scaling by the largest probability in a component. In particular, the pair lower bound can use one minus the probability of neither event. For a tree rooted at $r$, its untruncated upper is equivalently
$$
p_r+\sum_{i\ne r}(p_i-I^-_{i,\mathrm{parent}(i)}).
$$
Each difference is a cell upper for the event that the child occurs and the parent does not. This representation permits summing nonnegative terms. For the complementary lower endpoint subtract this sum from $1-p_r$, flooring at zero. Keep separate natural logs of the event and complementary endpoints so a probability rounded to zero or one does not create a false impossibility claim. Preserve exact structural endpoints and identify any vacuous lower bounds.

## Controls and limits

* Compare the Owen identities to independent conditional normal integration on both correlation signs, both sides of zero, a zero threshold, orthants, near-perfect correlations and perfect limits. Test positive and negative 40-standard-deviation tails and deterministic ties. Test asymmetric row scaling and repeated coefficient rows.
* Compare the maximum spanning tree with an independent algorithm on random and tied graphs. Test the cycle formula and a counterexample to subtracting all cycle edges. Confirm 15 selected edges and connectedness by construction. Require the 24-edge lower and upper to improve or equal the adjacent results, which must improve or equal the marginal results.
* Check bounds against independent Gaussian rays, a common Gaussian factor with positive and negative signs, and two independent standard Gaussian factors projected onto the 16 evenly spaced unit directions. For the latter at a common positive threshold $c$, the exact union probability is the average of $\exp[-c^2/(2\cos^2 t)]$ over $-\pi/16\le t\le\pi/16$ by conditioning on the polar angle. At $c\le0$ it is one by symmetry and continuity. Use independent positive quadrature.
* Check the marginal endpoints against every corresponding original [direct](../enco-vent/contrasts.csv.gz) and [small-probability](../enco-vent/small-log.csv) entry. Require absolute discrepancies below $10^{-8}$ in probabilities and finite log discrepancies below $10^{-8}(1+|\log p|)$ for the tiny rows. Verify normalization and complementary sums. Preserve numerical discrepancies, investigate larger errors and withhold affected conclusions. Logarithms of zero bounds may be negative infinity. An upper equal to one alone gives no positive lower bound on the complement.
* Use one worker and process covariance groups or smaller blocks separately. Keep the full mixtures for every comparison and report CPU cost. The finite-set upper is not an upper for arbitrary bearing. Lower bounds still apply to the union over all bearings. The results do not concern exact joint laws of omitted labels or physical total volumes.
