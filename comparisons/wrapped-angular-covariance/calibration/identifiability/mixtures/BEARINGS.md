# Trading radial extent and angular sampling under a smoothness assumption

The [complete-ring design](MINIMAX.md) assumes that an observer can measure an angular mean directly. Here the observer gets **point readings** on circles of fixed positive radius. How much does angular uncertainty cost, and can uneven or adaptive bearings improve a worst-case volume guarantee? Register this extension before calculating its numerical examples. It is motivated by the poor identification of long thinning lengths in the [earlier comparisons](README.md). It uses no eruption observations, model predictions or sealed trial results.

## What must be known about angular variation?

Use the nonnegative exponential mixtures, finite equal-area disk, units, minimum volume $V_0$ and reporting law in [the complete-ring plan](MINIMAX.md#physical-class-and-reporting-convention). Choose all distinct radii $0<r_i<D$ and positive integer counts $m_i$ **before observing anything**. The vent and the antipode are excluded as observing circles. Let $T(r,\theta)>0$ be a continuous thickness field in cm whose full-circle mean is $M_\mu(r)$. Impose only the following additional restriction, with one **known finite bound** $K\ge0$ for the whole field,

$$
|\log T(r,\theta)-\log T(r,\theta')|\le K d(\theta,\theta')
\quad (0<r<D),
$$

where $d$ is shortest angular distance in radians. No derivative need exist at corners. The actual variation may be smaller and depend on radius. No further radial smoothness, directional persistence or amplitude bound is imposed. The field can be isotropic at the vent and rim. This restriction weakens as $K$ grows. It is a sensitivity assumption and cannot be estimated or verified from the present hypothetical examples.

At each chosen site let $y_{ij}\ge0$ in cm and $|T(r_i,\theta_{ij})-y_{ij}|\le\epsilon y_{ij}+a$. There is no stochastic independence or averaging away of error. All choices of reports within these deterministic limits are allowed. The positions are known exactly. Nothing is reported between sites.

## Equal bearings give sharp bounds

For $m$ equally spaced sites, set $x=\pi K/m$ and

$$
P=\frac{e^x-1}{x},\qquad Q=\frac{1-e^{-x}}{x}
$$

with both values one at zero. Within the cell extending $\pi/m$ on either side of site $j$, thickness lies between $T_j e^{-Kd}$ and $T_j e^{Kd}$. Integrate those envelopes and denote the arithmetic mean of the reports by $\bar y$. The complete angular mean satisfies

$$
Q\max(0,(1-\epsilon)\bar y-a)\ \le M\le\
P((1+\epsilon)\bar y+a).
$$

The lower bound uses the nonnegativity of $T$ even if some individual lower reports are negative. Write $\rho=(1+\epsilon)/(1-\epsilon)$ and $A=(1+\rho)a/V_0$. Two radial laws compatible with the same point reports therefore obey

$$
M_\mu(r_i)\le\rho_i M_\nu(r_i)+A_iV_0,
\qquad M_\nu(r_i)\le\rho_i M_\mu(r_i)+A_iV_0,\qquad
\rho_i=\rho P_i/Q_i,\quad A_i=A P_i .
$$

These conditions are also sufficient for the **existence** of common point reports. For each radius let every reported value equal the same $y_i$. The two intervals

$$
\left[
\max\!\left(0,\frac{M/P_i-a}{1+\epsilon}\right),
\frac{M/Q_i+a}{1-\epsilon}
\right]
$$

for the two possible means intersect by exactly the displayed inequalities. Pick one common report in the intersection. For either radial law, consider the field on this circle

$$
T_i(\theta)=t_i\exp\{\gamma_i d(\theta,\Theta_i)\},
$$

where $d(\theta,\Theta_i)$ is distance to the nearest sampled bearing, $|\gamma_i|\le K$, and $t_i>0$ is any admissible site thickness. For fixed $t_i$ the mean spans the entire interval $[t_iQ_i,t_iP_i]$ continuously as $\gamma_i$ varies. Varying $t_i$ over the permitted interval gives every allowed **positive** mean. An excluded zero lower endpoint causes no loss since every radial law here has positive volume and positive mean. The two fields can have different $t_i,\gamma_i$ at any radius.

To realize these circles in one continuous field, divide each profile by its own mean, linearly interpolate the resulting mean-one profiles in radius, include constant one profiles at $0,D$, and multiply by the given radial mean function. Interpolation preserves mean one, positivity and the inequalities $f(\theta)\le e^{Kd(\theta,\theta')}f(\theta')$ since each is linear in the profile. This establishes the claimed angular bound everywhere, continuity and the required radial law. It uses the freedom to change angular shape between observing circles.

Thus the worst ratio over point reports for equally spaced sites is **exactly** the complete-ring pair problem with the modified coefficients $\rho_i,A_i$. Some particular point records will constrain volume more tightly than their average. Equality of worst-case ratios relies on the existence of constant reports at each radius.

## Uneven spacing and adaptive choices of bearing

For any placement of the $m$ sites, let $h_j$ be the consecutive angular gaps around the circle, including any zero gaps from repeated sites. They sum to $2\pi$. The distance-to-sample profiles with constant site value have upper and lower mean multipliers

$$
P_{\rm gaps}=\frac{\sum_j(e^{K h_j/2}-1)}{\pi K},\qquad
Q_{\rm gaps}=\frac{\sum_j(1-e^{-K h_j/2})}{\pi K}
$$

for $K>0$, and both equal one if $K=0$. Convexity of the first numerator and concavity of the second give $P_{\rm gaps}\ge P$ and $Q_{\rm gaps}\le Q$. Every pair made compatible by the constant-report construction on equally spaced circles is therefore compatible with the same constant reports on **any** placement. Equal angular spacing minimizes the worst multiplicative error for those fixed radii and per-ring counts.

The conclusion also holds for deterministic adaptive choices of bearings with those fixed budgets. Simulate any such rule with the constant reports chosen above. This fixes its final sites, including all repeats and ordering. Construct the fields on these realized sites. Both can generate exactly the same transcript, so neither the intervening choices nor the final estimate distinguish them. This claim is about a uniform worst-case guarantee. It does not give a Bayes risk, an expectation over random designs or a conclusion for adaptive selection of counts or radii. Additional radial structure, prior directional information or stochastic measurement errors can change the design problem.

If no finite bound on angular variation is available, the worst-case multiplicative factor is unbounded even when $a=0$. For any finite fixed per-ring counts, choose the same thinning length in two fields with different amplitudes. The admissible ratio $\min_i\rho_i=\rho\min_i\exp(\pi K/m_i)$ grows without bound as $K$ increases. A guarantee under an assumed $K$ therefore calls for independent evidence about angular structure.

## An estimator and error budget

The numerical designs below use a common $m$ on each circle, so each condition has one $P,Q$. Use $\rho'=\rho P/Q$ and $A'=AP$. Apply the [pair and estimator proof](MINIMAX.md#a-sharp-worst-case-ratio) with these coefficients. For nonnegative vectors $b,c$ and scalar $t$ satisfying

$$
(b-\rho'c)\cdot k(\beta)\ge1,\qquad
(\rho'b-c)\cdot k(\beta)\le t,\qquad
k_i(\beta)=e^{-r_i\beta}/F(\beta)
$$

throughout the rate interval, put $R=t+A'\sum_i(b_i+c_i)$ and

$$
U=P\left[(1+\epsilon)(b-c)\cdot\bar y
+a\sum_i (b_i+\rho c_i)\right].
$$

Indeed bounding $M$ by the two cell inequalities gives $V\le U$ and $U\le tV+(1+\rho)aP\sum_i(b_i+c_i)\le RV$. Hence $\max(V_0,U/\sqrt R)$ has multiplicative error at most $\sqrt R$. Two laws with common site reports give the opposite lower bound by the square root of their volume ratio. For the upper certificate the same argument applies with an outward **upper** value for $P$ and a strictly positive outward **lower** value for $Q$.

## Fixed comparisons and checks

Use $V_0=25$ km³, $\epsilon=0.05$, $a=0$ or $0.005$ cm, $K=0,1,3,6$ per radian, and maximum exponential length $L=300$ or $10{,}000$ km. The shortest length is 3 km. Treat strong angular gradients and extraordinarily thin distal reports as sensitivity cases. Compare **96 sites** at equal bearings on each of three layouts. Radii are $4\cdot 2^j$ km for the following indices. All three layouts span the same 4–8,192 km projected range.

| Rings | Sites per ring | Indices $j$ |
|---:|---:|---|
| 6 | 16 | 0, 2, 4, 6, 8, 11 |
| 8 | 12 | 0, 2, 3, 4, 6, 8, 9, 11 |
| 12 | 8 | 0 through 11 |

There are 48 fixed conditions. Occupying a ring at a large distance could cost far more than a nearby one. This is a comparison at equal point count, with no equal-cost or optimal-radii claim. Keep the three layouts paired by the four physical and reporting assumptions. Report actual ratio and factor brackets and which designs have strictly smaller worst-case factors, withholding strict rankings for overlapping brackets. Verify all required monotonicity checks in $K,L,a$ and the nested designs at $K=0$. Compare the twelve-ring $K=0$ brackets with the corresponding earlier complete-ring calculations wherever both were resolved.

Use the [integer enclosures](TANGENTS.md#integer-bounds-for-elementary-terms) for $\pi$ and $e^{-x}$ to bound $x,P,Q$. At $K=0$ use exact ones. Otherwise use monotonic exponential bounds at both endpoints, reciprocals for $e^x$ and outward division by the positive interval for $x$. Search with $\rho',A'$ from the outward $P,Q$ for the upper bound. The [existing search and verification](MINIMAX.md#offline-verification-and-failure-policy) can use effective fractional and absolute errors $(\rho'-1)/(\rho'+1)$ and $V_0 A'/(1+\rho')$ to propose coefficients. Retain all final laws and inequality checks. Construct a common physical report per ring by using the lower bound for $P$ and upper bound for $Q$ in the two-law report interval. Verify both physical inequalities against the original $\epsilon,a$, plus both volumes and support. Store each report and the two associated allowed site-thickness intervals. The continuity construction above then supplies the fields without fitting angles numerically.

Use at least 256 initial grid intervals with up to 40 proposal rounds. Refine interior violations before attempting to divide by a nonpositive lower slack ratio. Check both full rate inequalities by rational tangent and chord bounds to depth 80 with at most 100,000 segments per witness. Require upper-to-lower volume ratios within a factor $1.0001$ for a completed bracket. Preserve incomplete or failed cases, including the reason and any proved side. These arithmetic implications are subject to correct software implementation.

Before any of the 48 conditions, check the two cone formulas against direct positive quadrature, regular, repeated and uneven bearings, the one-point case, $K=0$, the shared report construction including zero reports, and continuity of normalized interpolation. Test the angular inequality and the sharper symmetric mean ratio $P/Q=e^x$. Include a counterexample to using an arbitrary point value as an angular mean at $K>0$. Verify manufactured estimator bounds and rejection of an altered report. Keep all source revisions, costs, digests and solver-free replay instructions.
