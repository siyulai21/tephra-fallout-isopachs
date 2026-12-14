# A lower bound on discrepancies in the probabilities of identifiable field families

This supplement uses the **same** 29 packets, joint likelihood, proposal envelopes, ten component strata and simultaneous event as [the occupied-label study](OCCUPANCY.md). Register it before computing these additional bounds. The two positive controls in that study are already known. Enco occupies 31,715 full labels. Pirehueico occupies 1,969 and the independent trivariate calculation estimates 0.107443 joint probability in the other labels. The registered calculations and original uncertainty limits are unchanged.

## What the calculation measures

Use the transport label $\tau$ and the finer label $(\tau,p)$ that also retains angular power $p$. Collapse isotropic aliases within each scale and reach. Both labels omit the amplitude, reading noise and archive covariance indices. In registered order there are 3,480 and 6,960 possible labels respectively, including any having zero prior probability in a particular survey.

At either resolution let $P_\ell$ denote a label's posterior probability in the full mathematical model and let $q_\ell$ be the archived packet's total probability on that label. Add all occurrences with their stored weights and renormalize by their sum, requiring that sum to be within $10^{-10}$ of one. Do not approximate $q_\ell$ by counting samples. The target is

$$
D=\frac12\sum_\ell|P_\ell-q_\ell|
=\sup_A\big[P(A)-q(A)\big].
$$

It includes discrepancies in the weights of **represented** labels. The [affine field argument](FIELD-LAW.md) shows why these two choices of label give lower bounds on total variation between laws of exact coherent regional fields in the frozen model. The complete coefficient posterior has a density because reading noise is positive. Packet entries only have to use the corresponding field formulas. No angular-power separation is claimed for a fitted map of pointwise medians.

The label discrepancy could exceed total variation for a particular isopach, gridded map, rounded observation or volume. The law of an entire function can distinguish arbitrarily small exact differences. These lower bounds alone cannot rank practical accuracy.

## A finite optimization using the existing uncertainty event

All evidences below use a common scale within a survey. Normalize by the sum of component evidence envelopes. Write $t_j$ for true stratum evidence and $L_j,U_j$ for the already registered simultaneous limits on it. For a point-only survey use exact Gaussian sums, with $L_j=U_j=t_j$. Let $u_{j\ell}$ be the sum of the original evidence envelopes over components in stratum $j$ with label $\ell$. These are componentwise upper bounds before any random correction. They need not sum to $U_j$.

Use every subset $J$ of the ten strata, including the empty and full subsets. Define

$$
L_J=\sum_{j\in J} L_j,\qquad T_J=L_J+\sum_{j\notin J}U_j,\qquad
u_{J\ell}=\sum_{j\in J}u_{j\ell}.
$$

For any label set $A$, let $b=\sum_{\ell\notin A}u_{J\ell}$. Then

$$
P(A)\ \ge\ \frac{\max(0,\sum_{j\in J}t_j-b)}{\sum_j t_j}
\ \ge\ \frac{\max(0,L_J-b)}{T_J}.
$$

The first inequality counts only evidence from $J$ and bounds its contribution outside $A$. For the second, the positive part of $(x-b)/(x+y)$ is nondecreasing in $x\ge0$ and nonincreasing in $y\ge0$ for $b\ge0$. Use a vacuous lower bound zero if $T_J=0$.

Subtract $q(A)$. Without the inner truncation, maximizing the right-hand side over $A$ amounts to charging each label the smaller of $q_\ell$ for including it and $u_{J\ell}/T_J$ for excluding it. The removed truncation cannot improve a positive maximum. This gives

$$
D\ \ge\ B=\max_{J:T_J>0}
\left[\frac{L_J}{T_J}-\sum_\ell\min\!\left(q_\ell,\frac{u_{J\ell}}{T_J}\right)\right]_+ .
$$

If no denominator is positive use zero. Enumerate all 1,024 masks with stratum $j$ in the subset when bit $j$ is one. Report the maximum, the least maximizing mask and the full-subset value. Also report the registered transport support limit. The latter is attained or improved upon by using the subset of strata lacking an occupied transport label. Refinement of labels cannot decrease $B$, since the sum of minima over sublabels cannot exceed the minimum of the aggregate sums. With point data the full subset attains $D$ exactly because each component envelope equals its joint evidence.

The simultaneous event was fixed over all ten strata of all 22 bounded surveys. Every operation above is a deterministic consequence on that **same** event. Choosing a maximizing subset, reporting both resolutions and comparing them with 20 ppm and 0.025 therefore require no extra simulation, selection adjustment or assumption that component probabilities within strata are independent. For the bounded surveys report lower limits only. A limit below a threshold leaves the comparison undecided. Keep the distinction between a deterministic implication, a simulation guarantee under ideal randomness and exact arithmetic, and a binary floating-point implementation.

## Reconstruction and controls

* Recompute all 225,792 evidence envelopes per survey with the same numerical snapshot, effective mode, data, packet and metadata digests as the occupied-label study. Do not regenerate samples, change proposal bounds, rerank the packets or reuse an alternative conditioning convention. Verify the component strata and the counts of regional and transport labels against the signed occupancy records. Recompute the registered evidence limits from the existing ratios. Check the stratum log envelope sums within $10^{-9}$, matching zero strata separately, and require identical survey and posterior digests.
* Save the packet label weights and stratum-by-label envelope totals in the finer resolution. The archive may omit labels whose transport is absent from both powers, provided the omitted stratum envelope totals are stored separately. For all other transport labels keep **both** powers even when only one has positive packet weight. Aggregate the two powers within a transport label before taking minima for the coarser study.
* Verify that every reported lower limit lies in $[0,1]$, dominates the registered transport support lower limit, and is at least as large at the finer resolution. For each maximizing mask reconstruct a corresponding label set and check the direct probability inequality's expression. Require agreement with a direct half-sum of absolute differences on the seven point-only controls. Use $10^{-10}$ absolute tolerance for these numerical comparisons. Preserve the unrounded values.
* Test the optimization against exhaustive label-set enumeration in small examples, including empty strata, zero limits, repeated labels, powers absent under occupied transport labels and a case where a strict subset improves the bound. Retain numerical or source failures and withhold the affected interpretation. The result archive must support replay of the complete deterministic optimization without rebuilding proposal bounds.
