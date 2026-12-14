# Does the selection problem extend to surveys at distinct sites?

The [one-coordinate stress test](PLAN.md) found severe losses with repeated, highly correlated limits. Its results motivated this pilot. Inspect the first-stage selection alone. Keep all primary experiments, forecasts, reported diagnostics and choices of continuation unchanged. The fit outcomes and spatial scores of the prospective experiments play no role in this calculation.

## Cases and question

Use the four frozen [inspected surveys](../synthetic/inputs.npz) at seed 72437 in the [original analytic design](../DESIGN.md). Each includes distinct locations. Add the archival Huilo and Satsuma two-event cases as controls against the [bivariate calculation](results.csv). Apply local-direction to all six cases, with its usual fallback. Use the same inputs, source revisions, observation policy, covariance including $10^{-9}$ jitter, point weights $A_j$, product screen $S$, proposed component order and target $L$ as in the [low-dimensional protocol](PLAN.md). The primary question is whether the true probability excluded by $S$ can be separated from $10^{-5}$ or $2\cdot10^{-5}$ in these cases. Report the risk of selecting on independent event probabilities, with no direct inference about volume errors or physical calibration.

## Proposal and upper envelope

The calculation uses sequential truncated-normal simulation and exponential tilting as in [Botev, *The normal law under linear restrictions*](https://doi.org/10.1111/rssb.12162). For this pilot use a fixed tangent inequality with a backward recursion. It requires no iterative minimax solver.

Condition the bounded readings on all point readings at component $j$. Within a covariance group order events by increasing marginal event probability averaged over that group's normalized point weights. Resolve ties by original survey row ID. If $H$ is the Cholesky factor of the reordered conditional covariance, subtract the conditional means and divide each constraint by its corresponding $H_{ii}$. In these units independent standard normals $z$ must satisfy $a\le (I+R)z\le b$ for the strictly lower triangular $R_{ij}=H_{ij}/H_{ii}$ at $j<i$.

For a common shift $s$, define

$$
m_i(s)=\log[\Phi(b_i-s)-\Phi(a_i-s)],\quad
h_i(s)=m_i'(s)=\frac{\phi(a_i-s)-\phi(b_i-s)}
{\Phi(b_i-s)-\Phi(a_i-s)}.
$$

This is the log of a translated Gaussian interval probability. It is concave by log concavity of Gaussian density and integration over a convex interval. The derivative is the mean of the corresponding truncated standard normal. Upper limits use $a_i=-\infty$.

For a tilt $\eta$ draw $z_i$ successively from $N(\eta_i,1)$ restricted to $[a_i-(Rz)_i,b_i-(Rz)_i]$. The log ratio between the standard-normal density on the allowed event and this proposal is

$$
\log W(z)=\sum_i m_i((Rz)_i+\eta_i)+\tfrac12\|\eta\|^2-\eta^\mathsf T z .
$$

Thus $\mathrm E W=P_j$, the joint event probability. At a fixed anchor $x$ take the tangent to every $m_i$ at $(Rx)_i+\eta_i$. Set $\eta=R^\mathsf T h(Rx+\eta)$. Because $R$ is strictly lower triangular, compute the entries from last to first. The resulting tangent cancels every linear coefficient of $z$, giving the global bound

$$
\log W(z)\le\log U_j=
\sum_i m_i((Rx)_i+\eta_i)+\tfrac12\|\eta\|^2-\eta^\mathsf T x .
$$

Use two fixed anchors, first $x=0$, then $x_i=h_i((Rx)_i)$ evaluated successively. Include the untilted proposal, bounded by its first event probability times the product over the remaining intervals of their maximal probability at fixed width. This factor is one for each subsequent upper limit. For each component use the proposal with smallest accompanying bound, adding $10^{-7}$ to the log envelope for rounding. Do not cap a weight. If an envelope is exceeded, flag the failure and withhold that inference. Preserve the counts selecting each proposal and the largest observed weight ratio.

## Estimation and checks

Use separate strata for the components retained and omitted by the fixed production screen. For each stratum $G$ compute $Z_G=\sum_{j\in G} A_j U_j$. Draw a component proportionally to $A_j U_j$, then take a sequential proposal draw for that component. The ratio $X=W/U_j$ lies in $[0,1]$, with mean $\sum_{j\in G} A_j P_j/Z_G$ over component probabilities. Use 32,768 independent equal-probability bins in the original component order for each stratum. Use PCG64 with seed sequence `(539219, case, stratum)`, numbering cases from zero in the order Huilo, Satsuma, single, fork, secondary, diffuse and using 0 for retained and 1 for omitted. Draw one uniform per bin, then the sequential uniforms grouped by covariance group in original order. Retain the ratios and component indices.

Use [binary Chernoff inversion](../monte-carlo/PLAN.md) on bounded observations with penalty $\log(2\cdot2\cdot6/0.05)$ for two tails, two strata and six cases. The secant bound $\exp(tX)\le1-X+X\exp(t)$ and concavity of the log moment bound apply even with unequal bin means. Multiply the mean limits by $Z_G$, then form the [loss bracket](CHECKS.md#synthetic-upper-limit-clusters) using opposite corners. Report a decision only if the full bracket lies on one side of a threshold. A control inconsistency, failed envelope or numerical failure remains in the record. The Monte Carlo guarantees assume independent variates and exact arithmetic in the deterministic quantities.

Compare the number selected with a prefix of at least 96 components sorted by $A_jU_j$ until the remaining envelope is at most $10^{-5}$ times the lower confidence limit on total joint mass. On the simultaneous coverage event this bounds the probability omitted by that prefix. Include every component if necessary. This is an intersection of a deterministic bound and one lower confidence event, valid even though the prefix length uses that lower limit. Compare also with the dependence-agnostic [marginal bound](PLAN.md#numerical-and-decision-checks). Neither prefix changes the evaluated model.
