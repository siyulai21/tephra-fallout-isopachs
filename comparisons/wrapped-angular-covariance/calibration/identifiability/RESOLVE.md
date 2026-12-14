# Follow-up for ten inconclusive extension comparisons

The [registered repeat comparison](REPEAT.md) separated all 180 cases at 0.2 cm and left ten unresolved when only ring eight had a higher threshold of 0.4 cm. Freeze this numerical supplement before performing it. Use exactly the ten unresolved rows of the [original results](replicates/summary.csv), sorted by scale factor, layout number, kernel length (zero for independence) and scatter. Keep all original results.

Use the same two fields, fixed layouts, known observation laws and 96-reading budget. Keep the upper bound on every adaptive repeat policy. Try to improve the lower distance for the 96 distinct locations using a specified binary decision on **all 96 reports**. There is no fit or tuning. In the six independent cases, also bracket distance in both directions under actual rounded reporting for the extension and for one feasible policy that repeats all readings at a single visited site.

## A monotone statistic on reported data

For a standardized error scale $\sigma$, hypothesized log means $\mu_i,\nu_i$ and log threshold $a_i$, let $\Delta_i=\nu_i-\mu_i$ and $m_i=(\mu_i+\nu_i)/2$. Given a noisy reading $y$, form $z$ by rounding $y$ to ten decimal places, as in the original design. Use the score

$$
 s_i=
 \begin{cases}
 \log\Phi((a_i-\nu_i)/\sigma)-\log\Phi((a_i-\mu_i)/\sigma),&z<a_i,\\
 \Delta_i(z-m_i)/\sigma^2,&z\ge a_i .
 \end{cases}
$$

The binary decision is $D=1\{\sum_i s_i\ge0\}$. It uses the rounded value or an upper flag. The scores come from the marginal Gaussian likelihood before rounding. They need not yield a joint likelihood ratio when the observations are dependent.

Generate the same Gaussian noise vector under both hypotheses. For $\Delta_i>0$, the continuous score is increasing. The exponential of the flag score is the original law's conditional mean of the continuous likelihood ratio over $y<a_i$, at most its value at $a_i$. Thus crossing from flag to a visible value cannot decrease the score. Monotone rounding preserves this order. For $\Delta_i<0$ the continuous score is decreasing, the flag score bounds visible scores from above, and the shifted observation is smaller. Again its score cannot decrease. Equal means give no change. Consequently $D_1\ge D_0$ on every paired draw, regardless of correlation between sites.

It follows that $P(D_1\ne D_0)=P_1(D=1)-P_0(D=1)$, a **lower** bound on total variation of the full reports because it is a difference for a particular observable event. In an arbitrary coupling a mismatch probability bounds variation from above for the coupled objects. Here the nesting gives equality for the **binary** decision and data processing supplies the lower bound for the survey.

## Fresh simulation

Use 131,072 independent paired vectors per case, in blocks of 2,048. Use PCG64 streams from seed sequence $(316313,j,k)$ for case $j$ and block $k$, both numbered from zero. Transform each block of independent standard normals by the Cholesky factor of the full correlation matrix in original position order, then multiply by $\sigma$. Preserve the paired decision counts and check nesting in every block. Use the lower one-sided [binary Chernoff limit](../monte-carlo/PLAN.md) on the probability of a change with penalty $\log(10/0.05)$. Protect all ten lower limits simultaneously at 95% against simulation error. Each law and its score were fixed before these simulations. No stopping looks, altered thresholds, new training or extra draws are allowed for this comparison.

## Independent cases and possible reversals

Under independent errors also study a feasible repeat policy. Among the 72 initial positions choose the one maximizing the unrounded single-observation censored distance

$$
\left|\Phi((t_i-\mu_i)/\sigma)-\Phi((t_i-\nu_i)/\sigma)\right|,
\qquad t_i=\max(a_i,m_i).
$$

This is the optimal continuous crossover clipped at the detection limit. Resolve ties by row order. Take the 24 additional readings there with independent errors and the same 0.2 cm threshold. All 96 readings use the actual rounding and flag rules. This is one implementable policy under the stipulated two hypotheses. Its performance supplies a lower bound for the best repeat policy.

For this policy and for all 96 distinct positions compute the [original histogram bounds](PLAN.md#sharper-numerical-overlap-bracket) with per-site thresholds, without widening. Use the two original steps and controls including mass checks, tail allowance, numerical padding and required overlap. Use the finer bracket. Let $[l,u]$ denote the resulting bounds for the ideal continuously observed, censored law. Put $\tau=10^{-10}$, $E=\tau\sum_i|\Delta_i|/\sigma^2$, $R=4n\tau/(\sigma\sqrt{2\pi})$ with $n=96$.

For an intermediate recording scheme keep the original continuous censor flags, then round the visible values without recoding any newly crossed threshold. The result is a function of the ideal reports. Its variation distance is at most $u$. Its chosen log score differs from the ideal joint log likelihood ratio $L$ by at most $E$. Classification can therefore differ from the likelihood-ratio test only at $|L|\le E$. Lost event contrast there is at most $\mathrm E_0[|e^L-1|1_{\{|L|\le E\}}]\le e^E-1$. The intermediate scheme differs from real reporting only within $\tau$ of a threshold. Under the two laws together these differences cost at most $R$ in total variation. Thus the rounded distance belongs to

$$
[l-(e^E-1)-R,\quad u+R]\cap[0,1].
$$

## Decisions

Decrease simulation lower bounds and rounded lower distances by $10^{-8}$, increase rounded upper distances by $10^{-8}$ and clip to $[0,1]$. Use the strongest valid extension lower bound, including the previous one. If it exceeds the original repeat upper bound, the extension separates. If a feasible repeat lower bound exceeds the extension upper bound, the repeat design separates. Otherwise retain unresolved. A failed grid control, nesting violation, impossible probability, or conflict between a lower and upper bound for the same design stays in the record and blocks that claim pending investigation. Conditional probability guarantees cover only the random simulation. The other checks use ordinary floating-point arithmetic. Report which bound is limiting for any remaining inconclusive comparisons.
