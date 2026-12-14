# What does the numerical replay establish?

The [registered comparison](PLAN.md) concerns one estimate from the median thickness map and an empirical interval from coherent field volumes. Its [results](README.md) include both. The following checks of resolution and simulation error are **retrospective**. The empirical counts were known before designing the count check. No guarantee from another study is reused.

## Spatial and integration checks

Each [row](resolution.csv) keeps two footprint evaluations, with 2,048 probes each. Apply the area weights within each grid before dividing, then average the two scores. At 1 cm, event minus capped overlap averages −0.01621 on one grid and −0.02357 on the other. At 32 cm those changes are +0.06910 and +0.09229. Positive weight and a large grid do not preclude a change of sign within a given survey.

The fine integral $M$ survives in each fit. The stored relative change $e=|M-C|/M$ loses the sign of the difference from the previous rule $C$. Take the smallest and largest absolute log errors among $M$, $M(1-e)$ and $M(1+e)$. Subtract opposing endpoints in each pair and take equal means. The mean absolute log error change against capped points stays between −0.579804 and −0.579802, with all twelve changes negative. This spans the two recorded rules with either possible sign. It supplies no bound on the continuous integral.

## Strict counts at a known total

Here the target is the inclusion of the analytic total $V$ between the first CDF crossings at .025 and .975 of **one fixed numerical volume law**. Set $p_- = P(X<V)$ and $p_+ = P(X>V)$ for a coherent field volume $X$. Keep ties separate. Inclusion is ensured if both probabilities exceed .025. If $p_->.975$, the upper endpoint is below $V$. If $p_+>.975$, the lower endpoint is above $V$. These are sufficient conditions even with atoms.

The [frozen field sampler](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/field.py) uses two populations of $m$ draws, each with one randomized assignment per equal-weight stratum of the cumulative mixture. The [integrator](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/integrate.py) may stop at five budgets, with $m$ from 256 to 65,536 by factors of four. These fits have no separate local source. Condition on the fitted packet, coefficient transformations and fine integration rule. Assume ideal independent uniforms and fresh independent Gaussian innovations within each population. Grouping by design reallocates innovations, but given the assignments the conditional joint law factors and each draw's law depends only on its own assignment. Thus within one population each strict count $K$ sums independent indicators with generally different means averaging to the desired $p$.

For $h>0$, the arithmetic–geometric mean inequality gives $E\exp(hK)\le(1-p+p\exp h)^m$. For independent populations multiply the two bounds. With arbitrary dependence **between** populations, Cauchy–Schwarz gives

$$
E\exp(h(K_1+K_2)/2)
\le \sqrt{E\exp(hK_1)E\exp(hK_2)}
\le (1-p+p\exp h)^m.
$$

Write $N=2m$, $k=K_1+K_2$ and $q=k/N$. Optimizing the exponential bound gives the upper-deviation exponent $n\,d(q\Vert p)$ with $n=N$ for independent populations and $n=m$ for coupled populations. Here $d$ is Bernoulli relative entropy. Neither calculation covers dependence **within** a population.

Use $R=(252+12+1)\times5\times2\times20=53000$. The reserve counts the original trials, the supplements and the duplicate control, five possible budgets and two strict directions. Only 36 selected fits are evaluated. Inverting the bound gives a one-sided lower limit that clears $j/40$ for $j=1,39$ when $40k>Nj$ and

$$
(40k)^k\,[40(N-k)]^{N-k}
> R^{N/n}(Nj)^k\,[N(40-j)]^{N-k}.
$$

Use $0^0=1$. The [implementation](../../../../benchmarks/wrapped_angular/calibration_instrument_limits.py) uses integers and strict comparisons. The same lower limit tests both thresholds. Each version separately has probability of any false clearance at most .05 under its assumptions by a finite union bound. This includes choosing a stopping budget from the five. It does not condition on passing diagnostics or on the observed stopping pattern. No independence across budgets, fits or directions is required. The reserve provides no protection for model choices, decisions to add treatments after viewing results, floating-point effects or interpreting fixed pseudorandom sequences as fresh trials.

| Possible inclusions in 12 cases | Empirical | Independent populations | Coupled populations |
|---|---:|---:|---:|
| Lower bound | 12 | 12 | 12 |
| Capped point | 2 | 0–3 | 0–4 |
| Uncapped | 12 | 12 | 12 |
| Lower bound minus capped | +10 | +9 to +12 | +8 to +12 |

[Counts](counts.csv) give the two populations separately. `need_both` is the pooled count needed in **each** direction to certify inclusion. `need_either` suffices for exclusion in one direction. The observed capped intervals for fork 72437 and 191411 and diffuse 72437 remain open even under independence. With coupling add secondary 191411. No ties or resolved contradictions occur. At $N=2048$ the coupled version requires 105 in each direction for inclusion or 2,036 on one side for exclusion. The weaker assumption permits exact duplication between populations.

## What remains outside the checks?

The implementation can discard different components under different reporting laws. Screening, expectation propagation, omitted probability and spatial integration error could shift the fitted law before the count comparison begins. The [component-screen experiments](../screen/README.md) explain why retaining a large fraction of a product approximation alone is insufficient. The archived probe arrays cannot reconstruct a full posterior at new locations. To attribute a small footprint contrast to grid resolution, a refit must first reproduce the original survey, numerical diagnostics and predictions. No part of this replay estimates the frequency of correct geological coverage.
