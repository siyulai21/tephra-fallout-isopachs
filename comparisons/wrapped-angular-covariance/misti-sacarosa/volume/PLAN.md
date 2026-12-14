# Misti Sacarosa. Is the large upper volume tail intrinsic to the stored law?

14 December 2026 UTC. Retrospective diagnosis before evaluating the analytical bounds. We know the station roster, map and numerical warnings. The western Sacarosa target is preserved bulk fallout of both layers. **Twelve lower limits are fitted at their thresholds as points** alongside 28 measurements. The other interpretation as true lower limits is outside this comparison. No new fit, sampling, contour integration or catalogue change.

## Fixed evidence

Use [the two input tables](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e1beec818ce3b56a95a17ad3b2ba76ad1ccea6e4/data/inputs), [the field record](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e1beec818ce3b56a95a17ad3b2ba76ad1ccea6e4/data/sources/misti-sacarosa) and [model 6760597b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6760597b19909550764943401e9cfb32dd9c3ef4). Keep the principal candidate and originals external. Require the SHA-256 identities below and verify the fitting conversion, coordinates, rows, vent, registration, weights, effective crosswind-polar continuation, 64,359 stored Gaussian entries and absence of a separate source component.

| Record | SHA-256 |
|---|---|
| misti-sacarosa-reported.csv | 14ab27fe9c3bc814a5557a185131785cab03058a662fc704749a283056c58596 |
| misti-sacarosa-fitting.csv | a50b8bd952b7774775b61e0b9f78a5254af70d4d2fd376f7ca96937504aaf286 |
| Engine | e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916 |
| report.json | af7276ce797ce295c226d21189f0507bb8625916be261d4f636f17362e2cc5e7 |
| posterior.npz | fb3b19e2dc4145e6f8f1122fe35665019d7520b0297fc688289046f059400628 |
| earth-integrals.json | cecd5486acb366b4308eedfae12f9e6a9913728c92f1440e0081e89c1b7aa7a2 |
| artifacts.json | 11acd3ae2c0f9d982dc64ca75586f1afad677456b7f0b8fce0d8058eca71c72c |

At 65,536 existing draws per population the **unstable** estimated 97.5th volume percentiles were $a=50619.66382300989$ and $b=58575.29207916729$ km³, pooled $c=53968.43484686772$ km³. The split difference divided by the pooled endpoint was 14.74%. Recheck these statistics and tabulate empirical survival and the share between the split endpoints from those same draws for context only. They give no independent binomial intervals or guarantee on the true percentile.

## Questions and limits

Let $V$ be the continuous integral of one coherent regional field on the entire WGS84 equal-area disk, bulk km³. Use the original Gaussian mixture as stored. No independent local reading noise. No inference to the unscreened label law. The integral of the median thickness map is a different quantity.

1. **Primary.** Does the stored 97.5th volume percentile $q$ exceed 10,000 km³? Bound $q$ and $P(V>T)$ at 100, 1,000, 10,000, $a,c,b$, one million and $4\pi R_{\rm authalic}^3/3$ km³. Compare each probability with .025. At the planetary benchmark additionally test whether it exceeds .0001. These are stress thresholds, with no proposed geological prior.
2. **Split sensitivity.** Is $P(a<V\le b)$ below .0025, one tenth of the nominal upper tail? A small movement in probability over these fixed endpoints would explain why a modest CDF change could matter. This test cannot assign a cause to the numerical discrepancy.
3. **Field support.** For $T=100,10{,}000,c$ and planetary, does the model imply that more than half of fields above $T$ put over 90% of their volume beyond the furthest station? Repeat for volume in the largest empty bearing arc. Also report mean volume bounds and lower bounds on the corresponding fractions of the **mean**. Distinguish extrapolation within a model from field evidence for distal deposition.

Use the stored-law part of the [concentration design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a8c435765cc8709a723c1f2c036c63d617592425/comparisons/wrapped-angular-covariance/enco-concentration/design.md), including its disk grid, interpolated basis boxes, fixed entropy floor, positive sums, independent amplitude, quantile bisection, deterministic 128-entry ranking and 25 translation trials. Keep zero-shift and final results. Retain nominal and adverse arithmetic, including posterior mass widening by factors $\exp(\pm2\cdot10^{-7})$ and mass reserves. For fixed thresholds widen each adverse conditional probability by $10^{-8}$ per side before summing. Use $10^{-8}$ additional decision clearance on the less informative endpoint over the two settings. Keep unresolved comparisons. Envelopes use real-arithmetic inequalities and numerical stress checks without certified directed rounding.

## Two checks beyond the original design

For one entry let $x=P(V>b)$ and $y=P(V>a)$ lie in intervals $[l_b,u_b],[l_a,u_a]$. Write $G_d(x)=\Phi(\Phi^{-1}(x)+d)$ with endpoints 0,1 fixed. The independent Gaussian log-amplitude SD $s>0$ and Lipschitz upper bound $B$ on log volume in standard Gaussian coordinates imply

$$
G_e(x)\le y\le G_d(x),\qquad
e=\log(b/a)/B,\quad d=\log(b/a)/s.
$$

For the first inequality, expanding the upper excursion at $b$ by radius $e$ stays inside that at $a$. Apply Gaussian isoperimetry. For the second, condition on everything except the independent amplitude. The conditional probabilities are related by $G_d$. Concavity gives the upper inequality after averaging. On $I=[l_b,u_b]\cap[G_{-d}(l_a),G_{-e}(u_a)]$ bound the interval mass by minimizing $\max(l_a,G_e(x))-x$ and maximizing $\min(u_a,G_d(x))-x$. Check both endpoints, both switch points clipped to $I$ and $\Phi(-d/2)$ clipped to $I$. These suffice by concavity on each piece and the unique maximum of $G_d(x)-x$ for $d>0$. Weight the bounds across labels. Use explicit 0 and 1 endpoint branches, compare to independent scalar checks and fall back to the elementary interval-difference bounds on numerically unresolved tiny intervals. Stop on material infeasibility.

For each support question define $V_{\rm in}$ on the complementary region. Use radius and clockwise bearing from north on $(x/{\rm axis},y\,{\rm axis})$ in the projected chart. Those coordinates need not equal ellipsoidal distance and azimuth. Include every upper vertex contribution incident on a cell touching the covered region, counting each vertex once. Positive bilinear weights then bound $E[V_{\rm in}]$ from above even with spillover. Within each entry set $h=\min(1,E^+[V_{\rm in}]/(.1T))$. If $l\le P(V>T)\le u$, the joint probability of exceedance and over 90% volume outside is at least $(l-h)_+$ by Markov. The joint probability of exceedance and failure is at most $\min(u,h)$. Sum the lower successes $L$ and upper failures $U$ using corresponding weight bounds. The conditional success probability is at least $L/(L+U)$, using zero when unresolved. Mean fractions separately use $1-E^+[V_{\rm in}]/E^-[V]$ clipped below by zero.

Before the field calculation check a single lognormal, a shifted two-component mixture, endpoint limits, seam and radial-boundary masks, exact positive cell sums and a manufactured conditional contrast. Check the supplied numerical identities and source hashes, review the aggregate arithmetic independently and preserve the fields used to form each decision. Stop and retain failed checks before interpreting any result. No follow-up resolution chosen from these outcomes forms part of this protocol.
