# Which coarse edge would change the compatibility result?

**Retrospective exploratory extension.** The [first test](GRAINS.md) and [all four primary tables](grains/README.md) were inspected before posing this question. Open-bin AB examples crossed the centred lower edge by less than .06φ. A hand calculation and independent peer critique indicated that smaller shifts may suffice. The controls and the positive-mixture designs below were chosen with this knowledge. This document fixes a distinct exact-arithmetic test before its programmed scan.

Reckziegel et al. used a laser analyser and report eleven classes. Their `5.1 gives the representative diameter for the coarsest model class. It does not establish the laboratory cut or prove that all coarse material appears in that class. Romero et al. report separate grain statistics, without a demonstrated field, aliquot or laboratory key joining their measurements to T1 or T2. The aim is to bound **sensitivity to that missing convention**, not to recover it or locate either KAL station.

## Population and target

Use the [previously fixed copies and sources](GRAINS.md#source-observations). Repeat for KAL-18 and KAL-21, each against T1 and T2. Use only their normalized positive class percentages, taking printed zeros as exact and retaining the earlier failure of raw row closure. Use the listed first class, first pair and total and the additional single fact that class 1 is 3.147% and .518% of the nominal 100 for T1 and T2 respectively. Classes 2–9 absorb all residual mass in the original normalized proportions. For the section summaries use the exact reported values and, separately, independent nearest-.001 rounding (closed ±.0005). In addition to the four AB moments, retain CD kurtosis .819 at KAL-18 and .852 at KAL-21 from the same Table 2.

Use the displayed [Folk–Ward convention](GRAINS.md#population-and-conventions), mass quantiles and original skew sign. Every layer is an atomless distribution in φ with continuous CDF and lower generalized inverse. Allow flat CDF intervals. Impose no density shape, minimum mass or common support for different samples beyond the following retention assumption. All the mass in the mixture appears somewhere in the classes. There is no truncation, unreported undersize or oversize, measurement error or change of weighting. Class −1 spans $[L,-.5]$ with $L=U-W$, $U=.5$, $W\ge2$. Class 0 spans $[-.5,U]$ and each subsequent class is the unit band centred on its label. Endpoints have zero probability. Relative to the usual centred first two classes, only the coarse endpoint is relaxed. A larger $W$ permits larger grains.

Bracket the infimum of $W$ permitting a mixture of the two layers in each section to match **all** reported normalized T fractions. Test arbitrary weights including omission of CD and, separately, both weights strictly positive. At an upper witness for the latter try CD weight .10 and AB weight .90. These are fixed mathematical examples, not measured or inferred layer mass fractions. In each branch report lower and upper bounds even if they do not meet. Do not infer endpoint attainment. The lower bounds also apply with atoms under any convention retaining all material inside the closed classes and all positive-weight components subject to the stated statistics.

## A lower bound for an arbitrary mixture

Use $a,b,M,\sigma,S,K_G$ from the first protocol and $H=ab/(a+b)$. The skewness equation gives

$$
q_{50}=\frac{bq_{16}+a q_5}{a+b}+(1-S)H,
\quad
3M=3q_5+\left(2+\frac{b}{a+b}\right)(q_{16}-q_5)+a+(1-S)H.
$$

For a component putting **more** than .95 of its mass in the first two classes, $q_5\ge L$ and $q_{95}\le U$, so $0<a\le b\le W$. At least one component must have this property since each T row does. Write $k=20/33$ and $J=a+(1-S)H$, with $a=4\sigma-kb$. At fixed $b$ the quantity $J$ increases with $\sigma$ and decreases with $S$ for these reports. At fixed $\sigma,S$,

$$
\frac{dJ}{db}=-k+(1-S)\frac{a^2-kb^2}{(a+b)^2}
\le-k+(1-S)(1-k)/4<0.
$$

The ratio on the right before bounding increases in $a/b\in[0,1]$. The last inequality holds even for $S=-1$. Thus $W<4\sigma^-/(1+k)$ is impossible, and otherwise the necessary test is

$$
3(M^+-U+W)\ \ge\ J(4\sigma^- - kW,W,S^+).
$$

Here $J$ takes $a,b,S$ as arguments and superscripts denote reporting bounds. To justify the corner, first lower $\sigma$ at fixed $b$, preserving $a\le b$, then increase $b$ to $W$. Require $4\sigma^- - k W>0$ across the tested interval. The difference of sides strictly increases. For each layer on $2\le W\le2.5$ use exact rational endpoints and 80 midpoint steps to bracket the first non-excluded width, allowing a cut already at 2, a sorting-limited cut and no crossing by 2.5. The smaller of the two lower limits is a lower bound for any mixture. A pass gives only a necessary condition.

## Additional lower bound for positive weights

Full retention requires $q_5\ge L$ for **each** component with positive weight even if it carries more than 5% in higher classes. Its kurtosis gives $a\ge q_{75}-q_{25}=b/(2.44K_G)$. In consequence $b\le B(\sigma)=4\sigma/(k+1/(2.44K_G^+))$. Minimize $J$ first at $b=B(\sigma)$, $S=S^+$, using the same derivative. The resulting $a$ and $b$ are positive multiples of $\sigma$, so this lower bound on $J$ scales linearly with $\sigma$. At $B=B(\sigma^-)$ we obtain

$$
W\ \ge\ U-M^+ + J(4\sigma^- - k B,B,S^+)/3.
$$

Take the maximum of these two layer bounds and the arbitrary-mixture bound. This extra restriction fails for a layer allowed to have zero weight or hidden oversized material.

## Upper witnesses and independent checks

Use exact rational arithmetic. For reporting radius $\eta$ set best-case values $M^+,S^+,\sigma^-,K_G^+$ a distance $\delta=2^{-96}$ inside their intervals, or use printed values if $\eta=0$. In the following constructions let $a=4\sigma-kb$, $I=b/(2.44K_G)$ and set $q_{95}=q_5+b$, $q_{84}=q_{16}+a$, $q_{50}=3M-2q_{16}-a$.

* AB at either section uses $b$ at the upper end of its coarse-band bracket plus $2^{-44}$. Take $q_5=U-b-\delta$, solve the displayed identity for $q_{16}-q_5$, and put $q_{25},q_{75}=q_{50}\mp I/2$. In the first weight scenario use AB alone. Its proposed $W$ is its own bracket upper plus $2^{-40}$.
* For the positive-weight case, use the larger of the AB bracket upper and the two full-retention lower bounds, plus $2^{-40}$. Reuse the AB CDF if the allowed range expands, assigning no mass to its extra coarse part. For KAL-18 CD set $b=4\sigma/(k+1/(2.44K_G))-\delta$, $q_{16}-q_5=\delta$. For KAL-21 CD try the nominal statistics at $b=2.6$ and $q_{16}-q_5=.001$. In both cases solve for $q_5$ and place $q_{25},q_{75}$ symmetrically about the midpoint of $q_{16},q_{84}$, separated by $I$.
* Check the seven quantiles strictly ordered, inside the support and strictly off every relevant class break. Specify a continuous CDF by linearly connecting these seven probability knots with the following class-end knots. Start at zero at $L$. For CD use cumulative fractions .60 at $-.5$ for KAL-18 or .40 for KAL-21, .949 at $U$ and 1 at 1.5. For AB subtract the weighted CD masses from each T class and divide by the AB weight, omitting CD entirely in the first case. Retain the remaining normalized fine classes exactly by proportional scaling. No quantile being checked lies among those fine classes. Verify that the AB remaining mass equals their total after accounting for its mixing weight. Thus each nonnegative partition of the remaining mass with those proportions is realizable by uniform densities within the remaining bands.
* Verify the CDF is nondecreasing and reconstruct its seven lower generalized inverses independently from the knots. Recompute all four statistics, all mixture fractions for the first three classes and the residual partition identity. Require strict interior statistics when rounding is allowed. A failed witness yields no corresponding upper bound. Retain each failed control and the separate lower bound, without expanding the search. Empty or crossed brackets are unresolved. Call a bracket narrow only when both sides are established and the difference is below $10^{-9}\phi$.
* Use manufactured checks for moment inversion, the derivative, severity of the positive-weight restriction, repeated or reversed CDF knots, zero fine bins, an infeasible mass split, sorting-limited and uncrossed brackets. Test exact rational signs. Preserve each of the 16 section × T × rounding × weight combinations and both layer cuts. A matching example proves possibility in this mathematical class, without demonstrating a physically typical size distribution. Near-coincident quantiles and steep CDF segments deserve explicit discussion.
