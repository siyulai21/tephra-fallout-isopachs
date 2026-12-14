# Can grain sizes rule out a proposed KAL match?

This exploratory source check follows [the Calbuco archive audit](../../../../../data/audits/calbuco-2015/SEARCH_AND_GAPS.md). The primary readings, map labels, nominal two-class sums and a hand derivation of the likely exclusions were seen **before** this protocol. Peer review also identified a tighter bound, an alternative sign convention and likely centre separations. This fixes the comparisons before the programmed scan. It is neither a forecast trial nor an independent source of measurements.

The question is deliberately narrow. Could a *single distribution* reported for T1 or T2 equal any mixture, by mass, of the two distributions summarized for a KAL section? The two T sites are tested separately against both candidate sections. Even a decisive exclusion would leave the possibility of a common outcrop, a different sample from the same bed, weathering, a partial section, or a different instrument or calculation procedure. No new coordinates, thicknesses, aliases, survey masks or fitted results are authorized by this test.

## Source observations

* [Reckziegel et al. (2016)](https://doi.org/10.1016/j.jvolgeores.2016.04.033), [archived manuscript](https://ri.conicet.gov.ar/server/api/core/bitstreams/4a304061-5100-468f-b733-e68cf7abc9a9/content), PDF page 23, Table 1, first two rows. Treat the numerals split over lines and the decimal commas as printed numbers. T1 and T2 report weight percentages in classes labelled $-1,0,\ldots,9$. Summing $-1,0$ gives 95.98% and 98.333%. Summing all columns gives 99.985% and 99.888%. The text describes laser particle analysis. No closed end-bin convention is established here.
* [Romero et al. (2016)](https://doi.org/10.1016/j.jvolgeores.2016.02.027), [archived manuscript](https://pure.manchester.ac.uk/ws/files/40545537/Romero_et_al_2016_JVGR.pdf), PDF page 38, Table 2. Use only the three reported grain statistics $M,\sigma,S$ of KAL-18 AB, CD and KAL-21 AB, CD, in that order. The triples are $(-.543,.790,-.078),(-.864,.824,.243),(-.518,.788,-.076),(-.591,.791,-.074)$. Use kurtosis only for the constructive AB checks, .926 and .972. Lines 180–184 identify Folk & Ward and the software but name three DF samples when describing sieving. The data do not establish a common observation protocol with T1 and T2. The mention of fine ash in lines 404–410 alone does not quantify a bulk mass fraction.
* The manuscript SHA-256 digests in that order are `e2a7991bfdd239db0e08958de1fa6d855c8f34db8bbee267c069ab2f2f14f568` and `d0e30cb87f53d9d48f2d4fc6b90d650e28492febcc831f4038c2738c65c78cc7`. These identify the copies inspected, without reproducing either paper. Dates, grain sites and layer sums can be checked against [the held archive](../../../../../data/sources/calbuco-2015/README.md).

## Population and conventions

Take $\phi=-\log_2(D/1\ {\rm mm})$ and nondecreasing percentiles $q_j$ of **mass** on that scale. Use the lower generalized inverse at $j/100$. The necessary bound also holds under an interpolation rule that keeps every quantile with probability 5–95% in a closed interval containing strictly more than 95% of the mass. An interpolant that spreads grouped data beyond such a band need not qualify. Use the following explicit graphic conventions motivated by [Folk & Ward (1957)](https://doi.org/10.1306/74D70646-2B21-11D7-8648000102C1865D) and [Blott & Pye (2001)](https://doi.org/10.1002/esp.261). This is a conditional interpretation of published values, not a replication of a specific software run.

$$
M=(q_{16}+q_{50}+q_{84})/3,\quad
a=q_{84}-q_{16},\quad b=q_{95}-q_5,\quad
\sigma=a/4+b/6.6,
$$
$$
S=\frac{q_{16}+q_{84}-2q_{50}}{2a}+
  \frac{q_{5}+q_{95}-2q_{50}}{2b},
\qquad K_G=b/[2.44(q_{75}-q_{25})].
$$

Positive $S$ denotes skew towards finer particles. Require $0<a\le b$ for finite statistics. The degenerate case $a=0$ under the bounded-bin hypothesis would also give $\sigma\le 2/6.6$ at unit half-width, below every reported value.

Hypothesize that the mass assigned to classes $-1,0$ lies in a shared closed interval $[C-h,C+h]$. With one-unit classes take $h=1$ and $C=-1,-1/2,0$ for upper-edge, centre and lower-edge labels respectively. The closure covers either choice at a bin boundary. Do not assert that the report used any of them. Test also unknown $C$, widened $h=1.01,1.05$, and reversed skewness. A genuinely open bin, diameter moments, selective normalization, biased subsampling or bounds specific to different layers can invalidate the comparison.

## Necessary condition

If more than .95 of any component lies in the interval then $q_5,\ldots,q_{95}$ all lie there. Hence $\sigma\le h(1/2+2/6.6)$. Write $r=2h-a$ and

$$
e=(q_{16}+q_{84})/2-C,\quad f=(q_5+q_{95})/2-C,\quad d=q_{50}-C.
$$

Both $|e|$ and $|f|$ are at most $r/2$. Solving the skewness identity gives

$$
3(M-C)+hS=2e+\frac{be+af}{a+b}
  +\left(h-\frac{ab}{a+b}\right)S.
$$

Since $a/2\le ab/(a+b)\le h$, a necessary test is

$$
|3(M-C)+hS|\le(1.5+|S|/2)R,\qquad
0\le r\le R=4\{h(1/2+2/6.6)-\sigma\}.
$$

Use exact rational comparisons with independent half-units of the last decimal for $M,\sigma,S$. Maximize $R$ at the lower end of $\sigma$, maximize $|S|$ on its interval, and keep every $C$ within this necessary outer band. A negative maximal $R$ rules out every centre. Keep equality unresolved. Report outer intervals, signed margins and reasons. An included centre need not admit any actual matching distribution. Use the simple bound throughout, without choosing among inequalities by outcome.

## Mixing, reporting errors and robustness

1. For each KAL section, allow any convex weights on AB and CD, including zero. If **neither component can assign more than .95 to the same band**, linearity of mass limits the mixture to .95. If one component remains possible and the other is excluded, a reported lower mass $p>.95$ would require weight at least $(p-.95)/.05$ on the possible component. This is necessary only. With unknown common centre test intersection of the two outer bands and the possibility of each component. Do not substitute layer thickness for mass or assume a common centre across different T samples.
2. For each T row keep both the literal sum divided by 100 and the sum divided by all reported weights. In both routes allow all nonzero percentages to vary by half a last printed unit. For T1 the first two have two decimal places and four further positives have three each. For T2 the first two have three and one respectively, then three have three each and one has two. Assume printed zeros exact **only for these conditional calculations**. Record whether the rounded total can reach 100. When it cannot, preserve that conflict. Do not claim that simple rounding explains the row. The normalized lower uses the smallest pair sum and largest remaining sum, and the upper reverses those endpoints.
3. Separately use the nominal pair divided by 100 with a direct allowance of .2 percentage point either way on its **total fraction**, and repeat at one percentage point. This sensitivity assumes a bound on the aggregate misreported mass. It does not correct the original table. For each route evaluate $p>.95$ strictly using its lower endpoint.
4. Bound contamination in two senses. If a fraction $\epsilon$ of the resulting mass comes from an arbitrary extra source mixed with a constrained population, its band probability is at most $.95+.05\epsilon$. For total variation distance $\delta$ from the constrained distribution it is at most $.95+\delta$. Report necessary minima and test 0%, 1%, 5%, 10% under each interpretation, distinguishing the two. Do not add allowances for the same error twice.
5. Repeat the component test with zero statistic rounding, then independent radii .0005, .001, .005 in each statistic, crossing each with both skew signs and all three widths. The primary convention is the displayed sign, .0005 and $h=1$. Treat alternatives as sensitivities, with all outcomes retained. Claims about real sample identity require authors' support, methods, aliquot and station evidence beyond any mathematical result.

## Open-bin challenge and controls

A witness should probe the effect of an unbounded coarsest class. Try each AB row at its exact reported $M,\sigma,S,K_G$. Let $a=b=\sigma/(1/4+1/6.6)$, $E=M+aS/6$, $d_0=E-aS/2$, $J=b/(2.44 K_G)$. Propose percentiles

$$
q_5=q_{16}=E-a/2,\quad q_{25}=E-J/2,\quad q_{50}=d_0,\quad
q_{75}=E+J/2,\quad q_{84}=q_{95}=E+a/2.
$$

Check order, all four statistics and class membership directly. Put .20 at $q_5$, then reach the normalized first-class fraction at $q_{25}$, .55 at $q_{50}$, .80 at $q_{75}$ and the combined first-two fraction at $q_{84}$. Place any nonnegative remaining class masses at their labels 1 to 9. The open coarse class extends below $-.5$, and the second class extends from $-.5$ to $.5$. Check the construction for the whole enclosing first-class fraction [.29,.37] and combined fraction [.95 plus .001, .99], which must enclose both nominal normalized T rows. The printed first-class percentages are 36.19 and 29.533. If any control fails, preserve the failure and make no constructive claim for it. A successful witness concerns generalized inverses with atoms, without implying that the samples or devices behaved that way.

Use manufactured symmetric and asymmetric ordered percentiles, a strict .95 endpoint with an atom outside, an invalid sign and nonpositive denominator cases. Verify the identity directly, arbitrary support mass checks, normalization and all open-bin witnesses with exact fractions. No source fetch, fit, archive edit or reclassification is part of the numerical run.
