# Wrapped angular covariance

This is the historical reconstruction and the parent of both preferred models. For new products see [Angular Reach + transport trend](angular-reach.md). The wrapped model estimates primary fallout thickness across Earth. Thinning can change with distance and bearing. All accepted observations, including near-vent sections, condition the same wrapped field and thinning parameters. Each eruption uses the same likelihood and prior families. [Matched results and three-scale review](../../comparisons/README.md)

For a sensitivity fit, [dispersed transport](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) changes the thinning kernel and limits growth of the spatial prior. It reduced distal bias on the development surveys but can miss broad deposits.

## Regional thickness

Work in vent-centred WGS84 Lambert azimuthal equal-area coordinates. Rescale the two chart axes to the authalic disk. Write $r$ for the disk radius in km, $R$ for the authalic Earth radius, $u$ for the bearing, $s$ for a source scale and $q=\sqrt{s^2+r^2}$. The angular taper $h=(r/q)\sqrt{1-(r/2R)^2}$ removes the bearing singularities at the source and antipode.

The conditional mean is an advected, attenuating source kernel. With bearing $b$, reach $L$, eccentricity $e$, $\alpha=1/[L(1-e)]$ and along-fan distance $d=r\cos(u-b)\sqrt{1-(r/2R)^2}$, it is

$$m=\log 100+\log[(1+\alpha q)/(1+\alpha s)]-3\log(q/s)-\alpha(q-s-ed).$$

Mix over six reaches from 30 to 10,000 km, four eccentricities and four core scales. An isotropic candidate carries the same mass as all 16 bearings of any one directional eccentricity at that reach. These scales define priors and do not set an outer deposit boundary.

A Gaussian correction to log thickness uses seven cumulative transitions $g_j(r)=r^2/(r^2+B_j^2)$, with $B_j=3\,4^j$ km and $j=0,\ldots,6$. For each transition the angular covariance has Fourier coefficients proportional to $\exp(-m^2\ell^2/2)$ through order eight. Independent normal sine and cosine coefficients for each order multiply $g_j h^m$. A shared intercept and the radial terms permit azimuthally uniform deposition. The angular length matches the mean-square derivative of a three-harmonic reference. Normalization preserves the reference variance at every radius. Signed cumulative increments can bend or broaden a dispersal fan and permit overlapping lobes. The posterior can also admit a local maximum away from the vent. [Basis and prior weights](../../src/empirical_isopach/models/wrapped_angular/geometry.py)

## Local direction

A long transport scale suppresses near-source directional contrast. For example, at 6 km the first harmonic retains only 3.1% of its amplitude when $s=192$ km. Higher orders retain even less. A ring of nearby sites can resolve differences in fallout that the broad kernel cannot express. At a poorly sampled source an extra slope can instead indent the contours inside the gap.

The default `local-direction` fit gauges the information on a two-dimensional slope before adding any local covariance. Use each distinct training position $p_i$ once in physical equal-area coordinates. Let $r_i=\lVert p_i\rVert$, $z_i=p_i/\sqrt{B_0^2+r_i^2}$ and $w_i=\max(0,1-r_i^2/B_1^2)^2$. Centre $z_i$ by its weighted mean $\bar z$. If fewer than three sites have positive weight, set $A=0$. Otherwise let $\lambda_j$ be the two eigenvalues of

$$M=\sum_i w_i(z_i-\bar z)(z_i-\bar z)^\top,\qquad A=\max\left(0,\sum_{j=1}^2\frac{\lambda_j}{\lambda_j+2}-1\right).$$

The sum is the effective number of slope parameters in a ridge regression. The reference information of two corresponds to a pair of opposite unit vectors. One well sampled line through the vent can account for at most one dimension. Only the excess beyond one contributes to the local prior standard deviation. The rule is continuous in the information and invariant to rotation. An additional distinct site adds a positive semidefinite term to the centred scatter matrix. Thus when $A=0$ for the full survey, it also vanishes for every subset. Every holdout uses its own training coordinates. All accepted rows still enter the joint likelihood, including coincident sections and sites outside the support window.

For $A>0$, add independent standard normal sine and cosine coefficients at the three reference orders. Their respective pairs of basis functions are

$$\frac{A}{m}(h_{B_0}^m-h_s^m)\left(\frac{L_m}{\sqrt{L_m^2+r^2}}\right)^m
\begin{pmatrix}\cos(mu)\\ \sin(mu)\end{pmatrix},\qquad
m=1,2,3,\quad L_1=B_2,\quad L_2=L_3=B_1.$$

Here $h_s$ is the angular taper above. The difference restores directional freedom progressively as the regional core widens. It vanishes for the shortest core, at the vent and at the antipode. The first pair permits a finite gradient that fades over the next radial band. Finer angular variation fades over the local band. The correction enters conditioning, the map, held-out forecasts and coherent draws together. The previous transport mixture, upwind variance and bed scatter remain in place.

These are regularization choices. The 3, 12 and 48 km bands come from the existing radial basis. They set no physical boundary for a crater, ring fissure, deposition mechanism or dispersal fan. Dense, nearly coincident surveys and uncertain vent positions can still mislead the prior. The support calculation uses geometry alone, so a site with a weak upper bound can contribute as much geometric information as one with a measured bed. The observation likelihood distinguishes their evidence. Joint conditioning also lets proximal observations move thin outer contours long after the direct local term has decayed.

Active fits store $A$ and the new coefficients in a v6 posterior. With zero support the model reduces exactly to the prior `crosswind-polar` basis and records the effective v3 protocol. Force that reference on any survey with `--transport crosswind-polar`. [Matched maps, sector tests and remaining limitations](../../comparisons/wrapped-angular-covariance/local-direction/README.md)

## What a site measures

The likelihood distinguishes primary thickness from a preserved section. It integrates over independent log scatter and an optional Matérn-3/2 covariance of local bed residuals on spherical chords. These residuals contribute to predicting a new observed bed. The primary isopach integrates the wrapped field coefficients. Measurements and reported minima have the same point likelihood, upper limits use a cumulative probability, and ranges use the probability between both endpoints. [Observation policy](reported-minimum-fitting.md)

The registered vent is the origin. Rim and flank observations can affect contours from the proximal footprint to the distal fan through their shared posterior. The site fits, geographic holdouts, and contour-support records show the uncertainty in extrapolating between and beyond the measured sections. The earlier source-area experiment is preserved with its original data and results. [Source-separated edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions)

## Inference and volume

The released all-bearing fit screens 225,792 combinations of regional geometry, covariance and observation scatter. The two-reach fit screens 677,376 combinations. Gaussian conditioning gives the exact point likelihood. A marginal screen retains at least 99.999% of its proposal mass. The code recomputes correlated bounded-event likelihoods for retained candidates, uses two independently scrambled importance populations to correct the bounded Gaussian proposal, and records residuals, effective sample sizes and evidence differences. [Regional inference](../../src/empirical_isopach/models/wrapped_angular/regional.py) · [All-site likelihood](../../src/empirical_isopach/models/wrapped_angular/fitting.py)

Read `screen_mass_retained` and `screen_retained` as the fraction of **product-screen mass** kept at the first selection. For each candidate this uses the exact point likelihood times the product of marginal interval and upper-limit probabilities conditional on those points. With correlated bounds the joint probabilities may rank candidates differently. Even very high retention by this diagnostic can coexist with [substantial omitted joint probability](../../comparisons/wrapped-angular-covariance/calibration/screen/README.md). The later weight floor and finite sampling are separate sources of error. A small probability alone gives no bound on the lost expectation of a volume with an unbounded upper tail.

The marginal quantile solver finishes unconverged Newton iterations by bisecting the remaining bracket. In mixtures with widely separated components, a nearly flat CDF can also cause premature convergence. The [solver study](../../comparisons/wrapped-angular-covariance/enco-quantiles/README.md) documents counterexamples, tests a signed-tail calculation and compares sampled map quartiles.

The principal bulk volume integrates the pointwise median primary thickness over the physical Earth. Integrated pointwise quartiles accompany that estimate. A separate 95% interval integrates coherent fields, each with one set of coefficients. The whole-field interval uses two independent populations refined from 256 to as many as 65,536 draws per population when smaller runs remain unstable. Both interval endpoints and the median must stabilize under spatial integration, sampling refinement and comparison of the populations. The volume computation uses positive quadrature in disk annuli. The published map is also integrated on its polar grid and checked with independently scrambled coordinates. The recorded annulus at the farthest station exposes the contribution beyond the survey. [Earth integrals](../../src/empirical_isopach/models/wrapped_angular/integrate.py) · [Alternative distal laws](wrapped-volume.md)

[Contour eligibility and four global volume estimates](wrapped-volume.md) · [Simulation precision for the whole-field quantiles](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) · [Current maps and thickness–√area plots](../../eruptions/README.md)

### How much can one bed change a fixed reconstruction?

A refit can change the continuation, which alternatives survive screening and the numerical integration over unobserved beds. For a separate diagnostic, start with the **same finite mixture** fitted without the site. Ask how much one report would change that mixture under its own predictive model. Check a refit as well. Disagreement can flag sensitivity to changes in the fit. It cannot identify the correct observation or the cause of the discrepancy.

Use the [one-report update](../../benchmarks/wrapped_angular/bed_update.py) with a training-only regional `Posterior` in memory. Get this from `fitting.fit(training_subset, latitude)[1]` in the wrapped model. A bare `Posterior.fit` defaults to the original continuation. A saved regional field or draw bank alone lacks the training state required here. Exclude any historical source addition. The new row must have its original ID, the same coordinate system, units and error convention, and no duplicate or derived counterpart in training. Check those conditions, the survey hashes and fit diagnostics separately. Row ID disjointness alone cannot establish independence. The update uses the supplied likelihood flags, including the point convention for reported minima. To explore a minimum as a lower limit, pass `row.reported_bounds()` separately.

```python
from benchmarks.wrapped_angular.bed_update import condition_on_bed
from benchmarks.wrapped_angular.enco_draws import quadrature

update = condition_on_bed(posterior, row)
fields = update.draw(16384, seed=46251)
annuli = quadrature(posterior, fields, domain, edges, rule)
volumes_km3 = annuli.sum(axis=1)
```

Here `domain`, `edges` and `rule` are the WGS84 domain, full projected annuli and polar quadrature for the fit. Use the same fields across grid refinements. The sample size is illustrative. Check fresh populations and [quantile precision](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) before interpreting differences. Inspect changes in component weights. Concentration on very few retained states or a very surprising report calls for particular scrutiny of the training approximation.

**Derivation.** In each retained component, including its completion of any training bounds, write $\beta$ for the primary coefficients with posterior mean $m$ and covariance $C$. Let $Y$ be the new preserved-bed log reading with conditional mean $\mu$ and variance $v$ from the bed predictor, including local preservation and supplied error. Let $B$ be the training basis, $b$ the new basis column, $K$ the covariance of training observations including noise and training ridge, and $h$ their prior covariance vector with $Y$. Gaussian conditioning gives

$$
a = \frac{\operatorname{Cov}(\beta,Y\mid\text{training})}{\sqrt v}
  = \frac{b-B^\top K^{-1}h}{\sqrt v}.
$$

With independent errors $h=Bb$ and $a=Cb/\sqrt v$. Shared local residuals add their cross-covariance to $h$. Omitting it can change the primary field even at a previously sampled location. Use the predictor's variance convention at the query, without a second training ridge.

Multiply each mixture weight by the component's log-thickness **density** at a point, or its **probability** of the reported range or half-line. Normalize. `log_score` is the log marginal density or log marginal probability respectively. Compare like quantities only. Given the selected component, take $Z=(Y-\mu)/\sqrt v$ at the observed point or sample a standard normal truncated to the standardized event. The coherent coefficients are

$$
\beta=m+aZ+\epsilon,\qquad \epsilon\sim N(0,C-aa^\top),\quad \epsilon\perp Z.
$$

One $Z$ and one coefficient vector apply everywhere in a draw. Generate independent Gaussian innovations in stratum order before evaluating covariance groups. This preserves the conditional law. Allocating them as groups are visited would also give independent innovations, but a single changed group assignment could shift the random inputs to many unaffected draws at the same seed. Indexing by stratum removes that source of variation. It does not make two approximations identical or imply that the selected components match. The regional field excludes local observational scatter. For a point, `update.point_field()` also gives a Gaussian mixture for analytical primary predictions. Truncation generally leaves a non-Gaussian component. Replacing a bound by its endpoint or by a conditional mean drops uncertainty.

**Check coherent draws against an analytic mean.** Use `update.log_expected_cm(xy)` on blocks of projected coordinates. It returns the logarithm of the conditional **arithmetic mean** primary thickness in cm. Let $X$ be the log thickness at one cell with component mean $\nu$, variance $S$ and $c=\operatorname{Cov}(X,Z)$ under the training fit. Within this component $X=\nu+cZ+\eta$, where $\eta$ is independent of $Z$ and has variance $S-c^2$. Write $E$ for the allowed standardized report interval. Completing the square gives

$$
\log \operatorname{E}[\exp X\mid E]
 = \nu + S/2 + \log P(Z \in E-c) - \log P(Z \in E).
$$

For a point $z$, replace the log probability difference by $cz-c^2/2$. A zero residual can lower the mean through variance contraction. The implementation scales each truncated Gaussian integral by its peak and keeps the original interval width. For a finite tail interval of width $w$ beginning $d$ standard deviations from the Gaussian peak, it uses a second-order midpoint expansion of the integral when $w(1+d)<10^{-3}$.

Combine these conditional means with the **updated** component probabilities. The method keeps both factors in log space. For positive quadrature weights $A_j$ in km², use `logsumexp(log_expected_cm + np.log(area_km2)) - np.log(1e5)` for log expected km³. Combine partial sums across blocks in log space. Compare with the mean of coherent volumes on the same grid. Rare components may carry substantial expected thickness and still be absent from a finite sample. This check gives neither a volume quantile nor a prescription to replace the integral of the pointwise median.

`update.log_weights` preserves log probabilities even if exponentiation underflows. `weights` and `point_field()` reject a lost component in ordinary probabilities. The stratified sampler selects against the cumulative log probabilities. This avoids forming tiny individual weights as ordinary numbers. Components can still vanish at the precision of the cumulative sum or the uniform variates. For example, the smallest positive uniform in the first of $n$ strata here is $2^{-53}/n$. Compare simulation with the analytic mean before using it to assess tails. Finite precision can still limit log scores, moment contributions, extremely narrow bins and sampled frequencies. Recheck tail arithmetic separately if needed. The [synthetic tests](../../tests/test_bed_update.py) compare the point result with simultaneous conditioning, integrate over report values, exercise shared residuals, check truncated moments and recover the original mean by combining complementary events. All of these checks are conditional on the retained support and its approximation to training uncertainty. Published fits stay unchanged.

## All-bearing continuation

For each transport shape with bearing $b$, all training positions give an opposing-bearing interpolation variance $v$ between zero and one. Write $c=s/q$ and $t=d/q$, with the projection and kernel above. All candidate transport means receive the finite-source addition

$$-3\log\!\left(1+v\frac{e}{1-e}c(1-c)\left[\frac{1-t}{2}\right]^3\right).$$

This term varies continuously around the source. Additional finite and persistent dilution use $A=e(1-c)(1-t)/(1-e)$, adding $-3\log(1+cA)$ or $-3\log(1+A)$ respectively. The baseline has prior probability $1/(1+v)$ and the other two each receive $v/[2(1+v)]$ for that transport shape. The observations update these weights. Each geographic fold recomputes the geometry and $v$ using only its training sites. Sparse directional coverage supplies uncertainty about thickness and reach. [Continuation implementation](../../src/empirical_isopach/models/wrapped_angular/geometry.py) · [Held-out results](../../comparisons/README.md)

## Run and inspect a fit

```sh
tephra-isopachs fit mazama --model wrapped-angular-covariance --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

[Result files](../OUTPUTS.md) · [Numerical replay](../../benchmarks/wrapped_angular/README.md)

### Numerical implementation

The default `--numerics reference` uses scalar conditioning and the historical bisection solver. `batched-conditioning` shares Gaussian conditioning operations among components with the same covariance. `guarded-quantiles` uses the signed mixture equation when opposite tails nearly cancel on a long plateau. `accelerated` selects both changes. These options keep the same statistical model, observations, support screen, randomization and quadrature budget. They do not resolve model uncertainty or guarantee identical numbers.

```sh
tephra-isopachs fit mazama --model wrapped-angular-covariance --numerics accelerated --output results/mazama-accelerated --resume
```

Use different output directories for different runs. The report and publication manifest record the backend. Resuming validates the evidence, backend and engine, the archive inventory, and the published file hashes. An older completed fit can still be read for comparison. A change of identity triggers a fresh fit, even with `--resume`.

**Reader compatibility.** Use the [implementation at 5570b366](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418) or its successors to read non-reference posteriors. Earlier readers can silently use the reference solver. For a saved field use `open_field` and `MapView.values` or `Deposit.quantiles`. The bare distribution's quantile solver follows the current Python context. A historical posterior without a backend field uses the reference implementation.

[Grouped likelihood checks](../../comparisons/wrapped-angular-covariance/enco-conditioning/README.md) · [Mixture solver and plateau example](../../comparisons/wrapped-angular-covariance/enco-quantiles/README.md) · [End-to-end comparison protocol](../../comparisons/wrapped-angular-covariance/enco-quantiles/integration.md)

## Two transport reaches

All principal reconstructions use the all-bearing continuation. The two-reach comparison uses the 194-reading Campanian dataset. The subsequent field audit tests an Adriatic core on the common all-bearing method. [Thirteen-eruption comparison](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Adriatic constraint and matched forecasts](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

The optional `--transport two-reach` fit allows a compact background and an advected component to contribute to primary thickness simultaneously. If the advected component has core scale $s$ and downwind attenuation length $L$, the compact component uses the same core, zero drift and attenuation length $L_c=\min(L,\sqrt{sL})$. This takes the midpoint on the logarithmic distance scale when $s<L$. Both scales already occur in the advected transport profile. Both component profiles are normalized at the vent. The regional mean is the log of $(1-f)T_{\rm advected}+fT_{\rm compact}$. A shared wrapped residual field can turn or split the resulting footprint. The fraction $f$ describes the compact component's share of mean thickness at the source. An interpretation as a mass fraction or named eruption phase would require independent evidence.

The fit integrates a uniform prior on $f$ with three Gauss–Legendre nodes. Each field draw carries a single fraction across the whole Earth. The likelihood uses every training row with the same preserved-bed scatter, bounds and conditional volume calculation as the standard fit. The archived Campanian experiment records the earlier model's geographic sensitivity and field evidence. [Campanian experiment and survey atlas](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md)

```sh
tephra-isopachs fit campanian-ignimbrite --transport two-reach --output results/campanian-two-reach
```
