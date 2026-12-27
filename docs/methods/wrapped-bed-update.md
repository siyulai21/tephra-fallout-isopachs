# How much can one bed change a fixed reconstruction?

A refit can change the continuation, which alternatives survive screening and the numerical integration over unobserved beds. For a separate diagnostic, start with the **same finite mixture** fitted without the site. Ask how much one report would change that mixture under its own predictive model. Check a refit as well. Disagreement can flag sensitivity to changes in the fit. It cannot identify the correct observation or the cause of the discrepancy.

Use the [one-report update](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/bed_update.py) with a training-only regional `Posterior` in memory. Get this from `fitting.fit(training_subset, latitude)[1]` in the wrapped model. A bare `Posterior.fit` defaults to the original continuation. A saved regional field or draw bank alone lacks the training state required here. Exclude any historical source addition. The new row must have its original ID, the same coordinate system, units and error convention, and no duplicate or derived counterpart in training. Check those conditions, the survey hashes and fit diagnostics separately. Row ID disjointness alone cannot establish independence. The update uses the supplied likelihood flags, including the point convention for reported minima. To explore a minimum as a lower limit, pass `row.reported_bounds()` separately.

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

[Return to wrapped angular covariance](wrapped-angular-covariance.md)
