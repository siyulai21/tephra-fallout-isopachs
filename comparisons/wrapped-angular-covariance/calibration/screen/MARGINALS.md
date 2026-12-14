# Does the posterior approximation change a local thickness probability?

The [label study](OCCUPANCY.md) and [field-law argument](FIELD-LAW.md) can detect a difference between distributions even when any practical thickness discrepancy is negligible. This companion study asks about **one latent regional log thickness at a time**. It compares the joint mathematical posterior $P$ with the actual archived approximation $Q$. A comparison between two calculations in the same model cannot validate either against a deposit.

Use the same 29 reference surveys and packet hashes, model snapshot, original training and point treatment of minima, effective continuation, $10^{-9}$ reading regularization and joint event likelihood as the label study. No additional source term or local preservation process enters the quantity predicted. The model's local bed covariance still enters conditioning on the training observations. Treat the packet distribution before its illustration bank or later volume draws as fixed. Register the probes, cutoffs, estimators and new random streams before evaluating their CDF discrepancies. Use no simulated values from the earlier screen or occupancy experiments.

## Five probes selected from coordinates alone

Use equal-area physical coordinates $(x/a,ay)$ in kilometres, with $a$ the WGS84 axis scale of the archive. Bearings start at north and increase clockwise. Write $D$ for the smaller of the WGS84 disk radius and the model's $2\times6371.007180918$ km. Radius measures distance from the origin in the equal-area disk.

1. **Near measurement.** The station with smallest radius among exact measurements, excluding reports fitted at a minimum.
2. **Distant measurement.** The station with largest radius under the same criterion. Break ties in either choice by smallest original row ID. The locations were used in fitting. There is no out-of-sample claim.
3. **Vent.** The known source coordinate, retained even if sampled.
4. **Angular gap.** Take the midpoint of the largest circular gap between sorted, unique nonzero-radius station bearings, using every report including bounds. Include the wraparound gap. In a tie take the smallest starting bearing in $[0,2\pi)$. Use the median radius of the distinct nonzero station coordinates, one vote per station.
5. **Exterior gap.** Use that same bearing with radius $\min(2r_{\max},(r_{\max}+D)/2)$, where $r_{\max}$ is the maximum over all stations. This doubles the measured radial extent where possible and otherwise moves halfway to the rim.

Require at least one measured row, one nonzero-radius station and $r_{\max}<D$. Keep repeated or coincident probe coordinates as explicit roles. Require the exterior radius strictly between $r_{\max}$ and $D$. A station at the rim has no unique antipodal bearing. Record such a case as a geometry failure and withhold its interpretation. Report the angular gap, all chosen radii, locations, measured row IDs and distances to the nearest station in the equal-area coordinates. A gap in angles need not be the largest unsurveyed area.

## Seven thresholds per probe

At each probe $s$ evaluate $P_s(c)=P(G(s)\le c)$ and $Q_s(c)$ for coherent regional log centimetres $G$. Use the natural logs of 0.5, 2, 8 and 32 cm, and the three packet log quantiles at probabilities 0.025, 0.50 and 0.975. Determine the packet values before generating the new random draws. Sum all positive packet terms with their weights normalized to sum one. Require the original weight sum within $10^{-10}$ of one. Use the [packet marginal formula](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/field.py), including its $10^{-12}$ variance floor. Record any use of that floor. Invert the mixture CDF by bracketing each quantile between the minimum and maximum component quantiles at that probability, then bisecting 72 times. Require CDF residual below $10^{-9}$. Retain the evaluated $Q_s(c)$.

## Analytic conditioning

Let $B$ be the matrix of regional basis functions on the stations and $b$ its row at the probe. Use the full reading covariance $K$, including local and independent preservation, measurement variance and the stated regularization. With shape mean $\mu$ at the stations and $\mu_s$ at the probe, the conditional latent distribution after a completed reading vector $y$ is Gaussian with

$$
m_s=\mu_s+bB^\mathsf{T}K^{-1}(y-\mu),
\qquad v_s=bb^\mathsf{T}-bB^\mathsf{T}K^{-1}Bb^\mathsf{T}.
$$

Use Cholesky solves, require $v_s>0$, and set $F=\Phi((c-m_s)/\sqrt{v_s})$. This integrates out the field coefficients at the probe. It excludes any future observation noise. Compare a direct completed-vector update with the equivalent update in triangular innovations on small test cases, including repeated stations, positive sensor errors, correlated preservation, an interval and an upper report.

**Seven point controls.** Without simulation, sum the exact Gaussian component likelihood times $F$ over all 225,792 components and normalize by the likelihood sum. Compute the same weighted CDF restricted to the published selection using the independent point criterion in the occupied-label study. Require it to agree with $Q_s(c)$ within $10^{-8}$. On point data that selection retains the same conditional laws and relative weights in the mathematical model. Consequently every absolute CDF discrepancy must be at most the omitted full-component probability. Check this to $10^{-8}$. The calculations use floating point.

## Twenty-two bounded surveys

Use the original [tilted proposals and their envelopes](TILT.md). A component has point evidence $w_i$ including its prior and a joint-event envelope $u_i$. On the **whole** proposal list in native order, choose components with probability proportional to $w_i u_i$. Inside a component generate all conditional event innovations with that component's own proposal. Write $\rho$ for the joint-event importance weight divided by $u_i$, so $0\le\rho\le1$. Require the log ratio to agree with the registered sampler within $10^{-9}$ and never exceed zero. Do not clip ratios. Retain any exponential underflows. Check that the generated completions satisfy every interval and upper report within $10^{-8}$ log cm. The $10^{-11}$ proposal adjustment in the historical archive is absent from this mathematical target.

For each survey split the full proposal probability axis into $M=32{,}768$ bins of equal probability. Independently draw **two** replicates in each bin. For replicate $k=0,1$ use PCG64 with SeedSequence entropy [2482997, zero-based alphabetical index among all 29 surveys, $k$]. Draw the component uniforms $(i+U_i)/M$ for $i=0,\ldots,M-1$ in that order. Then generate fresh event uniforms by increasing covariance group and increasing bin within group, in the original tilt order. Use both replicates for all five probes and seven thresholds. Grouping is only for computation. In the ideal experiment the underlying uniforms are independent on $(0,1)$, giving two independent random draws within each stratum. The samples are independent of the fixed packet, its scrambled Sobol populations and earlier studies.

Averaging over the equally weighted bins gives $P_s(c)=E[\rho F]/E[\rho]$. The denominator is positive. Let $A=\sum_{ik}\rho_{ik} F_{ik}$ and $B_*=\sum_{ik}\rho_{ik}$. Use $A/B_*$ as the point estimate. No unbiasedness of this ratio is assumed.

### A direct paired bound for a ratio

For $t\in[0,1]$ define $Z=\rho(F-t)$, so $-t\le Z\le1-t$. Within bin $i$, let $\mu_i=E[Z\mid i]$, $W_i=Z_{i0}+Z_{i1}-2\mu_i$ and $D_i=(Z_{i0}-Z_{i1})^2$. The pair shares its conditional law and consists of independent draws, giving $EW_i=0$ and $EW_i^2=ED_i=2\operatorname{Var}(Z\mid i)$. In addition $|W_i|\le2$ and $0\le D_i\le1$.

For $\lambda>0$ set

$$
h(\lambda)=\frac{\exp(2\lambda)-1-2\lambda}{4},\qquad
d(\lambda)=-\log[1-e^{2\lambda}h(\lambda)].
$$

Use $\lambda$ in the fixed list $0.02,0.04,0.08,0.12,0.16,0.20,0.26,0.32$. Check that every $d$ is finite, positive and $2d<\lambda$. The exponential series and $|W_i|\le2$ give $\exp(\pm\lambda W_i)\le1\pm\lambda W_i+h W_i^2$. Since $1-\exp(-dD_i)\ge(1-\exp(-d))D_i$ by concavity,

$$
E\exp(\pm\lambda W_i-dD_i)
\le 1+h EW_i^2-e^{-2\lambda}(1-e^{-d}) ED_i=1.
$$

For $t=P_s(c)$ the sum of $\mu_i$ over the equal-probability bins is zero. Multiplication over independent bins, Markov's inequality and a union bound give simultaneous acceptance of all **true** values under

$$
|\lambda(A-tB_*)|\le L+d\sum_i D_i(t),
\qquad L=\log(2\times22\times5\times7\times8/0.05)
$$

for every listed $\lambda$. This is a separate 95% simultaneous event for the CDFs under ideal sampling and exact computation. It conditions on the archived data, fitted packets, fixed thresholds and probe choices. It needs no independence across thresholds, probes or surveys. It supplies no allowance for model misspecification, physical measurement errors beyond the model, or floating-point mistakes.

For each $\lambda$ invert both signed inequalities. The sum $D(t)=\sum_iD_i(t)$ is a quadratic in $t$ and $|D'(t)|\le2B_*$ since each within-pair difference has magnitude at most one and the absolute slope is at most the sum of its two ratios. Therefore $\lambda(A-tB_*)-dD(t)-L$ decreases and $\lambda(tB_*-A)-dD(t)-L$ increases when $B_*>0$. Both are nonpositive at $A/B_*$. Use the endpoint 0 or 1 when accepted, otherwise bisect the appropriate side 64 times and retain the outer endpoint. Intersect over the eight choices. If $B_*=0$ or verification fails, return a vacuous interval $[0,1]$, flag the failure and withhold affected claims.

### Numerical controls and records

* Check the paired moment inequality on finite test laws, signed inversion against direct enumeration of a small experiment, and the implementation on a known conditional Gaussian. Preserve the sums of $\rho$, $\rho F$ and the three coefficients of $D(t)$ in each of 128 contiguous blocks of 256 bins. Also preserve digests of sampled component indices, log ratios and conditional CDFs in replicate and bin order. These support replay of the uncertainty analysis. Recomputing the conditional CDFs requires a fresh run.
* For the two single-event surveys, Askja and Hudson, also integrate the conditional CDF deterministically. Weight components by point evidence times the univariate Normal event probability. Retain a descending-weight prefix with omitted normalized probability at most $10^{-10}$. Record the omission. Integrate over a uniform conditional truncated-Normal quantile using Gauss–Legendre rules of orders 24 and 48, transforming $v\in[0,1]$ to $(1-\cos(\pi v))/2$ with the corresponding Jacobian. If any probability changes by more than $10^{-7}$, keep the discrepancy and add orders 96 and 192. Flag final differences above $10^{-7}$ or deterministic results outside the paired limits by more than $10^{-7}$. These numerical checks are separate from the simulation guarantee.
* Preserve every failed check. Use the same model source, packet and data digest guards as the occupied-label study. Reject inconsistent counts, modes, probes or identities. Save all probes and thresholds even when discrepancies are small.

## Comparison

Give $P_s(c)-Q_s(c)$ and its absolute value, each with the corresponding simulation limits. Flag separation from zero and absolute differences above or below 0.01 and 0.025 only when the entire range supports that direction. For each packet central 95% interval also report its probability under $P$ by subtracting the two endpoint CDFs with opposite corners. These are probabilities under the fitted model. They say nothing by themselves about the coverage of true deposits.

For each probe role report the largest absolute discrepancy and the mean of the per-survey mean absolute discrepancies. Keep the four fixed levels separate from the three packet quantiles. Give one vote per survey and show point-only and bounded surveys separately. Compare exterior-gap and angular-gap means with the two measured roles averaged within survey, again with opposite corners. Do not treat probes, thresholds or sites as independent eruptions. A small discrepancy at these finite locations cannot exclude much larger differences elsewhere, in tail expectations or in integrated volume.
