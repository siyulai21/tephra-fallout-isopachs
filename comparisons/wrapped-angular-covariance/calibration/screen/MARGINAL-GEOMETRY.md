# Putting both probe probabilities on the same geometry

[Initial protocol](MARGINALS.md) · [Geometry bound](GEOMETRY.md) · [Training inputs](geometry/bounds.csv)

## Why this addition is needed

This is a **post hoc implementation audit**. The original comparison used [reconstructed candidate likelihoods](../../../../benchmarks/wrapped_angular/calibration_events.py) and [stored probe geometry](../../../../benchmarks/wrapped_angular/calibration_marginal_gaussian.py). Its conditional cross-covariance multiplied the probe basis by the *stored* training basis. The likelihood covariance used the *reconstructed* training basis. The two sets of geometric inputs can differ after serialization and recomputation. For six surveys the [per-row basis-change limit](geometry/) is nonzero. Another ten differ only in angular inputs. Preserve the original thresholds, controls, moments, simulations and scores. Do not assume either that every difference vanishes or that this mixture of arithmetic operations is itself the intended full posterior.

All raw results are known. The largest absolute discrepancy upper endpoint across 770 bounded contrasts was about 0.008436, below the prespecified 0.01 threshold. Thirty-five signed differences excluded zero. The largest absolute point-only difference was about 0.000014. This supplement asks whether the comparisons hold when the **entire** model uses the packet geometry. No fresh independent replication is claimed.

## Two transfers at one probe and one threshold

Keep the original observations, projected input coordinates, bed covariances, censor model and candidate modes of [the geometry study](GEOMETRY.md). Use the same 225,792 labels with positive-weight support as specified there. A subscript $r$ denotes reconstruction and $s$ storage. Write the reconstructed reading covariance, labelled mean and regional training basis as

$$
K=B_rB_r^\mathsf{T}+\Sigma,\qquad \mu_r,\qquad B_r,\qquad \Sigma\succeq \nu^2 I,\quad \nu^2=0.045.
$$

Here $\Sigma$ integrates out local bed variability and reading error. Store the probe's row as $b$ and the probe mean as $m$, both from **stored** geometry. At a given label and completed vector $y$, the calculation used a Normal CDF with conditional mean and variance

$$
m+c^\mathsf{T}K^{-1}(y-\mu_r),\qquad bb^\mathsf{T}-c^\mathsf{T}K^{-1}c,\qquad c=B_s b^\mathsf{T}.
$$

The CDF is averaged over the reconstructed posterior law of label and completed readings. First replace $c$ by $c_0=B_r b^\mathsf{T}$. This gives the actual distribution of $m+b\beta$ under the **reconstructed state** law, using the same stored probe function. Then change the complete state law to storage, again retaining $m+b\beta$. This last step costs at most the common-state total variation bound $T$ in [the preceding calculation](geometry/). Neither step moves probe positions, masks or thresholds.

## Bound on the cross-covariance replacement

Use the original training-row limit $d_B$ and good-set radius $R$. Pad to the common 126 standardized regional coefficients when needed. From the [basis definition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L267-L330), $\|b\|\le 7$. Indeed, the intercept contributes 16 to squared norm. Each of seven radial factors has magnitude at most $2/\sqrt3$, including the inner correction since $0\le((R_0^2-r^2)/(R_0^2+l^2))^3\le1$ when $r<R_0$. The squared norm of the angular feature is at most $1+\sum_{j=1}^3 j^{-2}$. Each of the three local harmonic pairs has norm at most $1/j$. Their combined bound is

$$
16+\frac{28}{3}\left(1+\sum_{j=1}^3 j^{-2}\right)+\sum_{j=1}^3 j^{-2}<49.
$$

Put $\delta=\sqrt n\,d_B/\nu$. The operator norm of $K^{-1/2}B_r$ is at most one. Hence

$$
\|K^{-1/2}(c-c_0)\|\le7\delta,\qquad
\|K^{-1/2}c_0\|\le7.
$$

By the difference of squared norms, the absolute change in conditional variance is at most $D=49\delta(2+\delta)$. The correct conditional variance is at least $a=(1/16+n/\nu^2)^{-1}$, since conditioning further on all coefficients except the common intercept leaves variance $(1/16+\mathbf 1^\mathsf{T}\Sigma^{-1}\mathbf 1)^{-1}\ge a$. Require $D<a$. In particular the mixed variance is positive on **every** component under this check, including components absent from a simulation.

Write $CC^\mathsf T=\Sigma$ and $Z=C^{-1}(y-\mu_r-B_r\beta)$. The product of $K^{-1/2}[B_r\ C]$ with its transpose is $I$. Therefore

$$
\|K^{-1/2}(y-\mu_r)\|\le\sqrt{\|\beta\|^2+\|Z\|^2}.
$$

Under the reconstructed law conditioned on all report events, the probability that the left side exceeds $R$ is at most $\epsilon=10^{-14}$ by [the geometry calculation](GEOMETRY.md#a-high-probability-set-under-each-law). This gives a bound directly on **completed readings**. No conditioning of a Gaussian coefficient on the good set is required. The two conditional means differ by at most $7\delta R$ on the resulting reading event.

At any threshold the derivative of a Normal CDF in its mean has absolute value at most $1/\sqrt{2\pi(a-D)}$ over the variance range. Its derivative in log variance is bounded in magnitude by $\max_z|z|\phi(z)/2=1/(2\sqrt{2\pi e})$. The absolute log variance change is at most $-\log(1-D/a)$. Integrating the CDF differences and charging the bad event gives the allowance

$$
E=\epsilon+\frac{7\delta R}{\sqrt{2\pi(a-D)}}
-\frac{\log(1-D/a)}{2\sqrt{2\pi e}}.
$$

Use $E=0$ for $d_B=0$. The raw CDF compared with the complete stored-geometry CDF therefore differs by at most $W=\min(1,E+T)$. The comparison stays on the same physical chart position **as evaluated in the packet**. It never transfers probabilities of moving masks or of equal-valued but spatially shifted fields. The ordinary floating-point implementation and the preregistered ideal sampling conditions remain as before.

An independent review suggested a sharper bound. Retain both and use the smaller valid allowance. The intercept is unchanged, so writing $e=c-c_0$ gives $\|\Sigma^{-1/2}e\|\le h=5\delta$ using the nonintercept squared norm bound above, strictly below 25. For $C_\beta=I-B_r^\mathsf{T}K^{-1}B_r$, the correct conditional variance is $s^2=b C_\beta b^\mathsf{T}$. Since $\Sigma=K-B_r B_r^\mathsf T$,

$$
\|\Sigma^{1/2}K^{-1}c_0\|^2
=b(C_\beta-C_\beta^2)b^\mathsf{T}\le s^2.
$$

Therefore the absolute variance change is at most $2sh+h^2$. Relative to $s^2$ it is bounded by $u=2h/\sqrt a+h^2/a$. When $u<1$ we can use

$$
E_2=\epsilon+\frac{hR}{\sqrt{2\pi a(1-u)}}-\frac{\log(1-u)}{2\sqrt{2\pi e}}.
$$

Use $E_2=0$ at $d_B=0$ and omit this alternative if $u\ge1$. Both arguments apply to each scalar separately. Positive scalar variances for the mixed calculation do not require it to define a valid joint field.

## Registered checks for this supplement

* Verify the original marginal and geometry receipts before any reinterpretation. Require identical survey IDs, packet and input identities, effective modes, bounded counts and complete controls. Reject a nonzero training-basis change when averaging direct point controls unless the same transfer is accounted for there. Withhold a comparison and record failure on a missing or invalid identity or allowance.
* Use the frozen [training bounds](geometry/bounds.csv), SHA-256 `75c3bddb87092d767176a7498751a021c2fd712d62449769c89cf818d681859d`, and original [thresholds](marginals/thresholds.csv), SHA-256 `6711c41e76624a3bf52cb247e27ccf2a326ed36a3836106adb949a0444f70687`. Keep the original simulation event. Widen every full CDF range by $W$ in each direction and intersect with $[0,1]$. Keep the packet probability fixed. Recompute the signed, absolute, 0.01 and 0.025 classifications, opposite-endpoint central-interval bounds and comparisons across locations. Original point estimates stay labelled as the mixed calculation. A deterministic allowance is not a new point estimate.
* Exercise zero and positive changes, violation of $D<a$, direct Gaussian conditioning at both signs of the perturbation, and a manufactured case where pretending $B_s=B_r$ would give the wrong CDF. Reconcile all old and new decision counts. Widening cannot strengthen a separation or an upper-limit claim. Preserve any lost decisions and all original values.

## Separate numerical replay

Repeat all six cases with nonzero $d_B$ using stored geometry throughout. These are Aira-Osumi, Askja, Aso-4, Hudson, Shikotsu-1 and Toya. Use the same original training coordinates and labels in production order. For each label derive the training mean, local residual covariance, prior, training and probe basis, and probe mean with the exact same stored axis and continuation. Assert equality of these inputs before use. Use a single training basis matrix for the covariance and the cross product. Require the same archive hashes, probe coordinates, packet CDFs and thresholds, including any original numerical floors. Keep the original effective modes. Verify the conditional proposal against an independent completed-reading calculation. Retain both one-event quadratures and all previously required controls.

Use the same 32,768 pairs, PCG64 scheme, global survey indices and threshold definitions as the original experiment. Different envelope probabilities and event ordering can change labels, uniform assignments and numerical estimates. Report component-sequence digest agreement, maximum absolute shift in the point estimates and any estimates outside the original widened limits. A point estimate alone does not have to fall in those limits. The repeat is a dependent numerical check. It does not replace the original simultaneous guarantee. For an additional diagnostic only, inspect whether the two confidence ranges overlap, comparing the repeated same-geometry CDF with the widened range above. Each experiment alone has simultaneous ideal coverage of at least 95% over its registered comparisons. The union bound gives at least 90% for both sets jointly, without assuming independence. Flag any nonoverlap for review and withhold the affected interpretation. Use no additional sign claims from this repeat.

The deterministic amendment adds no sample to the original analysis. The separate numerical check preserves location and threshold selection. Neither certifies floating-point errors or calibration against observed deposits.
