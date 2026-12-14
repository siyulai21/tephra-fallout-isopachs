# Arithmetic correction before historical volume calculations

[Registered design](design.md) · [Original point likelihood](../../../src/empirical_isopach/models/wrapped_angular/regional.py)

The initial inventory check stopped because the stored volume draws have two rows. Their combined count is the array size. Both input and posterior hashes matched. After correcting the row-count check the preflight restored 18 packets and passed the first four complete point-survey likelihood controls. At Mount St. Helens it stopped on the absolute $10^{-7}$ log-weight agreement criterion.

An isolated diagnostic over all 225,792 Mount St. Helens likelihoods found 258 discrepancies above tolerance between independently computed binary64 quadratic forms. The largest was $3.818422555923462\times10^{-7}$ log units. The first encountered difference was $2.207234501838684\times10^{-7}$ at zero-based covariance group 0 and shape 339, with log weight near $-7.3$ million. The rounded observation covariance matrices were bitwise identical for that group. No historical concentration-study volume calculation preceded this note.

## Verification without changing the likelihood or tolerance

Keep the raw discrepancies. For every point-only survey let $K=BB^\top+\Sigma$, where $B$ is the basis at all observations. The positive definite covariance $\Sigma$ includes spatial preservation covariance, independent reading scatter and the $10^{-9}$ training diagonal. Let $r$ be the discrepancy of log data from one deterministic mean shape. For any numerical solution $x$ of $Kx=r$ form
$$
D(x)=2r^\top x-\|B^\top x\|^2-x^\top\Sigma x .
$$
Then $r^\top K^{-1}r-D(x)=\|K^{-1/2}(r-Kx)\|^2$. Another check follows by expanding the penalized residual objective. For any vector $a$,
$$
\begin{aligned}
P(a)&=\|a\|^2+(r-Ba)^\top\Sigma^{-1}(r-Ba),\\
P(a)-D(x)&=\|a-B^\top x\|^2+
 \|\Sigma^{-1/2}(r-Ba-\Sigma x)\|^2 .
\end{aligned}
$$
The minimum of $P$ is $r^\top K^{-1}r$, attained at $a=B^\top K^{-1}r$. Take $a=B^\top x$ for the diagnostic. Check that $\Sigma$ has smallest eigenvalue above half the minimum independent variance. Using that half as the denominator, the squared residual divided by the denominator bounds the remaining quadratic error in exact arithmetic.

Compute $D$ independently for the Cholesky and LU solutions in the uncontracted expression. Retain the determinant, coefficient and covariance checks. Use extended precision products when the preliminary quadratic exceeds $10^6$ or the raw log-weight disagreement exceeds $10^{-8}$. Record the platform precision. Require corrected log-weight agreement and diagnostic quadratic gaps within the original absolute $10^{-7}$. Use the refined Cholesky log weights for the complete calculation, and retain the original solver and summation order for the production screening check. Keep all original conditional coefficients and weights in each stored mixture. Include a manufactured perturbed solution, the normalized log mass associated with the raw disagreements, and a comparison of normalized log weights. These are sensitivity checks in floating point, without a directed-rounding guarantee.
