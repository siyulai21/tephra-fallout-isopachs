# How narrow can a posterior interval be at a given location?

[Historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence) · [Prior variation](../enco-radial-prior/README.md) · [Near-source contrasts](../enco-vent/README.md)

The radial uncertainty study described an unconditional prior. Fitting can substantially constrain those coefficients. How much uncertainty must remain even if all fitted log readings were known exactly, including the latent values of interval reports? Where in a survey does this unavoidable variation become large? Register the comparison before computing the survey results. No catalogue entry changes.

## Which family of laws is covered?

Use the same 29 historical all-site surveys as in the [vent comparison](../enco-vent/design.md). The previous posterior and fitting checksums, mode, training rows, covariance type, vents, projected axes, unsampled radii, support and measurement errors must agree. Preserve repeated observations, the historical minimum-as-point policy and every finite bound. Use the archived continuation after verifying its coordinate reconstruction within the earlier geometry tolerance. There is no added source component. Work on the coherent regional field before any observation noise or preservation effect is added to a prediction.

Fix this design and the specified Gaussian hierarchy. For a covariance label the vector of **potential completed log readings** in cm is

$$
Y=m+B\beta+\varepsilon,\quad \beta\sim N(0,I),\quad
\varepsilon\sim N(0,K),\quad \varepsilon\perp\beta .
$$

Here $B$ includes the spatially constant column 4, so its log intercept has prior variance 16. Write $a$ for the amplitude of the seven radial transitions, $n$ for the bed noise standard deviation, $f$ for its spatially correlated fraction, $L$ for the matching correlation matrix and $d_i$ for any additional reading deviation. Then

$$
K=n^2[fL+(1-f)I]+\operatorname{diag}(d_i^2+10^{-9}).
$$

$K$ includes local bed structure at the observing sites. It is positive definite even with repeated sites since $n\ge0.3$ and $f\le 1/2$. Keep each of the 256 covariance settings, including both amplitudes, all scales, powers, noise levels and spatial fractions and lengths. They cover all 225,792 labels. The shape affects $m$ and the prior mass. At fixed survey geometry it adds no new covariance settings.

All claims uniform over labels refer to **this amplitude law and conditional Gaussian hierarchy**. They include arbitrary mixtures over the permitted labels and completed reading values, so long as the conditional coefficient laws given those quantities are preserved. They cover exact conditioning on upper or interval reports through mixing over the possible completions. They also cover restricting to labels selected from the observations. They exclude selection based on the remaining coefficient residual, priors modified after observing the field and nonlinear or non-Gaussian observation equations. The results give a model-imposed constraint on reported precision. They imply neither frequentist coverage nor adequate uncertainty for real fallout.

## A lower bound on the width of every interval

For one complete label, conditioning on **all raw completed readings** gives

$$
\beta\mid Y\sim N(u,C),\quad
C=(I+B^\top K^{-1}B)^{-1},\quad
u=CB^\top K^{-1}(Y-m).
$$

This $C$ is the coefficient covariance conditional on the complete vector $Y$. It excludes the variation in conditional centres induced by unknown interval completions or different labels. The standard deviation of a scalar log prediction with coefficient row $v$ is $s=(v C v^\top)^{1/2}$. A point uses its basis row, and a log ratio uses the difference of the two rows. $s$ depends on geometry and noise, with no dependence on $m$ or the numerical values of $Y$. In particular the three transport laws in the prior comparison have the same $s$ at fixed covariance label, support and inner radius.

An interval of length $w\ge0$ on the log scale has the greatest probability under this conditional normal if it is centred at the conditional mean. Differentiate with respect to the left endpoint or use symmetry and unimodality. Thus its probability is at most
$$
H_s(w)=2\Phi(w/(2s))-1,\qquad H_0(w)=1.
$$
This inequality averages over arbitrary conditional centres, including truncated or simulated completions. If $s_*$ is the smallest standard deviation over all labels, every interval of probability at least $q$ has length at least
$$
w_* = 2\Phi^{-1}((1+q)/2)s_* .
$$
Use $q=0.95$. In ordinary units a positive interval must have upper endpoint divided by lower endpoint at least $\exp(w_*)$. A location-to-location ratio is itself a positive random variable, so the same interpretation applies to an interval for that ratio. The statement concerns each specified scalar independently, with no simultaneous probability assertion.

For a finite, stored Gaussian mixture an additional bound follows from the actual component weights $w_j'$ and conditional deviations $s_j$. Solve $\sum_j w_j'H_{s_j}(w)=q$ for its positive root. Use zero if the mass on deterministic components is already at least $q$. Retain all positive weights and normalize by their sum. This accounts for the distribution of deviations, without assuming identical centres. Compute the stored-law result directly from its covariance matrices and weights. It has no general transfer to a posterior with different weights.

## An independent check and a reduction

For any row $v$ the same variance is
$$
s^2=\min_h\left\{\|v-h^\top B\|^2+h^\top K h\right\},\qquad
h=(BB^\top+K)^{-1}Bv^\top .
$$
Completing the square gives the usual Schur complement. In this expression the middle radial and wrapped angular columns of $v$ and $B$ all scale together with $a$. The intercept and the separate local support columns are unchanged. For any fixed $h$ the objective is therefore nondecreasing in $a$ and in $n$. Minimization preserves that ordering. The minimum over the complete label set occurs among the 32 settings with $a=1,n=0.3$. Check all 256 before using the reduction. The two powers and different correlation patterns need no assumed ordering.

## A separate bound for continuous volume

Let $A$ be any fixed portion of the authalic disk with positive area, including the entire disk. Let $V_A$ be the positive integral of regional thickness on $A$, in km³. Its logarithm is the constant intercept plus a function of the shape and all remaining coefficients. Condition on these coefficients as well as the complete readings and label. The conditional Gaussian intercept then has variance
$$
s_V^2 = (1/16 + {\bf 1}^\top K^{-1}{\bf 1})^{-1}
       = 16 / (C^{-1})_{00}.
$$
The same concentration bounds apply after mixing over the remaining coefficients. This needs no discretization of $A$. It also bounds the log variance at every individual location from below, with no such implication for ratios where the intercept cancels. For a basic check, $s_V\ge(1/16+N/(0.3^2/2))^{-1/2}$ for $N$ observations, by the lower eigenvalue bound on $K$.

The [archived whole-field samples](../enco-tail/README.md) give a descriptive comparison with these mathematical limits. They have finite draws and numerical quadrature. Their empirical central interval need not satisfy a population inequality exactly. Preserve any such discrepancy and investigate it separately.

## Evaluation grid and records

1. Use all survey sites in canonical row order, retaining every repeated location and observation identity. At each site use the latent field itself. Use the vent and 16 equally spaced bearings clockwise from north starting at zero, at authalic arc distances 0.1, 1, 3, 10, 30, 100, 300 and 1,000 km. If $R$ is the WGS84 authalic radius, use projected disk radius $2R\sin(d/(2R))$ with the axes of the archived projection. Do not infer a crater radius. Report whether each ring lies inside the minimum-to-maximum span of observed radii. This is a radial comparison and does not imply that all directions are sampled.
2. On the same bearings take each successive pair of distances, including the vent to 0.1 km. Use the outer-to-inner ratio along that bearing. Combine the first four adjacent comparisons with the earlier finite contrasts by adding 0 to 1 km. These are point contrasts. Nothing is interpolated across all azimuths.
3. For each variable keep both lower spans, the minimum standard deviation, a label attaining the computed minimum in native order and its parameters. Include the global intercept calculation and both volume bounds for every survey. Report medians and ranges across the 16 bearings within each survey separately. Then describe distributions of the within-survey medians, giving each survey equal weight. Include the largest and smallest angular medians and their survey names. Retain weak bounds and geometric ties. These records are descriptive comparisons of actual designs.
4. For each stored law evaluate central 95% intervals for log thickness at the vent, at the nearest, lower-median and farthest recorded site in order of increasing arc with input row as tie breaker, and on the northward ray at 100 and 1,000 km. Add the northward 1 to 3 and 100 to 300 km log contrasts. Integrate the one-dimensional component normal CDFs using all positive weights and the full conditional variance including cross-covariance for each contrast. Compare the actual widths to both lower spans. Report the endpoint CDF residuals. Keep the stored volume interval from the historical report separate.

## Controls and numerical limitations

* Reproduce the variance both by precision conditioning and by the separate least-squares identity. Check the latter at all eight central-interval targets above for all covariance labels, including repeated coordinates when present. Verify positive definiteness, monotonicity in bed noise and amplitude and the intercept lower bound. Compute both volume formulae. Verify the 32-setting minimum against the complete set. Match each stored coefficient covariance to a reconstructed member with the same basis design, using the maximum absolute entrywise discrepancy. Ambiguous matches do not determine labels. Evaluate stored-law bounds directly, without inferring assignments from the nearest match.
* Verify that the two transported alternatives give the same basis under fixed support. Check the zero-noise limit on a manufactured example, a single reading with an intercept, replicated readings with correlated and independent noise, and agreement for complete observations under a direct Gaussian conditioning formula. Include a deterministic contrast, a mixture of normals achieving the concentration limit at a common centre, a separated mixture, and a conditional reading interval checked by independent positive quadrature.
* Test a positive two-region integral with a shared random intercept and a nonconstant coefficient against independent quadrature. Verify that conditioning only on the intercept would instead remove the very component establishing the bound. Compare the 95% limits to the corresponding central intervals and verify interval roots including deterministic mass.
* Require absolute differences below $10^{-8}$ in covariance entries, conditional variances, interval widths and CDF probabilities. For quantities larger than one allow a relative tolerance of $10^{-8}$. For reproduction of survey geometry use the earlier $10^{-10}$ absolute tolerance. For inverted mixture concentration report the lower end of the final width bracket and verify its probability unless it is zero. Preserve all discrepancies and withhold affected comparisons until resolved. The bounds hold in exact arithmetic with ordinary floating-point evaluations. No formal outward-rounding claim is made.
* Keep the raw numerical tables, input and posterior hashes, source, test cases and CPU times. Use one worker and bounded batches. No new fitted parameters, proposed catalogue method or revision to a case packet.
