# Can one Gaussian projection resolve the Enco 97.5th percentile?

[Convex volume](../enco-convex-volume/README.md) · [Earlier spatial bounds](../enco-interpolation/design.md) · [Sector floors](../enco-sector-sums/README.md)

## Scope fixed before the new calculations

The previous comparison put the probability of exceeding **10,000 km³** in the original Enco law between 1.99136% and 3.13550%. The stored posterior and finite numerical grids had suggested a small enough probability to make the 97.5th percentile lower than this threshold. The continuous, unscreened calculation left the question unresolved. The known results motivate this exploratory follow-up. It uses the **same one survey, one original model, one threshold** and no more restrictive physical assumptions. Neither an approximate posterior nor simulated volumes determine the answer.

Use the complete historical law from the [convex volume study](../enco-convex-volume/design.md), all 225,792 native labels at their own posterior weights, the historical observation and geometry hashes, the single reported minimum fitted at its stated value and the coherent regional integral over the entire equal-area disk. Denote the volume by $V$, the threshold by $T$ and the original model by $P$. Planar normalization $Q$ supplies existing evidence and controls only. No local bed noise enters $V$.

The decision is whether an upper bound on $P(V>T)$ is strictly below 0.025 in **both** nominal and adverse calculations. Use at least a further $10^{-8}$ clearance. If so, the 97.5th percentile of the full original-model volume is at most 10,000 km³. Otherwise retain the unresolved decision unless a lower bound above 0.025 is established independently. Compare the direct older ceiling, unshifted first moment with lower and upper slope, the translation construction and projection construction below. Use the best of these valid ceilings separately by label **before** posterior averaging. Keep the preceding aggregate ceiling when stronger. Report all differences in probability and the weight of unattempted labels. No assumption of physical accuracy or of optimality of a numerical search enters this rule.

## First-moment envelope

Work within one point-conditioned label. Write $\beta=b+LZ$ with independent standard normal coordinates $Z$ and $LL^\mathsf T=C$, $0\prec C\preceq I$, for the whitened regional coefficients. At every location the log field is a deterministic transport plus $x^\mathsf T\beta$. The basis row $x$ has intercept entry 4 everywhere. Thus
$$
w=\frac{L^{-1}e_0}{\|L^{-1}e_0\|},\qquad s=\frac4{\|L^{-1}e_0\|}>0
$$
give a unit direction and an independent common log-amplitude standard deviation. All coordinates and loadings refer to the chosen label. Every reported point and every prior label enters the calculation.

Retain the 2,112 [signed vertex boxes](../enco-interpolation/design.md) with 64 radial error strips and four transport subdivisions in each direction. Each actual basis row is in the bilinear convex combination of the corresponding boxes $c_j+[-d_j,d_j]$. $W_j>0$ bounds the integrated exponential of deterministic transport times that interpolation weight, including the conversion to km³. Recover the original weights from the normalized ones by adding $4u$ on the log scale. The earlier [coordinate identity](../enco-overlap/design.md) is constant in space for each scale and mean shape. It applies to all three dilution rules. The same geometric basis, signed boxes and integration rule must be verified on both sides.

For any translation $Z\to Z+h$, put
$$
B_j^2=c_j^\mathsf T Cc_j+2d_j^\mathsf T|Cc_j|+\|d_j\|^2,\qquad B=\max_j B_j,
$$
$$
U(h)=\log\sum_j(W_j/T)\exp\{B_j^2/2+c_j^\mathsf T(b+Lh)+d_j^\mathsf T|b+Lh|\}.
$$
Absolute values are componentwise. $B_j$ bounds the spatial Gaussian SD in the box by $C\preceq I$. Thus $B$ bounds every loading norm by convexity. The expected exponential at a location is convex as a function of its basis row. Jensen's inequality over its interpolation weights and bounds on the linear and quadratic terms in each box give $\log E[V(Z+h)/T]\le U(h)$. This convex upper is finite for every finite translation. Verify its value at the translated normalized posterior against the preceding label moments.

## Translating the Gaussian

The log integral $f=\log V$ is finite, convex by Hölder and $B$-Lipschitz by bounded spatial loadings. At each translation the Gaussian quantile $q(z)$ for $f$ at probability $\Phi(z)$ has derivative at least $s$ by the [unrestricted-event proof](../enco-convex-volume/design.md). Its derivative is at most $B$. Indeed, enlarging $\{f\le t\}$ by a ball of radius $a$ stays within $\{f\le t+Ba\}$. Gaussian isoperimetry gives a probit increase of at least $a$ there. Positivity and differentiability follow from the common independent amplitude. The convex support plane of $q$ then gives
$$
\Phi^{-1}\Pr(V(Z+h)\le T)\ \ge\ r_{s,B}(U(h)),\qquad
r_{s,B}(x)=\min_{s\le t\le B}(t/2-x/t).
$$
Clip $\sqrt{\max(0,-2x)}$ to $[s,B]$ to minimize. The function $r$ is concave and decreasing. At a fixed Gaussian mass, the translated measure is largest for a halfspace on the increasing side of the likelihood ratio in $h^\mathsf T Z$. Hence, with $z_0=\Phi^{-1}\Pr(V(Z)\le T)$,
$$
z_0\ \ge\ r_{s,B}(U(h))-\|h\|.
$$
Taking the largest tested right side is valid without an optimizer convergence claim.

A diagnostic also bounds what translations can achieve **using this envelope**. For every subgradient $g$ of $U$ at a trial $h$, put $A=U(h)-g^\mathsf T h$. For any $h'$ and $t\in[\max(s,\|g\|),B]$,
$$
r_{s,B}(U(h'))-\|h'\|\le t/2-A/t-g^\mathsf Th'/t-\|h'\|\le t/2-A/t.
$$
Each gradient combines loadings from the same vertex boxes, so $\|g\|\le B$. A minimum of $r_{\max(s,\|g\|),B}(A)$ over proposed tangents bounds the optimal translation proof from above. It gives a **lower bound on this method's best ceiling**, without giving any lower bound on true survival. Do not extend this diagnostic to the projection method.

## Conditioning on a projection

For a unit vector $v\perp w$ condition on $Y=v^\mathsf TZ=y$. The conditional mean is $b+py$, $p=Lv$, and covariance $C'=C-pp^\mathsf T$. Work in $v^\perp$, retaining the independent amplitude $s$. This avoids any inverse of the singular $C'$. The conditional CDF at $T$ lies strictly between zero and one for finite $y$. Its probit $z(y)$ is concave in $y$ by Ehrhard's inequality on the Gaussian sections in $v^\perp$, since $f$ is jointly convex in the projected and remaining coordinates.

For each vertex, $x^\mathsf T C'x=x^\mathsf TCx-(x^\mathsf Tp)^2$. Therefore replace $B_j^2$ above by
$$
B_j(v)^2=B_j^2-\max(0,|c_j^\mathsf Tp|-d_j^\mathsf T|p|)^2,\qquad
B(v)=\max_j B_j(v).
$$
Use
$$
U_v(y)=\log\sum_j(W_j/T)\exp\{B_j(v)^2/2+c_j^\mathsf T b+d_j^\mathsf T|b|
+y\,c_j^\mathsf Tp+|y|\,d_j^\mathsf T|p|\}.
$$
This bounds the conditional log mean of $V/T$ by the same convexity argument and a triangle inequality. The nodal floors $z_i=r_{s,B(v)}(U_v(y_i))$ yield a lower bound on $z(y)$ by straight chords through neighboring floors. At fixed $s,B(v)$ these ideal floors are themselves concave in $y$, since $U_v(y)$ is convex and $r$ is concave and nonincreasing. In exact arithmetic refining the grid therefore improves or preserves the interpolated probit floor. Rounding or separate nodal perturbations can disturb this property. The chord remains valid whenever its endpoints are valid floors. The additional integration upper below, especially its rule for a sign change, can sometimes favor a coarser mesh.

On a bin with chord $\ell(y)$, the conditional survival is at most $S(\ell(y))=\Phi(-\ell(y))$. For both endpoints nonnegative, $S$ is convex, so integrate the straight chord through the two endpoint survivals. For both endpoints nonpositive, use its concavity and Jensen's inequality at the bin mean. For opposite signs use the smaller of the largest endpoint survival and
$$
S(E\ell)+\phi(1)(\max\ell-\min\ell)^2/8.
$$
This follows from $S''(z)=z\phi(z)\le\phi(1)$ and the bound on variance by one quarter of the squared range. For $a\le y\le b$ the unnormalized Gaussian mass is $m=\Phi(b)-\Phi(a)$ and the first moment is $\phi(a)-\phi(b)$. Use the survival form on the right tail, verify a positive mass and a mean within the bin, and use the largest endpoint survival when a stable mean is unavailable. Include the two outside tails at unit survival. Different projections define different conditional likelihoods. Minimize the **integrated** upper limits across directions, without mixing pointwise conditional results.

The need for a different direction can be real. Take $f-\log T=\mu+sZ_0+\log\cosh(dY)$, two positive exponential patches. Then the exact translated log mean is $\mu+(s^2+d^2)/2+sh_0+\log\cosh(dh_1)$. When $\mu+(s^2+d^2)/2\ge-s^2/2$ the translation bound is maximized at zero by using $r_{s,B}(x)\le s/2-x/s$ and $-h_0\le\|h\|$. For $\mu=-cd$ and fixed $c,s>0$ as $d\to\infty$ the upper survival tends to one. Actual survival tends to $2\Phi(-c)$ by dominated convergence, and the mean gradient orthogonal to the intercept vanishes at zero. Conditioning on $Y$ leaves only the amplitude and recovers the exact conditional probit at every node in the absence of spatial box errors. This example separates a method limitation from the physical plausibility of any particular model.

## Effort, controls and disclosures

1. Restore the preceding source inventory and controls for Enco at 10,000 km³. Require the previous [decisions](../enco-convex-volume/decisions.csv) SHA-256 79b63bf3b4f8fb12c6ec4aa47175cc2989fb425abecb2e9af52acb367ef8c131, the [source inventory](../enco-convex-volume/sources.csv) SHA-256 0671edd3ddc008bd60dff2ec431ce98a6344ff12e181d92860a53317c6087718 and the [sector labels](../enco-sector-sums/labels.csv.gz) SHA-256 0344ddef74aeb9aecd1a50c8eaab2edcc3c392dafd6b99e5d66a5c50f7a108d2. Verify the nominal and adverse direct label ceilings before any new comparison. Use the previous minimum of the $P$ conditional cap and the likelihood-ratio transfer of the $Q$ cap. Preserve the old maximum allowance for tiny terms in the aggregate.
2. Select exactly 4,096 labels by descending nominal posterior weight times the nonnegative gap between that ceiling and the earlier updated sector floor at the same label. Use zero as the floor only for this priority calculation when the sector row was absent. Resolve ties in native group-major, shape-minor order. Preserve labels and weights, rankings, source identities and earlier per-label floors when available. Keep the old ceiling at every other label, without renormalizing. Require the old and each new conditional ceiling above the supplied floor within $10^{-8}$. A discrepancy larger than the allowance requires investigation before interpreting the trial.
3. Verify $0\prec C\preceq I$, the Cholesky product, the independent amplitude in both coefficient and observation space, and order of the groups and shapes. Confirm the $4u$ offset with the original deterministic model at the training sites and at the spatial vertices, and verify the normalized integrated moment after the corresponding Gaussian translation at every selected label. Check the intercept is exactly four in the vertex boxes. Use $10^{-12}$ for the contraction eigenvalue tolerance, $10^{-7}$ for log masses and log moments, and $10^{-8}$ for probability, loading and covariance checks, retaining the earlier signed interpolation allowances.
4. At nominal inputs start at $h=0$. Evaluate 25 trials including the initial state. With $g$ from normalized vertex weights and the componentwise sign of $b+Lh$ (zero at zero), set $A=U(h)-g^\mathsf Th$, $D=\|g\|$ and $h_*=-\max(0,1/2+A/D^2)\,g$. This proposes a maximizer for the affine minorant when $D\ge s$. Update toward $h_*$ by a fraction $2/(k+2)$ after trial $k$, numbered from zero. Require $D\ge s$ and $D\le B$ up to tolerance. Keep the best verified nominal and adverse bounds over the same trials and the diagnostic tangent limit for nominal inputs. Record any remaining optimization gaps. No fitted probability is needed to propose a shift.
5. Use two projection directions, the first from the largest term of $U(0)$ using $L^\mathsf T c_j$ with ties by vertex index, the second from the subgradient at the best nominal shift with ties by trial order. Remove the component along $w$ and normalize. Skip vectors of residual norm below $10^{-10}$, recording each skip. Independently verify unit norm and orthogonality. Use uniform nodes on $[-6,6]$ at steps 0.25 and 0.125 and retain both bounds. Include all weight outside those endpoints. Compare against a separate numerical integration of the chord survival on the selected label of highest priority for each of the four spatial scales that has any selected labels. Use adaptive scalar integration with absolute quadrature error estimate at most $10^{-8}$ on the chord survival. The independent integral minus its stated error estimate must not exceed the analytical integration upper by more than $10^{-8}$.
6. Perturbations preserve the preceding adverse input convention on all inherited probabilities and log masses. For the new formulas lower $s$ by $10^{-8}$, increase each upper slope by $10^{-8}$, increase each log mean upper by $10^{-7}(1+\|h\|)$ or $10^{-7}(1+|y|)$ as appropriate and increase the translation norm penalty by $10^{-8}(1+\|h\|)$. Lower the inferred probits by $10^{-7}$ for **both** nominal and adverse runs. Add $10^{-8}$ to a computed adverse aggregate ceiling, up to one. Keep the inherited ceiling with its own allowance wherever stronger. Test stable Gaussian survival calculations and positive summation, with an independent arithmetic reconstruction of the aggregate and agreement within $10^{-8}$. These are numerical sensitivity checks without directed-rounding guarantees.
7. Before historical use, exercise affine one-patch cases with exact known answers on both sides of $\mu=-D^2$, including equality. The analytical optimal translation for affine log volume with true slope $D>0$ is $h=-\max(0,1+\mu/D^2)g$. The upper slope $B=D$ is essential to equality in the negative branch. Treat a constant field directly, including a strict exceedance tie. Test the opposing-patch example, unequal masses, signed nonzero directions, vanishing projected gradients, mixed-sign chords, finite tails and synthetic box inflation. Check all analytical inequalities against independent one-dimensional integration for two-location fields with a common intercept. Check dual ceiling direction on every search trial. Keep all unfavorable checks, CPU cost, skips, ties and numerical failures. Do not replace the selected sample or expand the search because of the resulting comparison.
