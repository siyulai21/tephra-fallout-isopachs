# Radial variance, typical thickness and prior mean thickness

[Fixed 29-survey edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) · [Transport and covariance](../../../src/empirical_isopach/models/wrapped_angular/geometry.py) · [Posterior tail investigation](../enco-tail/README.md)

Transport changes the mean of **log** thickness. The Gaussian residual itself can change mean thickness on the physical scale, especially where many cumulative radial terms have become active. How large is that effect at sampled distances and over the rest of Earth? Could centering the residual on the physical scale suppress the archived instability? What would that centering do to the typical prior field, and which changes could instead limit residual variation?

## Fixed experiment

Use the 29 historical fitting inputs, verified against the previous input hashes. Use the vent and station positions only after input validation. Keep the original row multiplicities for radial summaries. Record the count of distinct positions separately and use the production rule for angular support at coincident sites. No reading, bound, measurement error, likelihood, posterior or predictive score enters the calculation. This investigation concerns the regional field. The observation process and the process for local bed preservation are excluded.

Use all four source scales $s=3,12,48,192$ km, both residual amplitudes $A=1,2$ and both powers $p=1,2$. The archived local-direction law and the two revised transport laws use the same wrapped basis. Check this directly for every design, including the fallback to crosswind polar geometry at zero local support. Keep the full-survey inner continuation and local support. Include one separate reference design with both parameters zero.

Use the WGS84 authalic radius $R$ and the equal-area disk radius $r$, with $d=2R\arcsin(r/(2R))$ the surface distance on the authalic sphere. Keep the production rim constant $D_0=2(6371.007180918)$ km distinct from $2R$. Use $d=0,1,3,10,30,100,300,1000,3000,6000,10000,15000,19000$ km and the antipode. Also evaluate the nearest, median and farthest station distances in each survey and summarize the results over all its actual station radii. A station radius does not imply observation at every azimuth. Report the amount of extrapolation from that survey at each fixed distance. Preserve results by geometry before any aggregation. Use equal weight for the 16 geometries and equal weight for surveys in descriptive summaries. Do not count the fixed distances as additional observations.

## Three different lognormal effects

In one mixture component, write the regional field in cm as

$$
\log Y(x)=M(x)+4 Z+w(x)^\top\beta,
$$

where $M$ is the selected transport log trend, $Z$ and the entries of $\beta$ are independent standard normals, and $w$ excludes the global intercept column. The angular spectrum and paired sine and cosine columns give $v(r)=\|w(x)\|^2$ independent of azimuth. Set $v_0=v(0)$, $c(r)=w(0)^\top w(x)$, $b^2(r)=\|w(x)-w(0)\|^2=v+v_0-2c$, and $G(x)=\exp(M(x)-M(0))$. Distinguish

1. $E[Y(x)]/\operatorname{med}(Y(x))=\exp(v/2)$ at fixed intercept. Marginalizing the intercept contributes another factor $\exp(8)$.
2. $E[Y(x)]/E[Y(0)]=G(x)\exp(\Delta)$, where $\Delta=(v-v_0)/2$.
3. $E[Y(x)/Y(0)]=G(x)\exp(b^2/2)$. The median of this ratio is $G(x)$, with central 95% interval $G(x)\exp(\pm\Phi^{-1}(.975)b)$.

The last two expressions are invariant to the independent intercept. Each identity conditions on the component. An average of component medians need not be a mixture median. Record the signs and extrema of $\Delta$ and $\Delta-b^2/2$, including any reversal due to the inner continuation. Report how often each induced median correction would exceed a factor of two or ten in magnitude at the nearest, median and farthest sampled distances, and at the fixed distances. Keep the direction of each change.

For an independent scalar calculation let $L_j=3\cdot4^j$ km, $0\le j\le6$, $t_j=r^2/(r^2+L_j^2)$ and

$$
\tilde t_j=t_j+\frac{L_j^2}{r^2+L_j^2}
\left(\frac{(r_*^2-r^2)_+}{r_*^2+L_j^2}\right)^3,\qquad
h_s=\frac r{\sqrt{s^2+r^2}}\sqrt{\max(0,1-r^2/D_0^2)} ,
$$

with $r_*$ the inner radius. For wrapped weights $a_m$ at power $p$ and local support $u$, define

$$
N^2=\frac{1+\sum_{m=1}^3h_s^{2m}/m^{2p}}{\sum_{m=0}^8a_m^2 h_s^{2m}}.
$$

The zero harmonic has coefficient vector $w_R=A N a_0(\tilde t_j)_j/\sqrt 3$. Thus $c=w_R(0)^\top w_R(r)$, and $v$ is the sum of

$$
\begin{aligned}
v_R&=\|w_R\|^2,\\
v_A&=\frac{A^2}3 N^2\left(\sum_{m=1}^8a_m^2h_s^{2m}\right)\sum_jt_j^2,\\
v_L&=u^2\sum_{m=1}^3\left[
\frac{h_3^m-h_s^m}{m}\left(\frac{D_m}{\sqrt{r^2+D_m^2}}\right)^m
\right]^2,\qquad (D_1,D_2,D_3)=(48,12,12)\ {\rm km}.
\end{aligned}
$$

## Counterfactuals

Compare subtracting $\Delta$ from the log trend at each radius with subtracting $b^2/2$. Each matches one of the two mean ratios above to $G$, keeps the vent unchanged and shifts the corresponding component log median by the same deterministic amount. Evaluate both changes even where the two agree.

Compare a different prior on the regularity of the residual by replacing its basis with

$$
w_\tau(x)=w(0)+a(r)(w(x)-w(0)),\qquad
a(r)=(1+b^2(r)/\tau^2)^{-1/2},\qquad \tau^2=2\log F.
$$

Use $F=2,10$ separately and as a two-point prior with equal mass independent of the existing mixture. The resulting finite-rank Gaussian fields at fixed $F$ have positive semidefinite covariances. Vent increments keep their signs and mutual correlations, and their variances are at most $\tau^2$. In coefficient space the radial map $z\mapsto z/\sqrt{1+\|z\|^2/\tau^2}$ has radial and transverse derivatives $a^3$ and $a$, respectively. It contracts all pairwise distances and preserves the first derivative at the origin. This bounds mean-square increments without forcing any change to a component log median. The inflation in the mean realized ratio is bounded by $F$ within each such component and by six under the two-point prior for a fixed original component. The ratio of means has a different formula. Calculate that ratio, both variance contributions from directional terms and the median-relative 95% spread under both caps. For the equal mixture use the true mixture CDF, including the deterministic vent case. These regularity levels are illustrative. They are neither geological estimates nor new defaults.

To compare with physical thinning, use a still-air reference ($e=0$, ordinary dilution, zero inner radius and local support) at all six transport reaches, all 16 geometries and all fixed distances. Record any mean above the vent despite a decreasing median, including the specific stress case $s=192$, reach $10{,}000$ km, $A=2$ and both powers. Compare the three physical ratios to their respective counterfactuals. No trend or variance correction will be tuned to the result.

## Can either mechanism remove the archived transport instability?

The earlier posterior wedge suggests a separate, prior-only analytical test. For every survey, $0\le t_j,\tilde t_j\le1$, $c\ge0$, $v_0\le28/3$, and

$$
v\le\frac{28}{3}(1+1+1/4+1/9)+(1+1/4+1/9).
$$

Consequently both proposed subtractions are bounded above by
$C=(\sup v+28/3)/2$, using the displayed universal upper allowance in place of $\sup v$. This does not bound the intercept or any realized residual. The two regularity alternatives have zero deterministic subtraction.

Fix $s=192$ km, reach $\ell=30$ km, eccentricity $e=.98$, and all transport bearings. For each bearing consider the equal-area wedge $r_0=800$ to $r_1=900$ km and half-angle $\theta=.5^\circ$. Set $q_i=\sqrt{s^2+r_i^2}$, $g_1=\sqrt{1-(r_1/D_0)^2}$, $\alpha=1/[\ell(1-e)]$, $H=e/(1-e)$. A lower bound on the original log trend everywhere in this wedge, including any of its three dilution branches, is

$$
M_*=\log(100)+\log(1+\alpha q_0)-\log(1+\alpha s)-3\log(q_1/s)
-\alpha(q_1-s-e r_0g_1\cos\theta)-3\log(1+H/32)-3\log(1+H).
$$

Indeed the deflection is between zero and one there. The common polar cubic is at most $H/32$ because the product of core and fractional opening is at most $1/4$, and each extra stretch is at most $H$. Compute the same conservative check for the normalized law by subtracting its exact planar offset, and for tapered advection by subtracting $\alpha e r_1 s/q_0$. Keep any inconclusive results.

With area $S=\theta(r_1^2-r_0^2)$ for $\theta$ in radians, Jensen's inequality on the sector gives at least $10^{-5}S\exp(M_*-C)$ km³ whenever its area-averaged residual including the global intercept is nonnegative. This event has probability at least one half by symmetry, even for a singular residual. Test that volume against $4\pi R^3/3$. If it strictly exceeds this reference, calculate the resulting prior probability floor by summing the prior mass of the specified scale, reach and eccentricity across all bearings, dilution branches, geometries and noise settings, and multiplying by one half. The branch weights depend on survey geometry, but sum to the original shape weight. This event calculation neither conditions on field evidence nor infers a volume for any eruption.

## Verification and limits

Recompute $v,c,b^2$ directly from production basis vectors at all station positions and profile radii. Check non-axis directions, the vent, the inner boundary on both sides, the rim and the antipode. Compare capped variance and pairwise increments against explicit coefficient vectors. Check the mean transformations and mixture intervals by separate Gaussian quadrature and CDF inversion on synthetic correlated cases. Verify the still-air log trend against the production code. Check all three trend bounds directly on the wedge including its corners, all 16 bearings, all dilution branches and unit versus zero unresolved angular variance. Numerical checks diagnose implementation errors. The wedge implication requires the analytic inequalities.

Report absolute discrepancies and retain any check failure above $10^{-9}$ in logs or variance, investigating roundoff rather than silently changing the allowance. Preserve the input hashes, full profiles, controls and commands. No posterior draws, transport refits, map edits or model recommendations are authorized by this comparison.
