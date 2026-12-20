# Fallout models

[Wrapped angular covariance](wrapped_angular/README.md) is the released reconstruction. The experimental competitor is a first-passage model of advection, diffusion and settling. It tests whether a single plume can explain the observations without a spatial covariance field. A displaced maximum is possible. One wind cannot describe multiple dispersal axes, a fissure or changing transport through a sequence.

## First passage to the ground

Start particles at effective height $h$ above an absorbing plane. Assume constant horizontal wind $u$, downward velocity $w>0$ and diffusivity $D>0$. The first contact time has density

$$
f(t)=\frac{h}{\sqrt{4\pi D t^3}}\exp[-(h-wt)^2/(4Dt)].
$$

At time $t$ the horizontal displacement has a bivariate normal density with mean $ut$ and covariance $2DtI$. Integrating their product over time gives the surface density. Write $b=u/(2D)$, $s=w/(2D)$, $k=\sqrt{b^Tb+s^2}$, $R=\sqrt{h^2+r^2}$ and absorb the flux normalization into vent thickness $T_0$. Then

$$
\log(T/T_0) = b^T x - k(R-h) + \log[(1+kR)/(1+kh)] -3\log(R/h).
$$

Use kilometres and natural logs of centimetres. Only the effective ratios are identifiable. In the WGS84 equal-area chart undo the axial stretch, giving displacement $x$ and radius $r$. For Earth continuation multiply only the wind term by $\sqrt{1-(r/r_{max})^2}$ so all bearings agree at the antipode. This is a regional transport law with a geometric continuation. Particle paths on a sphere and independent physical wind or column-height estimates are outside its scope.

## Frozen comparison for directive 268

Use all 37 registered fitting editions at `a3471f13`. Rebuild the existing linked, buffered geographic, quadrant and outer-quarter splits, verify the row IDs against published partitions and fit both models afresh inside each eligible fold. Compare the current default wrapped continuation at its standard budget with the single plume. Keep thin or unsupported training sets and account for unavailable folds. No tuning on these holdouts. This is a development comparison on familiar surveys.

- Fit minima as points, upper limits and intervals as events. Use independent Gaussian penalties on log vent thickness, log height, log settling ratio, each Cartesian wind ratio and log residual scale. Centres are $\log(100), \log(15), \log(0.02), 0, 0, \log(0.8)$ with standard deviations $3,2,2,0.3,0.3,0.7$. Use still-air starts at 2, 20 and 200 km with $hs=0.4$. Keep the best converged penalized likelihood.
- Use a log-normal bed mixture with 95% at the fitted residual scale and 5% at triple scale. Add reported log variance once. Approximate coefficient uncertainty with local linearization and responsibility-weighted curvature, conditional on scatter and the chosen mode. This can miss remote modes and give unreliable tails in unsampled directions.
- Primary endpoint is mean measured negative log predictive density in log cm on geographic holdouts, smaller is better. Also check measured central 50% and 95% coverage, the log scores of minimum exceedances, upper limits and intervals separately, then quadrant and distal transfers. Average rows within eligible folds, folds within eruptions, then eruptions equally. Retain paired differences, counts and failures. Do not pool repeated schemes as independent evidence.
- Give [geological review](../../../docs/ADDING_METHOD.md#visual-and-geological-review-of-isopachs) and prediction equal weight. Inspect every level of both all-site fits at full, intermediate and proximal scales, including the inner contours in context. Record unsupported lobes, maxima, geometry and conflicts. A predictive gain alone cannot justify replacement. No production volumes or changes to signed packets in this comparison.
