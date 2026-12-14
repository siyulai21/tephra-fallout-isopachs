# Which log-thickness patterns can one coherent field reproduce?

The [analytic surveys](../DESIGN.md) challenge several assumptions at once. This supplement isolates a limitation that could persist even with perfect knowledge of the deposit. Give an oracle the entire target on a fixed polar grid. Ask how closely **one coherent regional log field** in the registered model can approach that target, first with any coefficients, then inside a specified high-probability set of the prior. Test the claim that all three continuations have the same angular approximation floor once coefficients may vary freely by radius. Freeze this plan before computing any floor. Do not inspect prospective fitted fields, volumes or accuracy scores.

The target is a finite-grid log error with weights proportional to true deposit volume. It gives little weight to remote trace concentrations that could dominate an unweighted log error. It is a test of shape and scale together. Neither a small nor a large floor implies a particular error in integrated volume. An unconstrained intercept alone can match a single total. Pointwise posterior medians in a mixture need not be realizations of any single component. These bounds do not apply to those medians or to the additional observation process.

## Areas, shapes and coordinates

Use all four analytic shapes, three orientations and all 96 inspected coordinates in the [fixed inputs](../synthetic/inputs.npz). Give the model each geometry exactly as in the fit, including training-derived inner radius, angular variances and local support, with no thickness observation in the optimization. Evaluate natural log centimetres in the same equal-area chart at latitude 47°. Use the [candidate-enabled revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab) for every model. No separate source excess is present in the registered all-site method.

Let $F(r)$ be the fraction of true volume inside $r$, from the analytic gamma mixture. Use the fine grid of 48 radii and 96 azimuths per radius. Also use 24 radii and 48 azimuths as a resolution check. For $n$ radii and $m$ azimuths, take $F(r_i)=(i+1/2)/n$ and bearing $u_j=b+2\pi(j+1/2)/m$ with indices starting at zero. Give each radius weight $1/n$ and distribute it among bearings in proportion to their noiseless true thicknesses $T_{ij}$. These weights sum to one. They approximate an integral against the normalized true fallout volume. The finite-grid bounds provide no certified bounds on that continuum integral.

Use $t_{ij}=\log T_{ij}$ and define the error of a candidate coherent field $g$ by

$$
E(g)^2=\sum_{i,j}w_{ij}(t_{ij}-g_{ij})^2.
$$

Report all finite-grid floors on this RMS scale. Their exponential gives a multiplicative factor attained or exceeded somewhere on the grid when the error is positive. No area fraction, volume error or independent sampling statement follows from this maximum-error implication.

## Nested approximations

Enumerate all four source scales and all 882 mean shapes per scale, including each dilution rule. Use the same mean shape and scale at every radius. The log fields have the form $\mu+B\beta$ where $\mu$ is the transported mean and $B$ the [wrapped residual basis](../../../../src/empirical_isopach/models/wrapped_angular/geometry.py). The scatter and local covariance governing preserved beds do not enter the latent regional field. Include both angular powers. The larger of the two residual amplitudes doubles the radial transition columns and leaves the intercept and supplemental local columns unchanged. Any field at amplitude one is therefore available at amplitude two by halving the corresponding coefficients. Minimizing at amplitude two suffices both with and without the norm constraint.

1. **Independent rings.** For each fixed mean shape allow a separate Fourier polynomial through order eight on each radius. Use an intercept and both sine and cosine at each order. This includes the entire correction basis on each circle while relaxing its radial coupling. Compare with order three on the same rings as a secondary diagnostic. Both continuations' changes from local-direction lie in the order-one ring space. Normalization adds a constant and tapering adds a radial multiple of a dipole. Therefore all three angular-only minima coincide at each of the two orders.
2. **Actual coupled basis.** Minimize over unrestricted real coefficients of the exact model basis. The normalized and original transported means differ by a constant for every scale and shape. Since the basis contains an intercept, both have the same unrestricted support. The tapered basis has the same columns but its mean change need not be realizable at all radii by those columns.
3. **High-prior-probability set.** Restrict $\|\beta\|_2^2\le R^2$ with $R^2$ the 0.999 quantile of a chi-squared distribution with as many degrees of freedom as the full coefficient vector in that component. Include any null columns in this dimension count. Before observing data, the standard Gaussian prior on the coefficients lies in this ball with probability 0.999 within every component. Posterior mass in the ball is unknown. This is a sensitivity to prior scale, with no claim that coefficients outside the ball are impossible or that all vectors inside it are equally plausible.

Compute the coupled floors separately for each continuation. Compute the angular floors with the original means after verifying the order-one identity for both revised means. Require positive prior probability for all 882 shapes at each layout. Keep the best shape indices, source scales, angular powers, coefficient norms and errors by grid and geometry. Break exact ties by the first registered scale, power, then shape index. Minimizers need not be unique or stable across resolutions. Report one result for every grid, shape, layout and continuation. Do not pool orientations as independent observations.

After removing exact zero columns, rescale the remaining columns to unit norm for unrestricted QR projection. Record the conditioning of every projected design. For the constrained problem use the original scaling.

## Norm-constrained calculation

Set $D=\sqrt W B$ and $d=\sqrt W(t-\mu)$. Write the thin singular value decomposition $D=U S V^\mathsf{T}$, $y=U^\mathsf{T}d$ and $c=\|d-Uy\|^2$. For $\lambda>0$, let $z_k=s_k y_k/(s_k^2+\lambda)$. Choose $\lambda$ by bisection with upper endpoint $\max(1,2\|S y\|/R)$ and lower endpoint zero. Perform 70 fixed bisections. Keep the smallest tested feasible upper endpoint. Then $\beta=Vz$ is feasible and gives a primal upper bound, while the minimum of the Lagrangian gives a lower bound for any such multiplier:

$$
c+\sum_k y_k^2\frac{\lambda}{s_k^2+\lambda}-\lambda R^2
\;\le\; \min_{\|\beta\|\le R}\|d-D\beta\|^2
\;\le\; c+\sum_k y_k^2\left(\frac{\lambda}{s_k^2+\lambda}\right)^2 .
$$

The same argument covers an interior optimum by taking $\lambda$ arbitrarily small. Compare the minimum of the lower bounds with the minimum of the upper bounds over every candidate family. Keep the largest component gap and the winning component separately. Clip a negative numerical lower bound to zero. The computation uses ordinary floating point.

## Checks and interpretation

* Require normalized mass weights within $10^{-12}$, inverse radial CDF error below $10^{-10}$ and at least one positive weight at each azimuth. Cross-check the angular mean thickness on each ring against the analytical radial mean to relative tolerance $10^{-8}$.
* Compare each continuation's transported mean difference from baseline with its weighted ring projection through order one. Require maximum absolute projected residual below $10^{-8}$ in weighted log units. Require normalized and original unrestricted coupled minima to agree within $10^{-7}$ RMS. Use the single pulse with its purely dipolar log thickness as an order-three and order-eight zero-error angular control. Require both angular floors below $10^{-8}$ there.
* Require the condition number of every nonzero column-scaled projection below $10^{11}$. Check the winning coupled unrestricted residual with a separate pivoted least-squares solve. Check the winning constrained residual by evaluating the actual model at its coefficients. Require RMS agreement within $10^{-7}$, coefficient norm at most $R(1+10^{-10})$, and model-wide constrained primal and dual minima within $10^{-7}$ RMS. Test the calculation separately on known small linear systems and a ninth harmonic outside the ring basis.
* Require the order-eight angular floor to lie at or below the order-three floor and the full unrestricted floor, and require the unrestricted floor at or below the constrained floor, allowing $10^{-7}$ RMS. The order-three angular space and unrestricted full model are not nested in each other. Show both grids and signed or absolute grid differences for all results. Flag differences above 0.02 log RMS as sensitivity to resolution. Do not discard a grid or choose a preferred model based on this diagnostic.
* Retain every numerical or identity failure and withhold the affected claims. The fits use information unavailable to the reconstruction algorithm. A low floor only establishes representability under this loss. It cannot establish that a reported survey is informative enough to recover such a field.
