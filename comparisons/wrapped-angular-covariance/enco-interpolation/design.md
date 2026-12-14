# Can integrating transport before mixing reduce Enco’s volume uncertainty bounds?

[Whole-disk method](../enco-envelope/design.md) · [Seven moments](../enco-moments/design.md) · [Marginal rearrangement](../enco-rearrangement/design.md)

## Development comparison

In the [prior 32 comparisons](../enco-rearrangement/comparison.csv), SHA-256 0bb517dab43180a6ffa8d19486e4aa5481fdcf493cf9ffea286dd2cd4bd8cf56, refining the spatial mesh reduced the probability ceilings at 100 km³ from 0.513 to 0.203 for planar normalization and from 0.503 to 0.175 for tapered advection. Each limiting ceiling on the finer spatial mesh exceeds 0.17 with at most 0.16% relative bracket width. Further normal-score refinement alone cannot reach the 0.025 criterion for the 97.5th percentile. At one million km³ the normalized lower bound is about 81% of the tapered upper bound. This closer comparison could respond to even modest spatial improvements.

The earlier whole-disk upper calculation permits every point in a broad cell to take its maximum log mean and deviation. Separating the transported mean from the coefficient mixture may avoid charging those simultaneous extrema. Test on the known historical Enco failure. Keep both proposed transport laws, the complete 225,792-component posterior and the [same point likelihood](../enco-pollena/design.md#keep-the-three-posterior-populations-distinct), including the reported minimum at its endpoint. The [frozen edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) has SHA-256 57d3bf731a7a881109fd04a0f81baf782ba8d7a2ff51bbe83cbccb267c7fddac for the Enco input.

Keep the earlier disk meshes at 512 and 2,048 parent cells. Use all grid vertices, including separately labelled zero-radius and antipodal vertices at each bearing. This gives 544 and 2,112 mixture evaluations per shape. On each mesh test two passes. In the first, subdivide each parent cell into four equal parts per coordinate for the transport bounds and each radial interval into 64 subintervals for basis errors. In the second use eight per coordinate and 128 radial subintervals. The angular basis remainder uses the parent interval in each pass. A cell may share vertices across the bearing seam.

Retain every model and mesh. Report complete expectation bounds, all seven moment orders and the two earlier score grids for rearrangement at 100, 10,000, 1,000,000 km³ and the volume of a sphere with the area of Earth. Keep the previous tangent and secant distinction. Compare each component’s best order and rearrangement tangent before aggregating. Report these aggregate upper probabilities alongside both previous calculations, including losses of tightness, numerical discrepancies and CPU cost. A smaller upper bound alone cannot establish a probability ordering. Use the strongest valid aggregate upper and lower probabilities at each threshold to test ordering and the 97.5th percentile criterion. All comparisons concern full conditioned model posteriors. The occurrence lower probabilities and the original-model controls are fixed at the published [32-sector calculation](../enco-moments/lower.csv). No interval evidence, new lower-bound tests or screened subsets enter.

## Moving errors to the vertices by convexity

Fix a shape and coefficient posterior $\beta\sim N(b,C)$. Let $M(x)$ be the transported log mean and $w(x)$ the basis at position $x$. Write $dD$ for equal-area measure in km² times $10^{-5}$, and $V=\int\exp(M+w^\top\beta)\,dD$ for whole volume. For each $p\ge1$, Minkowski gives

$$
\|V\|_p\le\int e^{M(x)}F_p(w(x))\,dD,\qquad
F_p(v)=\|\exp(v^\top\beta)\|_p=\exp(v^\top b+p v^\top C v/2).
$$

The function is convex. For a fixed probability $q$ a second convex function is

$$
J_q(v)=\sup_{0\le R\le1,\ E[R]=q} E[R\exp(v^\top\beta)]
=\exp(v^\top b+s^2/2)\Phi(s+\Phi^{-1}(q)),\qquad s^2=v^\top C v.
$$

Convexity follows from the supremum of convex functions on a common probability space. The equality follows from Gaussian rearrangement, with the deterministic case $s=0$ given by the constant weight $R=q$. Use the endpoint limits for $q=0,1$. For the event $\{V>T\}$ of probability $q>0$ this gives $qT<\int e^{M(x)}J_q(w(x))\,dD$. The upper functions are increasing in the log mean and standard deviation.

Let $\lambda_k(x)$ be nonnegative bilinear interpolation weights in radius and bearing in each parent cell, summing to one. Use the continuous angular coordinate in the cell crossing the seam. For vertex rows $w_k$ write

$$
w(x)=\sum_k\lambda_k(x)w_k+\epsilon(x).
$$

Obtain componentwise lower and upper bounds $a_k\le\epsilon(x)\le b_k$ for every vertex and every point in an incident cell. For either convex function $F$,

$$
F(w(x))\le\sum_k\lambda_k(x)F(w_k+\epsilon(x))
\le\sum_k\lambda_k(x)\sup_{a_k\le e\le b_k}F(w_k+e).
$$

The common error at a point is added to all the vertices first. Apply the previous mean and covariance allowances with centre $w_k+(a_k+b_k)/2$ and radius $(b_k-a_k)/2$. The covariance is a positive contraction under Gaussian conditioning.

## A signed interpolation remainder for the basis

Every coordinate is a product $f(r)g(\theta)$ with $g=1$, $\cos(j\theta)$ or $\sin(j\theta)$. Each radial amplitude is nonnegative. In particular, the local contrast uses the difference of like powers of $r/\sqrt{r^2+3^2}$ and $r/\sqrt{r^2+s_0^2}$ times nonnegative factors for core scale $s_0\ge3$ km. This difference is zero at scale 3 km. Write $L_r,L_\theta$ for linear interpolation on the parent radial and angular intervals. Then

$$
fg-(L_rf)(L_\theta g)=g(f-L_rf)+(L_rf)(g-L_\theta g).
$$

On short radial subintervals $I$, use the [pointwise basis enclosures](../enco-envelope/design.md) at zero bearing for the cosine amplitude to bound $f$ by $[F_I^-,F_I^+]$. The corresponding sine has the same amplitude. Since $L_rf$ is affine, the radial error is between

$$
\min_I(F_I^--\max_{\partial I}L_rf)
\quad\text{and}\quad
\max_I(F_I^+-\min_{\partial I}L_rf).
$$

Let $[G^-,G^+]$ enclose the angular factor on an interval of width $h$, including interior extrema. Use the second-derivative interpolation remainder and $g''=-j^2g$ to obtain

$$
g(\theta)-L_\theta g(\theta)\in \tfrac18 j^2h^2[\min(0,G^-),\max(0,G^+)] .
$$

Use $j=0$ for the constant term. Multiply intervals in the decomposition, taking the union hull over all cells incident on each vertex. Retain the constant intercept exactly. Test all coordinates, including zero or positive local support, interior trigonometric extrema, both sides of the seam, continuation boundary, vent and antipodal taper. Retain signed error intervals even where the linear interpolant has a known bias.

## Geometry-only integral weights

On each fine geometric cell $I$ the [transport calculation](../enco-envelope/design.md) encloses $M(x)\le K_I$. Set

$$
W_k=\sum_{\text{cells incident on }k}\sum_{I\subset\text{cell}}
e^{K_I}\int_I\lambda_k(x)\,dD .
$$

These positive weights are shared across all covariance settings at one scale and shape. They enter the earlier norm or rearrangement calculation in place of cell masses times exponentiated transport. For $u\le r\le v$ in a fine cell, radius and angle are independent under normalized area. The bearing mean is its midpoint and

$$
E[r]=\frac{2(v^3-u^3)}{3(v^2-u^2)}
=u+(v-u)\frac{u+2v}{3(u+v)}.
$$

Hence the integral of each bilinear coefficient is its value at these mean coordinates times cell area, including the cm-to-km conversion. Aggregate positive terms in log units. When forming the vertex weights, raise subcell log masses more than 700 below the maximum within a parent cell and shape to that maximum minus 700. This increases the integral envelope. The subsequent score brackets refer to this enlarged set of vertex weights. Apply the same distinct rounding rules as in the previous comparison to the Gaussian moment table built from these weights, including the zero lower allowances for underflowing entries. Report the unresolved secant count. Lower secant endpoints apply only to the implicit bounding equation.

## Controls

* Verify partition of unity and sums of the four vertex contributions on each annulus. Check a manufactured bilinear basis and a perturbed version by separate positive quadrature of $F_p,J_q$, including singular and deterministic coefficients. Require the vertex enclosure for each control. Use $q=.001,.025,.5,.99,1$ and the seven earlier orders, with two independent resolutions in the positive quadrature.
* Verify the production basis by direct evaluation at independent interior and boundary points of the registered geometric cells. Include all prior core scales and angular powers, zero and full local support, the central and antipodal transitions, all transport dilutions and trigonometric extrema. Check that both radial subinterval passes enclose the observed signed interpolation error.
* For each isotropic shared-amplitude kernel in the earlier analytic test, the basis is constant. Compare all seven vertex moment bounds and Gaussian tangent results with the corresponding direct sum of the fine transport cells. Verify their inequalities against the exact volume.
* For a reduced wrapped prior, compare with positive numerical quadrature of actual production means and variances across the disk. Require the expected diameter, positive weights, cumulative area and each seven-order comparison. Check that refinement of geometric subcells at a fixed parent mesh cannot increase any exact transport integral upper bound or enlarge signed vertex error boxes, aside from numerical rounding. A final upper bound may still change in either direction when centres and radii change. Keep every such case.
* Use $10^{-8}$ in log units or absolute basis units for comparisons. Investigate larger discrepancies before interpretation. These enclosures concern the mathematical model before binary64 rounding. They supply no geological calibration and make no change to a fitted case.
