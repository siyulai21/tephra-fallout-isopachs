# Numerical sensitivity of the unrestricted floor

The [registered projections](PLAN.md) use a QR factorization of unit-length columns. During the run we saw a coarse-grid condition number near $3.6\times10^{10}$ on the single pulse, below the $10^{11}$ guard but close enough to warrant a check. This follow-up uses no fitted posterior. Preserve every primary result and flag. Compare two evaluations of the same mathematical basis with the transported means, weights and log target held fixed. The check covers all 24 grids, with priority given to any failure and to grids with the largest registered condition numbers.

## Separate the radial columns first

For a given angular harmonic, the same radial block multiplies cosine and sine. At order zero this block contains the intercept and seven radial transitions. Orders one through eight each contain seven transitions, plus one local directional column at orders one through three if active. The three extra radial columns vanish at the smallest source scale. Exclude only exact zeros. Retain their positions when comparing the original coefficient bases.

Evaluate these blocks at the nominal saved radii, with 48 and 80 decimal digits in separate calculations. Use the numerical values of the training-derived inner radius and support, radial bands, source scale, Earth diameter and angular spectrum in the registered model as fixed binary64 inputs. In each decimal calculation use modified Gram–Schmidt with a second orthogonalization pass on each radial block, before applying the angular functions or the target weights. No singular directions are deliberately truncated. Record the worst absolute entry of the orthogonality residual and of the reconstruction residual divided by the largest original absolute entry of its column. Require both below $10^{-25}$ within each calculation and maximum absolute difference of orthonormal entries below $10^{-18}$ across precisions. Treat any lost rank or failed orthogonalization as a failed check.

Lift the 80-digit orthonormal radial blocks using ordinary binary64 sines and cosines of the nominal angles. Apply the original weights and project with a second column-scaled QR. The block transformations preserve the span in exact arithmetic. Test the lifted design for full rank with a pivoted least-squares solve at the winning mean for each scale, power, mode and grid. Flag a condition number at least $10^8$ after preconditioning or a difference above $10^{-7}$ log RMS between the two new solvers. Also lift the **untransformed** radial columns. Compare this matrix with the model evaluation on Cartesian points and flag a relative Frobenius discrepancy above $10^{-11}$ after weighting.

## Bound changes in the minima

For each of the 882 mean shapes at every scale, power, mode and grid, let $d=\sqrt W(t-\mu)$ and let $P_0,P_1$ project onto the original and preconditioned weighted designs. Use the saved primary RMS $s$ and re-evaluate both residual vectors $v_i=d-P_i d$. Set

$$
\delta=\lVert v_0-v_1\rVert_2+
\left|\lVert v_0\rVert_2-s\right|.
$$

The reverse triangle inequality places the second RMS in $[\max(0,s-\delta),s+\delta]$. Evaluate the vector difference directly. Report the largest replay discrepancy and displacement, both minima and both indices at each design. Minimize the lower and upper endpoints separately over all shapes and designs within each grid and mode. This gives a sensitivity interval for the minimum even if the optimizer changes. Check containment within $10^{-10}$ log RMS. Flag a replay discrepancy above $10^{-10}$ and a change in any design minimum or global minimum above $10^{-7}$. Compare the largest distance to either global endpoint with $10^{-7}$ and the primary resolution sensitivity threshold of $0.02$. Report changes in resolution flags.

For the prior ball use $B_0$ and $B_1$ **before** the change of basis. For any common $\lVert\beta\rVert_2\le R$ the change in RMS due to the two matrix evaluations is bounded by

$$
R\lVert \sqrt W(B_1-B_0)\rVert_F.
$$

The same bound holds for the difference of the two constrained minimum errors by comparing their objectives at either minimizer. Take the largest bound across designs and flag any value above $10^{-7}$ log RMS. Applying an unchanged coefficient ball after radial orthogonalization would change the model.

The comparison probes radius reconstruction, basis cancellation and numerical projection. Its inequalities hold in exact arithmetic for the stated matrices. Decimal convergence and binary64 residual checks do not certify floating-point roundoff. No result here bounds a continuum approximation error, a reconstruction error from observations, or the volume of a real eruption.
