# Numerical test of contour area and overlap

This test follows a resolution warning in the [fixed prospective design](../DESIGN.md). The original grids can give different overlap scores for equal clockwise and anticlockwise rotations. The scores against fitted models remain fixed. This additional study uses only analytic fields and defines an integration test for future work. The rule, thresholds and separate transfer cases below precede the alternative-grid calculations.

## Primary comparison

Estimate contour area and the intersection over union (IoU) with the same contour rotated by +11.25° and −11.25°, half a bearing step of the transport model. The exact overlaps for the two rotations are equal. Compare each estimate with its dense or analytic reference. Also estimate total volume and the integral of unit area over the full WGS84 authalic disk.

The development shapes are the original single, fork, secondary and diffuse fields at 0.5, 1, 8 and 32 cm. Use the independent, linearly interpolated reference with 1,536 logarithmically spaced radial cells and 1,536 bearings. Check it against 768 of each. Retain the analytic totals. For each integration rule use sixteen orientations, drawn uniformly from the full circle by NumPy PCG64 with seed 716111. For orientation index $j$ starting at zero, average each statistic across two distinct grids with seeds $620003+2j$ and $620004+2j$. Use identical orientations and seeds across all rules and fields. Test 2,048 and 8,192 points per grid separately.

## Integration rules

Let $D$ be twice the authalic Earth radius in km. With $n$ points and unit square coordinates $(u,v)$, use bearing $2\pi v$, radius $F^{-1}(u)$, and area weight $2\pi r/[n F'(r)]$. Compare the Cartesian product of two point designs and five distributions of radius.

1. Draw a scrambled two-dimensional SciPy Sobol net using the stated seed.
2. Shift a rank-one lattice using two uniform PCG64 variates $a,b$ from the stated seed. For $i=0,\ldots,n-1$, set $u_i=(i+a)/n$ and $v_i=(gi/n+b)\bmod 1$. Take $g$ as the nearest odd integer to $n(\sqrt5-1)/2$.

| Radius | Distribution function $F(r)$ |
|---|---|
| Log 8 | $\log(1+r/8)/\log(1+D/8)$ |
| Log 64 | $\log(1+r/64)/\log(1+D/64)$ |
| Rational | $[r/(r+128)]/[D/(D+128)]$ |
| Mixture | Half log 8 plus half rational, by distribution function |
| Power | $(r/D)^{1/4}$ |

Log 8 with Sobol is the baseline geometry. Use full floating precision for every rule. The registered prospective grids round positions and weights to eight decimal places. The new integration tests use different scrambles.

## Selection and transfer

At each budget, minimize root mean squared error in the two-grid mean IoU. Give each shape, orientation, contour level and rotation sign equal weight. Report root mean squared relative errors in area and total volume, and the largest absolute relative error in Earth area across individual grids. Require the Earth-area error to be at most 1% and development volume error to be no more than the larger of 1% and twice baseline. Keep the baseline unless an eligible alternative improves IoU error by at least 10%. Record the development selection before computing transfer scores.

Test the selected design and the baseline on a separate family of offset circular Gaussian deposits with thickness $100\exp[-d^2/(2s^2)]$ cm at distance $d$ in km from a centre offset $6s$ from the vent. Use $s=2,20,200$ km. These compact, intermediate and broad fields have known disk areas and circular-lens intersections. Rotation by either sign displaces the centre by $12s\sin(\pi/32)$. The mass outside the Earth disk is negligible at this precision. Retain the same levels, orientations, scrambles, estimands and budgets. Evaluate the transfer cases only after the development choice.

Recommend a change for general use only if the selected alternative also improves transfer IoU error by at least 10% with equal weight on the three scales. At each individual scale require IoU error no more than 10% above the baseline, and volume error no more than the larger of 2% and 110% of the baseline. Preserve failures. Each condition is a practical numerical threshold. These experiments do not estimate the frequency of any real deposit shape, nor the uncertainty of a fitted eruption volume.
