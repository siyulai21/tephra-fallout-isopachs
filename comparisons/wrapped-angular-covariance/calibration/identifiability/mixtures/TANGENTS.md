# A second arithmetic and dual check of continuous thinning

This is a **post hoc computational audit**. The [first calculation](PLAN.md) has already reported 232 feasible conditions, including seven whose generating volumes lie above the attainable range, and 56 exclusions. These results motivated a check of the supporting certificates. Freeze this plan before applying the alternative arithmetic to any case. Keep the earlier calculation unchanged. No fitted fields or prospective outcomes enter this work.

The declared inputs are the decimal annular means, radii, relative tolerances and support restrictions. The audit tests whether the reported extrema and exclusions follow from those inputs. It cannot validate the shape assumption or establish the availability of such complete rings in field surveys.

## Fixed inputs and claims

Use the following files in this directory. Verify SHA-256 before reading records. Derive the full 288-case roster from the four shapes, three seeds, two ring counts, three tolerances and four longest scales. Recover the first six or all eight ring inputs from the ring CSV and check their identities against the archived values. Require unique keys and preserve every case.

| File | SHA-256 |
|---|---|
| [Initial design](PLAN.md) | 6dd5359b48c68879236f2d6abff609bb6ba801c01e88c4d99bb6e8565ac8204d |
| [Primal and dual witnesses](certificates.zip) | 1b1c70a0dd8a9441022ff6598ba110a1b427fcf19df644796781d8b3f95df72c |
| [Ring inputs](rings.csv) | 54e36716a46b7dcaaebb8cd017c964ad49c9bb5f2cd47916479b0ad8738f2007 |
| [Reported bounds](conditions.csv) | 5708245c74a5d1a6bf566e8f7f1b6f7427e1f7850dbdfe5fbcf18ca727c06a00 |

Use only the **final** witness for each completed objective, or the final separating witness for an exclusion. Earlier unsuccessful LP proposals and nesting remain in the first audit. Do not rerun the optimizer, replace selected coefficients, trim atoms, widen observations or change a claim after inspecting this check. Reimplement from the formulas using the Python standard library only. Do not import the earlier arithmetic, verification, solver or reporting code.

## Integer bounds for elementary terms

Read every decimal and rational witness string exactly as a fraction. Use the same exact $D=12742.014361836948$ km. Perform all subsequent operations with rational numbers and integers, without a decimal or binary floating-point exponential. Enclose $\pi$ by

$$
\pi=16\arctan(1/5)-4\arctan(1/239).
$$

This follows by the tangent addition formulas, with $4\arctan(1/5)-\arctan(1/239)$ in the first quadrant and tangent one. Use the alternating arctangent sums ending at terms 74 and 75 for $1/5$, 22 and 23 for $1/239$, with the first term indexed zero. Enclose the result outward on a grid with denominator $P=2^{320}$.

For any needed $x\ge0$, halve until $y=x/2^k\le1/2$. Enclose $e^{-y}$ by the alternating sums $\sum_{i=0}^j(-y)^i/i!$ with $j=67$ below and $j=66$ above. To bound each positive term use $y=a/b$, start at integer endpoints $P,P$ and update

$$
l_i=\lfloor l_{i-1} a/(ib)\rfloor,\qquad
h_i=\lceil h_{i-1} a/(ib)\rceil .
$$

Use the lower or upper endpoints according to the sign of the term. Intersect with $[0,1]$. Square both nonnegative endpoints $k$ times, rounding outward to the same dyadic grid after every step. A zero lower endpoint is permitted for extremely small exponentials. Evaluate rational linear combinations of the resulting intervals with sign-aware bounds.

## A different proof on the complete support

Reuse only the [dual implications](PLAN.md#certifying-a-continuum-of-rates) of the original design. Here $H(\beta)=\sum_j c_j e^{-r_j\beta}$, $F(\beta)=C\int_0^D r e^{-r\beta}dr$ and $C=2\pi\,10^{-5}$. To certify a lower bound on $V$, prove $F-H\ge0$. For an upper bound prove $H-F\ge0$. For exclusion prove $-\sum_j c_j e^{-(r_j-r_1)\beta}\ge0$ and require the exact dual lower objective to be strictly positive.

Every slack in these tests is a signed sum of convex functions. For a rate segment $[a,b]$ with midpoint $m$, replace each positive term by its tangent at $m$, and each negative term by its endpoint chord. The tangent lies below a convex function, and the chord lies below a concave function. Their sum is affine. Two nonnegative endpoint lower bounds suffice on the entire segment. For the derivative of the volume kernel use $-F'(\beta)=C\int_0^D r^2e^{-r\beta}dr$, where, for $x=D\beta$,

$$
\int_0^D r^2e^{-r\beta}\,dr
=\frac{2-(2+2x+x^2)e^{-x}}{\beta^3}\quad(\beta>0),
\qquad \int_0^D r^2\,dr=D^3/3.
$$

At rate zero use $F(0)=CD^2/2$. These functions are nonnegative. This check uses no second-derivative or original segment bounds.

Start each final witness at the entire closed support. Bisect every segment whose affine bounds have not proved the inequality. Stop at depth 80 or 100,000 tested segments per witness. Record any proved strictly negative endpoint or unresolved segment with its position and reason. Retain a digest of the accepted leaf intervals, their count, the maximum depth and the smallest verified lower slack. Require the leaves to cover the entire support without gaps or overlaps.

## What counts as confirmation

* For every reported feasible pair verify both final finite measures, nonnegative masses, exact support and the ring inequalities. Verify their enclosed volumes against the stored inward limits. Check the outward limits using the exact signed dual objective and the complete-support test above. Enclose the reported ratio and check the generating total classification by direct rational inequalities, including convex interpolation between admissible examples. Retain each side separately. For an excluded row check its positive separating margin and complete support. Require the same $10^{-4}$ relative or absolute numerical precision rule for each reported extremum.
* Before those checks use known rational bounds on $\pi$, $e^{-1}$ and $e^{-1/2}$, the exact uniform case and the derivative integral. Check very small and very large arguments, the two tangent and chord directions, a strictly positive slack needing subdivision and a function nonnegative at both endpoints but negative inside. Include a manufactured feasible and incompatible problem, incomplete coverage, negative or out-of-support atoms, altered objective and an exhausted subdivision budget.
* Publish the complete ledger, code and input digests, recorded effort and reproducible commands. A failed numerical enclosure is inconclusive unless a contradiction is proved. Preserve failures and withhold a confirmation whenever not established. The second implementation shares the measurement definitions and underlying dual argument with the original study. The code has no formal correctness guarantee.
