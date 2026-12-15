# Area within a polar isopach

Two calculations can agree because both miss a small patch. On an equal-area polar map with a **fixed interpolant**, the [stand-alone calculation](../../benchmarks/polar_area.py) bounds occupied area directly. It also handles a contour that encloses no positive area and a region tied exactly at the threshold.

~~~sh
python -IS benchmarks/polar_area.py
~~~

In this artificial example, both grids give zero if we test only four Gauss–Legendre bearings in each angular interval. At unit scale, direct integration gives areas near 0.00620 and 0.01240 square units. Expanding all radii twentyfold gives 2.48034 and 4.96069. The relative change is 100% in both experiments. A rule accepting either an absolute difference of at most 1 or a relative difference of at most 5% accepts only the smaller example.

This tests the area of a specified surface. A real deposit can differ from both grids. Neither these bounds nor a grid comparison establish the physical footprint, agreement of [filled contours](paired-isopachs.md), error at [other thicknesses](footprint-error.md), or the volume under a continuous field. The check has no field inputs and sets no acceptance standard.

## Use the right threshold

From a Python process with the repository on its import path, try a field that rises from 0 to 1 in log base 10, or from 1 to 10 cm of physical thickness.

~~~python
from fractions import Fraction
from benchmarks import polar_area as polar

radii = [0, 1]
heights = [[0, 0, 0], [1, 1, 1]]
area = polar.area_at_thickness(radii, heights, 3, bits=60)
lower, upper = polar.area_bounds(area)
assert area.positive and area.plateau == 0
assert Fraction("2.42") < lower <= upper < Fraction("2.43")
~~~

Here the answer is $\pi (1-\log_{10}(3)^2)$. Use material values consistently. Doubling the thickness adds $\log_{10}2$ on this grid.

- `area_over_pi(radii, rows, level)` uses the given level **in the coordinates of the rows**, including the exact binary value of a precomputed floating-point logarithm. It returns lower and upper bounds on area divided by $\pi$ and the exact contribution from equality, `plateau`, in the same units. The superlevel set includes the plateau. Single points and curves contribute zero.
- `area_at_thickness(radii, rows, thickness)` expects **log base 10** knots and a **positive unlogged** thickness in the corresponding units. It bounds the mathematical logarithm too. On a constant grid, rounding a threshold to the grid height can change the entire area or just the tied part.
- `area_bounds(area)` multiplies by an enclosure for $\pi$. If the radius is in kilometres this gives square kilometres. Keep the rational bounds for decisions. Converting to a float can erase a positive area.
- `absolute_gap(fine, coarse, limit=1)` compares the area difference in **squared radius units**. `relative_gap(fine, coarse)` uses the fine area as denominator and the exact fraction $1/20$ by default. The answers are `within` for a proved inclusive pass, `exceeds` for a proved strict failure, and `unresolved` otherwise. The relative gap is `undefined` for zero fine area. Always retain presence on both grids. An absent patch and a small positive one can pass an absolute test.

Supply finite Python floats, integers or `Fraction` values. Convert an array to ordinary nested sequences first. The value of `0.05` in binary64 exceeds $1/20$ by about $2.78\times10^{-18}$. Pass `Fraction(1, 20)` for an exact 5% tolerance. A decimal string can be read with `Fraction("0.05")`. Do the same for decimal thresholds if their written value is intended.

## Grid and integral

The radial knots start at zero and increase strictly. Each row has the same positive number $n$ of uniformly spaced bearings around a circle. Do not repeat the first bearing. The central row is a single value repeated $n$ times. Join the last bearing to the first. Interpolate linearly in radius and angle within each cell. For other coordinates, projections, masks, nonuniform angular spacing or interpolation in a different variable, derive the corresponding area element and field before drawing any comparison.

Subtract a supplied level from the four corners. The two radial edges are linear. Cut the radial interval at either edge's internal sign change. In each open strip, both edges have fixed signs. A zero edge stays in the comparison.

- If both edges are nonnegative, count the whole strip. Add a tie only for a constant cell at the level. A nonconstant bilinear polynomial has no level set of positive area. At each radius the angular function has at most one root unless it vanishes identically there, which can occur at most at a single radius.
- If both edges are nonpositive and at least one is strictly negative inside the strip, the area is zero.
- Otherwise write the two edge values as $f$ and $-g$ with $f,g\ge0$. Angular interpolation gives fraction $f/(f+g)$ occupied. This construction also covers a saddle where both angular and radial edges change sign.

Let the radial endpoints be $R,S$, let $D=S-R$, and write $r=R+Dx$ for $0\le x\le1$. Set $P(x)=r f(x)$ and $f(x)+g(x)=a+\delta x$ with $b=a+\delta$. Since the area element is $r\,dr\,d\theta$, the strip contributes to area divided by $\pi$ the amount

$$
\frac{2D}{n}\int_0^1\frac{P(x)}{a+\delta x}\,dx.
$$

If $a$ or $b$ vanishes, cancel the common linear factor in the angular fraction. A constant denominator gives a polynomial integral. Otherwise write $P(x)=(ux+v)(a+\delta x)+w\delta$. The integral is exactly

$$
u/2+v+w\log(b/a),
$$

where the logarithm is natural. This division can lose almost all significant digits in floating point when $a$ and $b$ are close. Here all terms except the logarithm use rational arithmetic.

## What the enclosure guarantees

For target `bits` $=p\ge1$, the bounds $L,U$ on **area divided by $\pi$** satisfy $0\le U-L\le 2^{-p}L$. An exact zero is returned for zero area. A positive answer always has a positive lower bound.

1. For $x\ge1$ factor $x=2^k q$ with $1\le q<2$. Bound $\log q$ and $\log 2$ by the positive series for $2\operatorname{atanh}(z)$ at $z=(q-1)/(q+1)$ and $1/3$. Invert smaller arguments. Compute all positive products and divisions with integer floors and ceilings at a common binary scale. For $m$ terms the omitted tail is at most $2z^{2m+1}/((2m+1)(1-z^2))$. At $m=\lceil b/3\rceil$ this is below one unit of $2^{-b}$. Increase working precision until the combined width, including the multiplier $k$, meets the requested tolerance.
2. In a mixed strip $J=\int_0^1 P(x)\,dx/\max(a,b)$ is a positive lower bound on the integral. When $w\ne0$ ask for log width at most $J\,2^{-p-4}/|w|$. Clamp to the independent lower bound and the whole strip above. This controls the error of the final integral even after cancellation.
3. Where needed round each positive strip outwards at a step at most $2^{-p-5}$ times its lower endpoint. This adds at most two steps of width. The lower endpoint loses at most one step. Thus each interval meets the stated relative target even after rounding. Adding nonnegative intervals preserves that guarantee. The code also checks it on the sum. Exact rational denominators can still become large.
4. For a rational physical threshold $t>0$, an exact rational $\log_{10}t=c/d$ in lowest terms would give $t^d=10^c$. Prime exponents force $d=1$. Handle integer powers of ten exactly. Otherwise a rational plateau cannot tie. Bracket the true threshold by a quotient of logarithm intervals. Evaluate both levels, using the higher level for the lower area bound. Double the working precision until the **area** width test passes. The default is one attempt plus six refinements. Insufficient separation raises `ArithmeticError`. For example, try a flat zero grid with $t=1+2^{-120}$ as a rational and `refinements=0`, then allow another refinement. A failed calculation must stay unresolved.
5. Multiply by $\pi$ only for dimensional quantities. The identity $\pi=16\arctan(1/5)-4\arctan(1/239)$ and adjacent partial sums of the alternating series bound this constant. The absolute error budget for the width of the constant alone is $2^{-b}$ with `pi_bits` $=b$. Each series stops at a difference of at most $2^{-b-5}$. Total area uncertainty also includes the width of the normalized area.

## A patch between the sampled bearings

The demonstration places a single angular peak of height 1 at radius 2 across the angular seam. Along its bearing the height rises linearly from zero at the centre and falls linearly to zero at radius 4. It vanishes at every other bearing knot. The eight-bearing grid has radial step 1. Taking every second knot in each direction preserves the radial profile and doubles the angular width of the peak.

At height $q$ on the peak bearing and threshold $0<t<1$, the occupied fraction of **each** adjacent angular interval is zero for $0\le q\le t$ and $1-t/q$ for $q>t$. The two radii with height $q$ are $2q$ and $4-2q$. Summing their radial weights and using $n$ bearings gives

$$
\frac{A}{\pi}=\frac{32}{n}\int_t^1(1-t/q)\,dq
=\frac{32}{n}(1-t+t\log t).
$$

At $t=31/32$ the occupied fraction never exceeds $1/32$. The nearest of the four Gauss–Legendre nodes lies more than $1/32$ from either end. Both sampled estimates are zero even though $A$ doubles from the fine to the coarse grid. An independent check uses $e=1-t$ and the series $\sum_{j=2}^{\infty}e^j/(j(j-1))$ with an upper geometric tail.

## A comparison that can remain unresolved

The [tests](../../tests/test_polar_area.py) include an exact 5% equality. On 40 coarse bearings place 19 separated triangular peaks and leave two extra zero intervals. Insert every angular midpoint on an 80-bearing grid. Use linear interpolation except in the two zero intervals, where the middle rises to a unit peak. Use the same radial tent on both grids with radii doubled from the preceding example. It peaks at 4 and vanishes at 8. The two extra peaks each contribute half of one original peak. The coarse to fine ratio is exactly $19/20$. This geometric proof settles the inclusive comparison. At threshold $1/2$, the fine area divided by $\pi$ is $32(1-\log 2)$ and the coarse one is $19/20$ of this value. Separate rational enclosures straddle equality regardless of precision.

When assessing a new map, retain the input identity, projection and actual coordinate arrays, units, interpolation and threshold convention, absolute and relative bounds, both presence results and any unresolved comparison. Compare the sampled area with its own interpolant before interpreting a difference between grids. To test whether refinement helps, choose new points on an independently specified generating field. Merely inserting interpolated knots preserves the original surface. A separate test should check whether footprints move when scalar areas agree.
