# Identical thickness–area curves can hide displaced fallout

**Both footprints in the figure cover a quarter of the disk. Their intersection occupies just 1.55% of their union.** Refine the grid by bisecting the radial and angular intervals, retain every old value, and require both fields to thin strictly along every ray. Even exact agreement of areas at *all* thicknesses permits arbitrarily small overlap here.

![The coarse grid puts most of the 4-unit footprint between 0 and 120 degrees. The finer grid places most of it at 120 to 180 and 300 to 360 degrees. Narrow strips around the old boundaries remain in common. Below each map the radial extent is plotted against bearing.](nested-isopachs.png)

[Exact calculation](../../benchmarks/nested_isopachs.py) · [Tests on explicit grids](../../tests/test_nested_isopachs.py) · [Polar area integration](polar-area.md) · [Keeping both labels at each location](paired-isopachs.md)

~~~sh
python -IS benchmarks/nested_isopachs.py
~~~

The mathematical check needs only standard Python and no survey files. The text handover omits the illustration. With an installed checkout, use `python -m benchmarks.draw_nested_isopachs fresh.png` for the [plot](../../benchmarks/draw_nested_isopachs.py). Its radii follow the formulas below. Line widths and finite rendering resolution affect what is visible.

## What to measure on a real reconstruction

1. Specify a common spatial domain, mask, threshold, height transform, equality convention and area measure. Keep the original fits and map editions. A change in grid resolution and a change in integration accuracy are separate tests.
2. Integrate each area and the **common** area at every level of interest. Report the union, intersection, each one-sided difference and their locations relative to the sites. Use their ratio $L=|A\cap B|/|A\cup B|$ for intersection over union (IoU). Leave the score undefined if both sets are empty.
3. Compare whole fields too. Two reconstructions with the same superlevel areas have the same distribution of heights, hence the same integral of any common integrable function of height. This includes total volume in physical units. A map can still put the deposit in the wrong sector.

These artificial bilinear surfaces test what the measurements logically imply. The construction does not establish that a fitted field has such an error. If both grids merely evaluate **one unchanged interpolant** with its true midpoint values, bilinear interpolation reproduces it exactly. Here the new samples can convey previously unresolved structure. Agreement on the retained nodes leaves those values free.

## A fixed grid and a fixed area

Use polar area on a unit disk, normalized by $\pi$. The radial and angular probability elements are $2r\,dr$ and $d\theta/(2\pi)$. Bearings begin at zero and wrap. Interpolate the angular values $g$ linearly, including the seam.

| Bearing | 0° | 60° | 120° | 180° | 240° | 300° |
|---|---:|---:|---:|---:|---:|---:|
| Coarse, including interpolated midpoints | 0 | 0 | 0 | −1/2 | −1 | −1/2 |
| Fine | 0 | −1 | 0 | 0 | −1 | 0 |

Only 0°, 120° and 240° were sampled on the coarse grid. At fixed radius each angular profile spends a third of the circle at zero. On the remaining two thirds each is uniformly distributed between −1 and 0. The **smaller** of the two functions has a uniform distribution between −1 and 0 over the whole circle. One triangle replaces the flat arc of the coarse function. On the two remaining arcs the minimum is the coarse ramp.

For $d>0$ and $0<c\le1$, take

$$
H(r,\theta)=4+dc+r[g(\theta)-d].
$$

The coarse radii are 0 and 1. The new row at $1/2$ samples the same radial lines using the finer angular profile. Both interpolants are bilinear in their own cells, with the same constant centre. For these examples use small $d$, so heights stay positive. Each radial slope is strictly negative. The two spatial distributions are identical even within every ring. No height has positive area at exact equality.

At level 4 the radius is $dc/(d-g)$. Average its square over bearing, using $\int_0^1 d^2/(d+u)^2\,du=d/(1+d)$. The two fractions $p$, their intersection $I$, and IoU are

$$
p=\frac{c^2(1+3d)}{3(1+d)},\qquad
I=\frac{c^2d}{1+d},\qquad
L=\frac{I}{2p-I}=\frac{3d}{2+3d}.
$$

| $c$ | $d$ | Each area fraction | Intersection fraction | IoU |
|---:|---:|---:|---:|---:|
| 6/7 | 1/95 | 1/4 | 3/392 | 3/193 |
| 45/52 | 1/1349 | 1/4 | 3/5408 | 3/2701 |

For any fixed $0<p\le1/3$, choose $c^2=3p(1+d)/(1+3d)$ as $d$ decreases to zero. Neither area shrinks and $L$ tends to zero. The level approaches the maximum in relative range. The radial slopes stay negative without any uniform lower bound on their absolute size. Reflect the heights about 4 to interchange occupied and unoccupied regions. This yields examples for $p\ge 2/3$ with the same constraint on grid size, now increasing along rays.

**Why angular verification is exact.** Each nonconstant linear edge contributes constant density between its two endpoints. Compare the jumps in this density at every endpoint and the point masses contributed by flat pieces. The calculation uses fractions. For the map pair each fine half-edge shares an endpoint with the coarse profile. Its lower envelope is affine there. The average squared radius on a ramp from $a$ to $b$ is $(dc)^2/[(d-a)(d-b)]$, including the limit $a=b$. This checks the table by direct integration over all six pieces. On arbitrary grids the minimum of bilinear interpolants need not equal the interpolant of their knotwise minima.

## What is sharp for any occupied fraction?

At a threshold strictly between the minimum and maximum, for $0<p<1$ on the same disk, **over all finite meshes** allowing midpoint refinement,

$$
\inf L=\max(0,2p-1),\qquad \max L=1 .
$$

There is no radial monotonicity requirement in this general statement. Use either consistent convention for equality. The lower limit follows from inclusion and exclusion. If $J$ is the fraction outside both footprints, $I-J=2p-1$, and $L$ increases with $I$. Identical fields attain 1.

For each particular pair, $I$ and $J$ are strictly positive at an interior threshold. Continuous fields with equal height distributions have the same extrema. Bilinear interpolation puts the coarse extrema at knots retained in the fine array. A neighborhood of the common maximum is above threshold in both. A neighborhood of the minimum is below in both. So the lower limit is an **infimum**. The following examples approach it with the threshold separated from both extrema.

### Construct two angular profiles with little common sign

Write $U_v$ for the uniform law between zero and a nonzero signed value $v$. Make excursions $0\to v\to0$, inserting a midpoint $w$ of opposite sign on each edge. Before insertion the law on either edge is $U_v$. The refined law is a half mixture of $U_w$ and the uniform law between $v$ and $w$. Splitting the latter at zero gives the change

$$
\frac{\kappa(v,w)}2(U_w-U_v),\qquad
\kappa(v,w)=\frac{|v|+2|w|}{|v|+|w|}.
$$

Take an even $n\ge2$, integer $q\ge2$, $v_j=(-1)^{j-1}q^{j-n}$ for $j=1,\ldots,n$, $v_{n+1}=v_1$ and $Q=q^{n-1}$. On both edges of each excursion to $v_j$ use midpoint $v_{j+1}$. Repeat each type $j<n$ exactly $A=(q+1)(Q+2)$ times and type $n$ exactly $B=(2q+1)(Q+1)$ times. Append a full sign-reversed copy. All coarse edges have equal angular width. The multiplicity times $\kappa$ is constant, so the changes sum to zero around the cycle. The program stores multiplicities instead of expanding large grids.

Each profile is positive on half the circle. On a single edge the signs agree only on a length fraction $|v|/[2(|v|+|w|)]$ next to the common nonzero endpoint. The fraction of matching signs is therefore

$$
S=\frac{(n-1)A/[2(1+q)]+BQ/[2(Q+1)]}{(n-1)A+B}
\le\frac1{2(1+q)}+\frac1{n-1}.
$$

Here $B/A<2$. Let both $n$ and $q$ grow. The common positive and common negative fractions are each $S/2$. At $n=q=4$, $S=43/175$ and the IoU is $43/307$.

### Adjust the area with a common annulus

For a chosen $p$, set $R^2=2\min(p,1-p)$. On $[0,R]$, let $a(r)$ be the linear tent with heights $0,1,0$ at $0,R/2,R$. Set $b=0$ there. If $R<1$, use $a=0$ on the outside and let $b$ rise or fall linearly from zero to $+1$ for $p>1/2$ or $-1$ for $p<1/2$. Take $H=t+(t/4)(ag+b)$ at a prescribed $t>0$, with the same factors sampled at every radial bisector. Both fields remain positive with matching distributions at every radius. Exceptional circles have area zero and the outer ramp has no flat interval. There are no spatial atoms. Then

$$
I=\max(0,2p-1)+\min(p,1-p)S.
$$

This proves sharpness. For $p=41/50$ and $n=q=4$, the IoU is $5987/8363$. Its lower limit as $n=q$ grows is $16/25$.

One can remove even the **knot ties at the threshold**. Subtract $(t/4)\eta$ from both fields with $0<\eta<\min_j|v_j|/2$. All nonzero inner knot products have absolute value at least that bound. The positive fraction $u_\eta$ in the inner disk depends only on the normalized radius and angular cycle. It approaches $1/2$ from below. The inner intersection tends to $S/2$. If $p<1/2$, set $R^2=p/u_\eta$ for sufficiently small $\eta$ and use a negative outside ramp. If $p\ge1/2$, use a positive outside ramp and choose $R$ from

$$
p=R^2 u_\eta+1-[R+\eta(1-R)]^2.
$$

At $R=0,1$ the continuous right side takes the limiting values $1-\eta^2$ and $u_\eta$. These straddle $p$ for small enough $\eta$. The radius tends to $\sqrt{2(1-p)}$. Choosing a sufficiently small shift for each finite cycle preserves the limit. Repeated heights away from the threshold are allowed.

**A fixed mesh matters.** At $p=1/2$ one shared extremum differs from the threshold by at least half the full range. In a fine cell adjacent to that knot take the corner patch of fractional side length $\lambda=1-1/\sqrt2$ along each coordinate. In its interior the corner weight exceeds $1/2$ in both interpolants. Both fields stay on the same side of the threshold. The patch has at least $\lambda^3$ times the cell area since the radial weight gives at least $\lambda^2$ of its share. Here $I=J$, so $I$ is bounded below by $\lambda^3$ times the smallest fine cell’s area fraction. The general infimum at $1/2$ needs a changing mesh.

## Plateaux and boundary levels

An interior-level proof need not hold at an extremum. Use eight equally spaced bearings. The coarse values are $(1,1,0,0,0,0,0,0)$ and successive inserted midpoints are $(0,1,0,0,0,0,0,1)$. The last midpoint crosses the seam. Multiply each angular function by the same radial factor $a$.

* **A moving peak.** Use a radial tent through $(0,0),(2,1),(4,0)$. At $0<t<1$, wherever $a\ge t$, write $e=1-t/a$. In units of one coarse angular step each occupied arc length summed over components is $1+2e$. The common length is $3e$. With $h=1-t$ and $F=h+t\log t$, radial integration gives area fractions $(h+2F)/8$ each and $3F/8$ in common. Indeed, $a$ is uniform on $[0,1]$ under polar area because the rising and falling branches have equal absolute slope and their radii sum to four. Thus $L=3F/(2h+F)$ tends to zero as $t$ rises to 1. At $31/32$ it is approximately 0.0234999918. For a check near the maximum use $F=\sum_{j\ge2} h^j/[j(j-1)]$ with the first omitted term divided by $1-h$ as an upper remainder.
* **A peak of positive area.** Instead take heights $(0,1,1,0)$ at radii $(0,1,2,3)$. At 1 the inclusive footprints each have area $3\pi/8$. They meet on radial boundaries only. Their IoU is exactly zero. The strict union is empty. More generally the angular laws are equal at every threshold, so both examples retain the entire area curve and every common height integral.

For a **strict cutoff at the common minimum**, all cells with a positive corner after subtracting the minimum are positive throughout their interiors. A positive coarse cell keeps at least one such fine quadrant, covering half its angle and at least one quarter of its polar radial weight. Thus $I\ge p/8$ and $L\ge1/15$ when $p>0$. For an inclusive minimum the disk is full.

The strict bound is sharp over all fractions and meshes. For large integers $k$ take $b=1/(k+1)$, $a=\sqrt{5b+21b^2}-4b$ and radii $0,b,a,1$. Use $k+4$ equally spaced coarse bearings numbered from zero. The only nonzero coarse value is one at radius $a$, bearing zero. Keep it and insert two more ones on row $a$ at midpoints of edges 1 and 2, plus $k$ on row $b$ at midpoints of edges 3 through $k+2$. Edge $j$ starts at bearing $j$. All other fine values vanish.

Each hat is a radial triangle times an angular triangle. The added angular supports are disjoint in their interiors and outside the coarse support. Within a support the angular factor is uniform on $[0,1]$. For a radial triangle at $x$ with widths $\ell,h$, the radial area fraction at height $1-z$ for $0<z<1$ is

$$
(x+hz)^2-(x-\ell z)^2=Cz+Dz^2.
$$

On row $a$ these coefficients are $C=2a(1-b)$ and $D=(1-b)(1+b-2a)$. On row $b$ they are $C'=2ab$ and $D'=a(a-2b)$. The choices give $kC'=C$ and $kD'=5D$. Halving both widths and the angular support divides each linear coefficient by four and each quadratic coefficient by eight. Summing the three row-$a$ and $k$ row-$b$ hats recovers both coefficients. The distribution of the product, including its zero mass, agrees. Only the retained hat overlaps. Hence $I/p=(C/4+D/8)/(C+D)\to1/8$ as $k$ grows. The fraction $p=2(1-b^2)/(k+4)$ tends to zero. This does not show sharpness for every prescribed $p$.

## Limits and next test

A common strictly increasing transform applied **after** interpolation preserves corresponding footprints. This includes converting a log-height field to physical thickness. Interpolating transformed knots is a different model. A level with many exact ties needs an explicit convention. Keep angular placement, holes and unsampled sectors in the validation data alongside areas.

The examples grew from an offline handover trial and an independent extremal calculation. The trial found the moving peak, with a diminishing absolute area. The fixed-quarter construction tests whether that qualification explains the loss of overlap. The fixed-mesh bound and the minimum cutoff show why the assumptions matter. A useful next question is how much a measured lower bound on outward thinning, combined with an independently justified bound on directional variation, can tighten the overlap guarantee on a specified grid. Check those assumptions against observations before applying such a result to an eruption.
