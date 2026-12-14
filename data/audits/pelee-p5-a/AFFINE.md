# Can a single mistaken station or an unknown vent elevation explain Pelée P5?

**Two groups with no stations in common each reject rounding alone.** This holds for horizontal distances on Unit A alone. It also holds for straight-line distances from an origin at any elevation when using the printed heights and including the Unit B station. Changing one station, or assigning a different origin to each of the two groups, cannot repair either test. A shared mapping distortion or a different meaning of distance remains possible.

This is a **retrospective check** after the [twelve-station discrepancy](RANGES.md) was known. The original slant test fixed the origin at 1,400 m. Here we searched station subsets for short proofs, including with no restriction on the elevation. Disjoint sets make the argument about deleting one station exact. They give no statistical independence. All choices reuse [one distance table](../../sources/pelee-p5-a/table-s1.csv) and [map readings](range-positions.csv) with common sources of error.

## Check from a small source export

From the project root run `python -IS benchmarks/pelee_affine.py`. The [script](../../../benchmarks/pelee_affine.py) needs only the two CSVs, integer arithmetic and the Python standard library. It selects no vent and uses no minimization routine. Each entry below is a lower bound in metres on the largest absolute range error in that group, rounded down to 0.01 m at the tabulated positions. F2 is the main figure and S1 the supplementary one. The alternative readings use the bright fill of the printed markers.

| Geometry and stations | F2 visual | F2 fill | S1 visual | S1 fill |
|---|---:|---:|---:|---:|
| Horizontal, 6, 197, 229, 234 | 210.30 | 208.57 | 207.76 | 209.42 |
| Horizontal, 118, 194, 237, 241 | 59.05 | 58.71 | 59.33 | 55.15 |
| Three dimensions, 6, 197, 229, 234, 241 | 170.71 | 169.18 | 167.74 | 170.32 |
| Three dimensions, 118, 183, 194, 232, 237 | 53.72 | 53.03 | 53.40 | 53.73 |

The smallest margin above 50 m is only about 3 m. Rounding of the **stored map readings** can change each range by less than 1 mm, by the triangle inequality. Unknown physical position errors of a few metres could already matter to the weakest bound. In particular, the 3D result assumes straight Euclidean distances and exact printed station altitudes, with common horizontal and vertical units. It uses projected coordinates. See [the geographic checks](RANGES.md) for comparison to ellipsoidal distances from selected references. No conclusion here applies directly to path length over real terrain.

## Eliminate the unknown origin

In $d$ dimensions let $p_i$ denote $d+2$ site positions and $r_i>0$ the reported distances in the same units. Use the signed row-deletion minors $a_i$ of the matrix with rows $(1,p_i^\top)$. Cofactor expansion with a repeated column gives $\sum_i a_i=0$ and $\sum_i a_i p_i=0$. The script checks both identities and requires a nonzero coefficient. For any common origin $o$,

$$
\sum_i a_i(\|p_i\|^2-r_i^2)=
\sum_i a_i(\|p_i-o\|^2-r_i^2).
$$

Suppose $|\|p_i-o\|-r_i|\le w$ at all these sites with $w\le\min_i r_i$. Squaring the endpoints puts each parenthesis on the right between $w^2-2r_i w$ and $w^2+2r_i w$. The $w^2$ terms cancel even when some coefficients are negative. Thus **every** common origin requires maximum absolute error of at least

$$
\min\left\{\min_i r_i,\quad
\frac{\left|\sum_i a_i(\|p_i\|^2-r_i^2)\right|}{2\sum_i |a_i|r_i}\right\}.
$$

The first term handles widths beyond the shortest range. This is a necessary bound. Passing it does not establish a feasible position. For the original cases use the [circle and integer-box checks](RANGES.md) for sharp endpoints and possible regions.

## Follow the source

Seek the published distance convention, original survey coordinates, named sections, terrain and common reference system. Preserve the different units and the reading `>200` cm at 232. This discrepancy alone supplies neither a corrected coordinate nor a reason to reject a thickness.
