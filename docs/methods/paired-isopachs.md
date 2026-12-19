# How much can maps with these isopachs differ?

[What a few scores guarantee](footprint-limits.md) · [Exact calculator](../../benchmarks/paired_isopachs.py) · [Independent verification](../../benchmarks/paired_check.py) · [Tests](../../tests/test_paired_isopachs.py)

**Keep the overlay of the filled contours.** The area of each map and their intersection at every reported level can still conceal how often a thick deposit in one map faces a very thin deposit in the other. Two total volumes and an independently supported peak **ceiling** can bound that ambiguity. Every value between the stated ends is possible under the assumptions below. They are neither a probability interval nor an estimate of which deposit is right.

## A three-cell example

Both maps integrate to 12 on three unit cells. Observe filled footprints at thicknesses 2 and 4 inclusive. Neither map exceeds 8. Thus label 0 means $[0,2)$, label 1 means $[2,4)$ and label 2 means $[4,8]$.

| Map | Left | Centre | Right |
|---|---:|---:|---:|
| F | 0 | 1 | 2 |
| G in overlay I | 1 | 2 | 2 |
| G in overlay II | 2 | 1 | 2 |

At 2 the intersection covers two cells out of a union of three. At 4 it covers one of two. Each map's area at each level is identical between comparisons. Yet the ranges of integrated absolute error divided by 24 are

* **I** $(0,1/3]$
* **II** $(1/6,1/2)$

In II the left cell contributes more than two units of excess in G. Equal totals require the rest to compensate. Even the best agreement has error strictly above $1/6$. In I the excess can approach zero at the two adjacent boundaries. Both results apply whether a cell is uniform or can be divided.

~~~python
from benchmarks.paired_isopachs import bounds, overlay

edges = (0, 2, 4, 8)
for high in ("011", "101"):
    cells = overlay(edges, ("011", "001"), ("111", high), [1, 1, 1])
    print(bounds(edges, cells, 12))
    print(bounds(edges, cells, 12, mode="pixels"))
~~~

The stacks in `overlay` have one binary row per measured level, thinnest first, with the same column order in each row. Check the spatial registration separately. The function rejects missing entries and nonnested footprints. It cannot detect a swapped pair of spatial columns in otherwise consistent masks.

## Decide what the inputs mean

* Fix a common domain of finite positive area and two nonnegative thickness maps $F,G$ on it. Use the same deposit definition and consistent volume units. For thickness in cm and area in km², multiply the integrated numbers by $10^{-5}$ to get km³. Include the **whole area below the first level in both maps** whenever present. An unknown extent, a missing pixel or a closed contour line alone supplies no zero.
* Record common levels $0<t_1<\dots<t_K$ and a finite positive upper bound $H\ge t_K$ on both thicknesses. Use `edges = (0, t1, ..., tK, H)` even when the last two entries coincide. For no observed level use `(0, H)`. A measured maximum at sampled sites does not establish a global ceiling.
* Label each location by the count of levels passed. Use `rule=">="` for inclusive footprints or `rule=">"` for strict exceedances on **both** maps. Zero and $H$ themselves are allowed as thicknesses. With $t_K=H$, a strict top footprint must be empty. If ties matter, document how the source drew its boundaries.
* Supply a finite list of `(F label, G label, area)` for every part of the overlay. In `mode="area"` use a divisible area measure. Any region can be split in arbitrary proportions. Combining regions with the same labels is then safe. In `mode="pixels"` each row is a single common pixel, with one unknown constant value for each map throughout. Keep even identically labelled pixels separate. Intersecting two different rasters can split a single original pixel into several pieces whose values must remain linked. Neither mode enforces those additional equalities.
* Give **fixed** totals $M_F,M_G\ge0$ with $S=M_F+M_G>0$. Omitting `total_g` asserts equality. Use integers, fractions or rational strings such as `"0.125"`. Reject inconsistent labels and totals before computing a limit. For example, with `edges = (0, 1, 3, 8)` and cells `[(2,0,1), (2,2,1)]` the totals 6 and 7 give $(5/13,7/13]$. F is 3 throughout. The two G cell means are $x,7-x$ with $0\le x<1$. Changing the ceiling to 6 forces $x\ge1$ and makes the report impossible.

The maps may vary freely subject to these constraints. There is no assumption of radial order, smoothness, common positive support, connectedness or transport. Rounded areas, incomplete coverage, misalignment, uncertain volumes and measurement error require separate treatment. Before interpreting an inconsistency, audit these inputs.

## Derivation

Let $O=\int\min(F,G)$ be the common volume on the specified domain. The normalized discrepancy is

$$
D=\frac{\int |F-G|}{S}=1-\frac{2O}{S},\qquad
\frac{|M_F-M_G|}{S}\le D\le1.
$$

For equal totals it is the total variation distance between the two normalized deposits. For unequal totals it retains the volume difference. Separately normalizing each map would answer another question.

### First allow both ends of every band

Treat each band as a floor plus a possible increase up to its width. Multiply by area when computing volume. The following definitions apply also after inward adjustment of an open edge.

| Symbol | Integrated quantity |
|---|---|
| $B$ | Sum of the smaller floor on each region |
| $e_F,e_G$ | Each map's volume remaining after subtracting its floors |
| $P_F,P_G$ | Each map's capacity, or sum of widths, where its own label is higher |
| $Q_F,Q_G$ | Its capacity where its own label is lower |
| $C$ | Shared capacity where the labels match, counted once |

With closed bands, feasibility is exactly $0\le e_i\le P_i+Q_i+C$ for each map. Any such volume can be attained by a common fraction of that map's widths. Use $x_+=\max(0,x)$.

**Best agreement.** On unequal labels only increases in the lower map add common volume. Spend each remainder there first. Of the remaining increases, synchronize as much as possible on equal labels, using identical fractions of their widths on all matched regions. This gives

$$
O_{\max}=B+\min(e_F,Q_F)+\min(e_G,Q_G)
+\min\{C,(e_F-Q_F)_+,(e_G-Q_G)_+\}.
$$

Moving a unit away from an available lower-map increase can add at most one unit of synchronized overlap. Thus no alternative allocation can beat the expression. Any excess fits into that map's unused capacities. No splitting is required.

**Worst agreement.** First fill where each map is higher, since those increases cost nothing in common volume. Write $X=(e_F-P_F)_+$ and $Y=(e_G-P_G)_+$. For each matched region choose which map receives its capacity at no cost. If the capacities assigned to F sum to $s$, the smallest extra cost for this choice is

$$
h(s)=(X-s)_+ + (Y-C+s)_+ .
$$

To see the equivalence, the extra overlap on a matched region is the smaller increase. It is the minimum over the two assignments of the increase on the unassigned map. Minimizing over the maps and assignments together therefore gives exactly the minimum of $h$. For a fixed assignment each map fills its free capacities first. Any remaining volume fits elsewhere at a unit cost. This argument also applies to a measurable partition of divisible area.

* On divisible area, every $s\in[0,C]$ is possible. Thus $O_{\min}=B+(X+Y-C)_+$.
* For values constant within each individual pixel, $s$ ranges over subset sums of the matched pixel capacities $c_r$. Thus $O_{\min}=B+\min_s h(s)$. The difference from the divisible answer is the distance from the closest subset sum to the closed interval between $X$ and $C-Y$ in either order. This follows by expanding $h$ either side of its two bends. The interval intersects $[0,C]$. Along any cumulative order of the $c_r$ the gaps are at most $\max_r c_r$. Hence the decrease in the upper limit of $D$ is at most $\max_r c_r/S$, zero when there are no matched pixels.

With one unit cell, both thicknesses in $[1,3]$ and both totals 2, the pixel must have zero error. Divisible area permits $D=1/2$ by alternating 1 and 3 on two halves. Increasing the display resolution alone supplies no evidence that either physical interpretation holds.

### Restore the open boundaries

A range over closed bands can be misleading if the **original** observation is impossible. For every band with an open side, move just that side inward by $\epsilon$ times its width. Reject an occupied empty band outright. The remaining finite closed problem is feasible for all sufficiently small $\epsilon>0$ exactly when the original one is feasible.

For one implication, any positive inward shift obeys the original inequalities. For the converse, on divisible area split each joint band by the sign of $F-G$ and replace the thicknesses on each nonempty part by their means. This preserves both totals and the integrated absolute difference. The strict sides remain strict since the mean of a strictly positive slack over positive area is positive. There are only finitely many means, so a common positive shift works. Pixels already have this property.

Once feasibility is established, interpolation between any closed optimum and a strictly compatible pair gives original pairs as close to the optimum as desired. The discrepancy is continuous. Interpolating between original pairs also gives every intermediate value. The closure formulas therefore give the exact infimum and supremum. Either endpoint belongs to the range exactly when the corresponding optimum is unchanged for all sufficiently small positive shifts.

Every quantity before division by $S$ here is built from finitely many affine functions of $\epsilon$ by addition, subtraction and extrema. The calculator propagates the value at zero and the right slope as an ordered pair of rational numbers. Zero slope of the optimum means attainment. **Keep distinct slopes even at the same nominal subset sum.** A top band can retain its capacity when a lower band of equal width cannot.

For example, on two unit pixels below 1 on both maps, with inclusive contours, ceiling 2 and totals $1/10$ and 1, the range is $[9/11,1)$ on pixels and $[9/11,1]$ on divisible area. The second map must occupy both pixels because each value is strictly below 1. On divisible area the two positive sets can be disjoint.

## Reproduce or challenge the result

From a trusted checkout or the [portable methods selection](../../scripts/README.md#research-packets) run

~~~sh
python -IS benchmarks/paired_isopachs.py
python -IS benchmarks/paired_check.py --quick
python -IS benchmarks/paired_check.py
~~~

The first command checks the worked examples. The quick comparison makes 3,100 calls. The full check makes 54,236 calls over 583 synthetic designs, including repeated geometries. It enumerates 124,547 vertices. On the feasible design and total combinations under the two rules, 922 give a strictly smaller pixel supremum and another 35 differ only in whether the same supremum is attained. These are verification counts, with no sampling interpretation.

The [independent check](../../benchmarks/paired_check.py) uses the following construction.

1. In each row draw the rectangle of integrated F and G values. Attach their absolute difference to each corner. For unequal labels the cost is affine. For equal labels split the square into two triangles along its diagonal. The original corners still suffice.
2. Distribute one unit of weight per row among its corners and impose the two total constraints. A vertex has at most two positive weights in excess of one per row. Enumerate these supports and solve the resulting systems exactly. Dividing the area realizes each such mixture in the closed problem.
3. For a pixel choose one sign of the difference in each row and allow only its corners. This selects a face of the same polytope. To attain an endpoint on a given sign pattern, every required strict inequality needs slack at some optimal vertex. Averaging all optimal vertices on that face then supplies all slacks at once.
4. On divisible area either sign part may be empty. Among optimal vertices, exclude a part when no available corner in it can supply a required slack. Discard any vertex whose positive weights now include a corner with no eligible part. Repeat until stable or empty. Each removal is necessary and sets weights to zero, so no new vertices arise. At stability average surviving vertices, divide each corner weight among its eligible signs and take each used part's mean. This tests inclusion without any derivative.

The [test suite](../../tests/test_paired_isopachs.py) also enumerates all assignments and integral totals on two small two-pixel grids. Of 3,879 feasible cases counted across both rules, 291 have a smaller pixel supremum. An additional control gives the same divisible limits and different pixel limits even when two directional gap sums agree.

The main area calculation is linear in the number of regions for a fixed set of levels. The pixel routine groups identical capacities while preserving every subset size. Its state count can still grow exponentially. If the configured `max_states` is exceeded the calculation stops. A separately reported divisible relaxation remains a valid outer interval under the same assumptions.

### A next test with uncertain volumes

Holding the labels fixed and checking just the two ends of a total range can miss **both** extrema. Take a unit of divisible area in $[1,3]$ on both maps and $M_F=2$. At $M_G=1$ and 3 the only errors are $1/3$ and $1/5$ respectively. At $M_G=2$ the full range $[0,1/2]$ is possible. Joint uncertainty constraints need their own optimization. Do not infer compatibility across a volume range from its endpoints alone.
