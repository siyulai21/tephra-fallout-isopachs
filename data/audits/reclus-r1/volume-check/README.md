# How much volume do the R1 drawings require?

[Question fixed after seeing the area comparison](PLAN.md) · [Stern et al. (2011) and the two traces](../../../sources/reclus-r1/AREA.md) · [Area discrepancy](../area/README.md) · [Code](../../../../benchmarks/andes_reclus_drawing.py)

The two tracings put the minimum volume implied by the **drawing** on opposite sides of 5 km³. At the original printed scale the minima are **5.015 and 4.972 km³**. A comparable calculation from the graph gives **1.768 and 1.761 km³**. Neither drawing determines the eruptive volume. In particular, a smaller floor remains compatible with the authors’ estimate above 5 km³.

## What the labels would imply

Suppose that each of the three complete polygons meets its label **everywhere inside**. Write $P_h$ for a polygon labelled $h$ cm and $U_h$ for the union of polygons labelled at least $h$. With areas in km² the smallest bulk volume consistent with those lower assertions, in km³, is

$$
V_{\min}=10^{-5}\big(5|U_5|+10|U_{15}|+25|U_{40}|\big).
$$

At each point the greatest covering label gives the least admissible thickness. Outside all three polygons set thickness to zero. The stacked increments reproduce that map. If the labels strictly exclude equality, the same value is an infimum approached by adding an arbitrarily small positive amount inside each polygon. The thickness on any positive-area patch of the innermost region can grow without limit while meeting all three assertions. A finite upper bound would require further information.

The assumption applies to the pen strokes on a printed map. Sparse exposure, paleotopography, reworking, compaction or an incorrectly correlated unit could invalidate it for real ashfall. The [field evidence](../stern/README.md) includes sheltered and lacustrine material. The computations supply no new sites or thickness observations.

## Where the 5 km³ comparison changes

| Highest applicable label | Trace A, km³ | Trace B, km³ |
|---|---:|---:|
| 5 cm | 1.607405 | 1.574167 |
| 15 cm | 2.109465 | 2.050466 |
| 40 cm | 1.298512 | 1.347247 |
| **All three** | **5.015382** | **4.971880** |

The first trace nests. In the second, 14.222 km² inside the 15 cm trace fall outside the 5 cm trace. This rules out interpreting both as exact complete superlevel sets of one field. Simply taking the drawn areas as nested would give 4.971169 km³. Counting the protruding patch at its full 15 cm raises the result by 0.000711 km³. The [exact area ledger](exact.csv) assigns each patch once.

| [Figure 7 treatment](figure7.csv) | A, km³ | B, km³ |
|---|---:|---:|
| Erode 2 px, lengthen scale bar 4 px | 4.240 | 4.203 |
| Printed scale | 5.015 | 4.972 |
| Dilate 2 px, shorten scale bar 4 px | 5.916 | 5.864 |
| Smallest geographic pair scale | 2.841 | 2.844 |
| Largest geographic pair scale | 7.126 | 7.134 |
| Full affine control fit | 5.268 | 5.274 |

The original [graphic perturbations](../area/PLAN.md) change which side of 5 the drawing lies on for **either** tracing. Doubling buffer resolution from 32 to 64 segments per quadrant changes every sum by less than 0.000005 km³. Tiny incursions on the dilated A trace vary with resolution. The two geographic extremes apply one pair’s scale everywhere as a stress test. They cannot bound map distortion or substitute for a known projection. None of these ranges has a confidence level.

## Could the graph supply the clipped contour?

For [Figure 8](figure8.csv), assume the abscissae correspond to the same three accepted thresholds. The low and high readings shift the abscissae together and give 1.583–1.968 km³ for A and 1.576–1.960 km³ for B. We retain the original [axis checks](../area/graph.csv) including the discrepancy at the fourth mark.

Any thinner threshold would have to cover at least the area constrained to 5 cm. Yet the fourth graph mark has an area root of 214.66 km, below the nominal union roots of 222.39 and 220.28 km. Even its high reading at 218.88 km is smaller. This objection disappears if the map traces are eroded and the full bar lengthened, giving 209.03 and 207.04 km, both below the low graph reading of 210.44 km. Passing an ordering check would still leave the incompatible scales and the uncertain label. The clipped curve remains open.

## Reproduce

From the repository root, the first command needs only Python 3.11 or 3.12 and this checkout. It checks the unbuffered results from both [native](../../../sources/reclus-r1/S11-F7.csv) and [enlarged](../../../sources/reclus-r1/S11-F7-b.csv) coordinates using rational arithmetic. All vertices and edge crossings split the horizontal axis into strips. Within each strip, the vertical length at each highest label varies linearly, so its midpoint integrates exactly. A separate boundary-integral check split each edge at every crossing and summed signed triangle areas by the set of covering labels. It gave exactly $7513925/1498176$ and $1098205733/220883400$ km³. The [tests](../../../../tests/test_andes_reclus_drawing.py) check both fractions.

~~~sh
python -IS benchmarks/andes_reclus_drawing.py --exact
python -m benchmarks.andes_reclus_area
python -m benchmarks.andes_reclus_drawing
python -m pytest -q tests/test_andes_reclus_drawing.py
~~~

The full replay also compares all superlevel unions with disjoint patches using polygon overlays. It checks six exact rows, sixteen map cases and six graph cases. Use `--output` with a new directory for regeneration.
