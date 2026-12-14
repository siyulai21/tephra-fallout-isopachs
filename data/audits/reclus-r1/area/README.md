# The R1 map and area plot disagree

**The three complete isopachs on the published map enclose about 2.4, 4.1 and 2.5 times the areas implied by the accompanying plot.** The discrepancy varies by level. The published >5 km³ estimate should be cited as the authors’ estimate pending recovery of their calculation. The plot cannot presently serve as a numerical check on a reconstruction from sites.

[Stern et al. (2011)](https://doi.org/10.5027/andgeoV38n1-a06), Andean Geology 38, 82–97, p. 92, revise the earlier R1 estimate after obtaining additional exposures and reconsidering the area calculation. Their Figure 7 maps isopachs, and the bold plus signs of Figure 8 plot thickness against square root of area. We compared those two figures under a [written protocol](PLAN.md), committed as `ab0a5caa392717c42e7a06d5d03acb4cb255fd64` after visual inspection and before quantitative tracing.

![R1 isopach map lengths exceed plotted lengths, with a larger proportional mismatch at 15 cm](area.svg)

| Fig. 7 label | Map, √km² | Plot, √km² | Map / plot area | Second trace / second plot area |
|---|---:|---:|---:|---:|
| >40 cm | 56.98 | 36.92 | 2.38 | 2.47 |
| >15 cm | 131.57 | 64.87 | 4.11 | 4.07 |
| >5 cm | 222.39 | 141.88 | 2.46 | 2.42 |

The [input evidence](../../../sources/reclus-r1/AREA.md) includes both sets of map vertices, scale checks and graph readings. Both readers picked the plus signs independently. Reader B had seen the three nominal map-area results from A before tracing the map but had not seen A's vertices. This establishes reproducibility of the graphical reading under disclosure of the first result. It is a weaker safeguard against shared interpretation errors than a blind remeasurement.

## What the axes support

Figure 7 uses threshold labels. Figure 8's ordinate is logarithmic. The three matched graph marks give heights of 40.34, 15.00 and 4.88 cm for A. All are compatible with the corresponding labels under the stated perturbations. The fourth graph mark gives 3.15 cm [3.02, 3.28] for A and 3.13 cm [3.01, 3.26] for B. Although close to the 3 cm map label, both readings fall just outside exact agreement at that tolerance. The 3 cm contour crosses the page edge, so we preserved its possible graph point but did not close or use that isopach. [Both axis readings](graph.csv)

For example, at 15 cm the first graph mark is at x = 168 in a frame with 0 and 500 km at 106.5 and 580.5. Its abscissa is (168 − 106.5) × 500 / 474 = 64.87 km. The polygon has an area root of 80.52 native pixels. The bar spans 122.4 pixels for 200 km. Scaling the root gives 131.57 km and squaring the ratio gives 4.11.

## What could explain the difference?

1. **Reading precision.** Each polygon was eroded and dilated by 2 native pixels. We independently varied both scale-bar ends, graph axis endpoints and each graph coordinate by ±2 pixels. The resulting ranges quantify sensitivity to these choices only. For 15 cm the multiplier needed to scale A’s map lengths into the graph ranges from 0.425 to 0.571. For 5 cm it ranges from 0.582 to 0.699. B gives 0.427–0.573 and 0.586–0.704. No one multiplier meets both levels in either reading. The separation is small at the most extreme combinations. Larger asymmetric drawing errors, manual smoothing and undocumented adjustments could change that specific finding.
2. **Ellipse conventions.** With full axes a and b, the square root of ellipse area is √(πab)/2. Treating both as semiaxes instead doubles lengths and quadruples areas. For the same thickness function rescaled horizontally, the volume integral also scales by four. This relationship cannot identify the error in a comparison between surveys with changed shapes and measurements. Section 4.1 gives a factor of two for area and volume and writes two length formulas without explicit π. We tested conventional and literal π-free ellipses from the axes of each minimum-area enclosing rectangle. Conventional ellipse roots for A are 57.6, 131.2 and 218.9 km. Omitting π gives 32.5, 74.0 and 123.5 km. Neither reproduces the plot. The π-free formula overlaps the first two points only after allowing perturbations and still misses 5 cm. Halving the polygon area roots also misses 5 cm. These particular rectangles need not be the axes used by the authors. [All four calculations per contour](map.csv)
3. **Map scale or distortion.** The bar indicates 1.634 km per pixel. The [15 pair distances](geodesics.csv) between six externally located landmarks imply 1.230–1.948 km per pixel. An affine fit to WGS84 geodesic coordinates centred at Reclús gives principal scales of 1.657 and 1.693 km per pixel. Its square-root area scale is 1.675. Removing any one control gives 1.590–1.762. Restricting the fit to towns gives 1.844. Using the triangle body for the partly obscured Reclús marker gives 1.681. The all-control residuals reach 16.1 km. This is a schematic location check, unsuitable for recovering missing field coordinates. Applying the affine area factor increases all three root estimates slightly. [Fits and residuals](diagnostic.json)

An earlier or differently drawn map, estimates from undisclosed axes, or a separate computational discrepancy remain possible. Recovering the original axes, a table of measured areas, or the calculation behind Figure 8 would discriminate these explanations. Changing a reported volume by a guessed constant factor is unwarranted. The isopachs and graph supply no additional fallout observations.

## Reproduction

The [driver](../../../../benchmarks/andes_reclus_area.py) checks the sources, plan and table arithmetic offline. The optional paper check requires Poppler and the matching publisher PDF. It draws local overlays at native coordinates, enlarged for review, with first trace in red, second trace in blue and external controls in green. We checked all three traces against their printed lines and all four plotted marks against the plus signs. The green marker at the vent touches the western end of its triangle where several contours meet.

```bash
.venv/bin/python -m benchmarks.andes_reclus_area
.venv/bin/python -m pytest -q tests/test_andes_reclus_area.py
.venv/bin/python -m benchmarks.andes_reclus_area --paper "$STERN_PDF" \
  --overlay results/andes/r1-review
```

Use `--write` to regenerate the tables and chart after checking source changes. The graphical evidence remains separate from any future fit or event-level volume.
