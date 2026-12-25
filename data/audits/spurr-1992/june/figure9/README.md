# Can the published graph recover the June bulk volume?

[Crater Peak field review](../../REVIEW.md#june) · [Figure 9, p. 15](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Table 7, p. 32](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Calculation](../../../../../benchmarks/spurr_1992_figure9.py)

**Under the cited method and with area measured in km², the printed lines imply about 0.026–0.028 km³ of bulk fallout.** The [report, p. 3](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive), and Table 7 give 0.044 km³. The graph lacks an explicit area unit and the original calculation is missing. Keep the discrepancy unresolved. The values below reconstruct a graphic and do not replace the published total or any field reading.

![The June transect, two calibrations of the isopach-area plot and their cumulative volumes](reconstruction.png)

## Figure 9A and the field data

The caption credits the graphs to Beget and Miller, written communication in 1992. On their printed distance axis, **five of seven symbols lie inside 10 km**. Only one [Table 1](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) site is that close under either proposed position join. The remaining two symbols are near 50 and 150 km. Their plotted thicknesses are roughly 4–5 and 3 cm. The 1992 narrative quotes about 1 cm at 50 km. The numbered stations 9 and 10, sampled in September 1993, have 5–7 and 3–4 **mm** in snow. Their collection postdates the communication. No one-to-one identification is supported.

The graphic above compares the graph's distances north along the plume with geodesic radii in the [station ledger](../../station-positions.csv). These distance conventions can differ. The x and y axes in the left panel use log spacing for visibility, after reading the original linear scales. The two named-place reports outside the table are omitted here. [Symbol readings](points.csv) retain computational digits for replay. A single filled square spans about 3 km and 4.5 cm on the printed graph. Its centre cannot establish a precise field observation.

## Figure 9B and the integration

The stated method is Fierstein and Nathenson (1992), [doi:10.1007/BF00278005](https://doi.org/10.1007/BF00278005), pp. 160–161, equations 7–18. Write `A` for the area enclosed by an isopach in km² and `x = √A` in km. Their figure 6 uses this horizontal unit. Figure 9B calls the horizontal coordinate square root of isopach area without specifying the unit. Its vertical label explicitly gives centimetres.

For either straight line in log thickness, write `T(x) = a exp(−kx)` with `a` in cm and `k` in km⁻¹. Then `dA = 2x dx`. Integrating the line's extrapolated tail from any `x` to infinity gives the following volume in km³.

$$
F(a,k,x)=2\cdot10^{-5}\frac{a}{k^2}(1+kx)e^{-kx}.
$$

For the two lines with parameters `(a,k)` and `(b,s)`, the intersection is `h = ln(a/b)/(k−s)`. Integrate the first line from zero area to the intersection and the second from there to infinity.

$$
V=F(a,k,0)-F(a,k,h)+F(b,s,h).
$$

This change of variable requires no circular or elliptical assumption and no density conversion. An independent test performs numerical quadrature directly in area.

| Calibration | `a`, cm | `k`, km⁻¹ | `b`, cm | `s`, km⁻¹ | `h`, km | Near, km³ | Far, km³ | Total, km³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Positive log ticks | 142.78 | 0.40759 | 3.538 | 0.07502 | 11.119 | 0.01617 | 0.01001 | 0.02618 |
| Plot frame | 143.62 | 0.40066 | 3.829 | 0.07375 | 11.087 | 0.01675 | 0.01130 | 0.02805 |

The [PDF drawing ledger](drawings.csv) gives the native upper-left bounding boxes in PDF points and zero-based drawing indices. The two fitted strokes are straight paths 69 and 70. Both run from upper left to lower right. The positive-tick reading uses least-squares straight lines through horizontal ticks 0–40 and through the base-ten logs of the positive labelled thickness ticks 1, 10, 100 and 1,000 cm. The printed 0 at the bottom is impossible on a logarithmic scale. The alternative frame reading uses the axes' endpoints and interprets this last label as 0.1 cm. The frame and positive tick spacings differ slightly. In both calculations fit the exponential parameters to the transformed *line endpoints*. No thickness point enters these two line readings.

## Attempts to explain the difference

- **Truncation and tail extrapolation.** Of the above totals, about 0.00250 and 0.00291 km³, respectively, lie beyond the final plotted tick at `x = 40 km`. The extrapolation to infinity is already included. Stopping at a finite area would reduce the totals. Even summing the two untruncated exponentials over their entire overlapping domains gives only 0.02976 and 0.03197 km³. This last check deliberately double counts area.
- **Stroke width.** For each calibration, move all four endpoints independently in both coordinates by plus or minus half the 0.75-point stroke width. The 256 corner cases per calibration give [tested ranges](stroke-check.csv) of 0.02521–0.02718 and 0.02704–0.02910 km³. These are sensitivities to specified readings. They do not quantify uncertainty in drawing, fieldwork or the original isopachs.
- **Refitting the points.** The caption does not explain the open square. Repeat the calculation with ordinary least squares in log thickness against `x` for every contiguous split of the plotted symbols that puts at least two on each side. Try both inclusion and omission of the open square. These [diagnostic refits](volumes.csv) span 0.02382–0.03042 km³. The `inside_split` column marks whether the intersection lies between the adjacent points defining the split. The four internally consistent variants give 0.02593–0.02937 km³.
- **A possible area factor.** Scaling the entire area axis by a constant would scale the result by the same factor. Matching Table 7 would require a factor of 1.681 for the positive-tick reading or 1.569 for the frame reading. The latter is close to π/2, but this coincidence depends on the calibration. The cited equations specify `2x dx` and provide no such multiplier. Neither the graph nor the available report supports changing its scale.
- **Different source data or calculation.** The graph was supplied separately. It could be schematic, incomplete, mistranscribed or based on another set of isopachs. An earlier [DGGS cover description](https://dggs.alaska.gov/webpubs/dggs/pr/text/pr113.pdf) gives 50 million m³ for June without an area table. Neither that rounded value nor the later 44 million m³ identifies the missing step. The [June plate](../../../../sources/spurr-1992/usgs-ofr-01-370-fig8.pdf) displays **isomass** lines in g/m². Those contours cannot recover the plotted thickness areas without additional evidence.

The viable next check is to locate the original Beget–Miller isopach measurements and integration record. Until then the discrepancy weakens use of the published June bulk number as a numerical benchmark. The same field program generated the input evidence, so a match would also lack independence.

## Replay and verification

[Receipt](receipt.json) · [Test code](../../../../../tests/test_spurr_1992_figure9.py) · [Plot code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/spurr_1992_figure9_plot.py)

Run from the repository root. The first command uses only the Python standard library, the archived OFR and the native drawing ledger. The tests and plot use the project environment. The last command optionally verifies the native paths directly from the source PDF with PyMuPDF 1.26.6.

```sh
python -m benchmarks.spurr_1992_figure9 --verify
python -m pytest -q tests/test_spurr_1992_figure9.py
python -m benchmarks.spurr_1992_figure9_plot
python -m benchmarks.spurr_1992_figure9 --extract --verify
```
