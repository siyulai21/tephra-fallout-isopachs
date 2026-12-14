# How the Chaitén map positions were checked

[Survey](README.md) · [Image register and extraction](../../sources/chaiten-2008/README.md) · [Visual index](visual-check/README.md) · [Eight worked transformations](visual-check/worked.csv) · [Watt's own map](watt/README.md)

Only 51 of 328 fitted positions depend on a map. These are 14 independent exposure or plot positions and 37 additions to the published registers. For the remaining 277, the field registers supply 210 decimal-degree coordinate pairs and 67 UTM pairs. Where given as 18G, G is the latitude band. We use UTM zone 18 south on WGS84 (EPSG 32718), consistently with the companion workbook and the location map. Decimal-degree coordinates use WGS84 longitude, latitude in that order. The original geodetic datum is not documented at every station. A projected coordinate in whole metres or a decimal degree printed to seven places records the transformation. It does not establish metre-scale field accuracy.

## Plot maps, exposure maps and the published station key

[Control pairs, masks and residuals](figure-controls.csv) · [All 99 symbols](figure-sites.csv) · [Affine coefficients](registration.json) · [Rebuild code](../../../benchmarks/andes_chaiten_registration.py)

The Swanson, Pierson and Major maps have identifiable relief behind the symbols. A graticule or a reliable list of corresponding survey coordinates is unavailable for these sites. Use the native map axes, from the upper left with x to the right and y down. The top left pixel centre is (0.5, 0.5). The original symbol centre or the tip of a marker supplies the pick. [First and second readings](../../sources/chaiten-2008/figure-picks.csv) preserve shifts. Alfano Fig. 1 has native vector symbols over a 615 × 868 pixel base. Transform each vector centre to source pixels using the image rectangle in the PDF.

The references are regional shaded relief made from [Copernicus GLO-30](../../sources/chaiten-2008/README.md#terrain), with nominal 1 arc-second posting. Reproject the source heights by bilinear interpolation onto a 30 m UTM grid, smooth by one grid cell, calculate shaded relief from the gradient and evaluate it at the initial panel location. The initial location and scale serve only to set a finite search area. Refine it with local translations of disjoint square windows, maximizing zero-mean normalized correlation and fitting a parabola about the maximum on each axis. Exclude colour overlays, labels, insets, weak texture and boxes around the changed summit. The Major inset uses a darker scale and a separate mask. Save every rejected window and any boundary peak.

These backgrounds and their later copies can share an ancestor. GLO-30 includes elevation information collected after 2008. The summit and valleys underwent dome growth, collapse, channel incision, aggradation and revegetation. We do not assume exact agreement across those surfaces or use modern drainage traces to relocate a measured section. The masks suppress the most conspicuous changes. Residual terrain mismatches remain, and spatially neighbouring controls can share errors. The holdout measures alignment to the reference image. It cannot measure historical site accuracy.

A square needs at least 45% active pixels, a grey-level standard deviation of 6 or more and a correlation of at least 0.55. Window indices satisfying `(i + 2*j) % 4 == 0` are held out from the affine fit. Fit separate scale, rotation, shear and translation in UTM by iterative least squares with pseudo-Huber loss. Its transition scale is 0.35 times the larger initial metres-per-pixel value. Unequal axis scales are material at S1. The off-axis terms at P1 justify retaining rotation. Below, error pairs give the median and maximum in metres. Footprints give horizontal widths only. Vertical dimensions are in the site table.

| Panel | Native size | Window / search radius, px | Approx. m/px along x, y | Train count and errors | Held-out count and errors | Symbol widths, m |
|---|---|---|---|---|---|---|
| [Swanson 1](visual-check/S1.md) | 896 × 503 | 68 / 15 | 63.03, 73.85 | 35 · 12.6 / 39.2 | 11 · 16.1 / 53.2 | 693–819 |
| [Swanson 2](visual-check/S2.md) | 831 × 535 | 73 / 24 | 22.75, 23.15 | 16 · 20.9 / 623.7 | 6 · 11.2 / 44.7 | 250–273 |
| [Pierson 1](visual-check/P1.md) | 651 × 736 | 66 / 18 | 55.33, 55.22 | 18 · 15.9 / 52.3 | 8 · 23.6 / 86.1 | 332 |
| [Major 12](visual-check/J12.md) | 886 × 684 | 36 / 16 | 22.93, 22.27 | 27 · 8.6 / 34.1 | 13 · 12.4 / 24.9 | 92–161 |
| [Alfano 1](visual-check/A1.md) | 615 × 868 | 67 / 22 | 50.56, 50.54 | 68 · 10.7 / 34.5 | 24 · 12.8 / 31.2 | 221 |

Window `S2-6-2` in the northeast gives a plausible local peak displaced by 624 m. The robust fit limits its influence. Deleting any individual control shifts the S2 picks by at most 20.61 m. Still, S2-03, S2-04 and S2-10 are outside the training hull. The other fitted plot and exposure symbols are inside. At S1, re-reading the centres shifted a pick by as much as 111 m. Such shifts and the width of the plotted mark can exceed formal alignment errors. For BR01 and TB02 the detailed S2 location takes precedence over the wider S1 panel. Compare both together in the western map alternative.

As a worked example, S1-04 is TB03 at (270.5, 113). Multiplying [270.5, 113, 1] by the 3 × 2 matrix in [registration.json](registration.json) gives 698031.61 m east and 5260215.27 m north, or −72.5788940°, −42.7850178°. Inverting the transform at the rounded geographic coordinate returns (270.50003, 112.99996). This checks the calculation and axis order. The mark itself spans some 819 × 812 m.

The 69 stations on A1 are a further check. All tabulated UTM locations fall within 170 m of their registered symbol centre. Three initial leader assignments were revised after checking the closely spaced F08, F20 and D09 labels. [Reread history](../../sources/chaiten-2008/Alfano-1-reread.csv) and [polar-column discrepancies](polar/README.md) are separate from the terrain residuals. Do not derive a station coordinate from the inconsistent polar columns.

## Composite map, Fig. 5

[Symbols, controls and paired positions](alfano-5-sites.csv) · [Calibration diagnostics](alfano-5-registration.json) · [Independent terrain matches](alfano-5-terrain.csv) · [Rebuild code](../../../benchmarks/andes_chaiten_figure5.py)

The three panels are drawn over one 1028 × 1121 pixel image (xref 337). Its rectangle runs from (51.52202, 58.60815) to (544.87799, 596.60413) in native PDF points on page 11. Each panel has a different scale. Use points for the actual vector markers. Recover the underlying image pixels by subtracting the upper-left offset and dividing by each corresponding pixel size. These map axes are close to north-up. Fit longitude on x and latitude on y, each with its own slope and intercept. For the controls use direct decimal-degree locations from Watt and Martin or the thesis UTM transformed to degrees. Preserve the fitted residual, the reference position and the role for every control. Native path numbers divisible by four are withheld. Station associations use the entire map for identification, so validation here tests the transformation conditional on those assignments.

| Panel | Training count and errors, m | Held-out count and errors, m | Max. discrepancy in page points | Mark widths, km | Map-dependent observations |
|---|---|---|---:|---|---:|
| [5a](visual-check/A5a.md) | 135 · 200 / 844 | 44 · 216 / 586 | 0.4594 | 3.34–3.66 | 8 |
| [5b](visual-check/A5b.md) | 16 · 78 / 234 | 5 · 102 / 353 | 0.8340 | 1.09–1.11 | 24 |
| [5c](visual-check/A5c.md) | 51 · 14 / 29 | 18 · 13 / 33 | 0.1201 | 0.54 | 5 |

All 269 paired marks return within their plotted horizontal radius. The eight accepted additional diamonds lie inside the 5a training hull. **All 24 added circles on 5b and all five on 5c lie outside their respective training hulls.** The frame and the held-out errors cannot guarantee their positions. The independent Watt registration is a cross-check on the Argentine diamonds. A second calibration against terrain is necessary to bound the scale of the disagreement for the two panels of circles.

For 5b–c, the [terrain code](../../../benchmarks/andes_chaiten_terrain5.py) uses all four DEM tiles. It evaluates the gradient at four times the background resolution per axis before block averaging. Candidate patches are 45 × 45 px with 18 px search radius. Reject low texture, edge peaks and correlation below 0.45. Use the same checkerboard split rule. The north-up terrain transforms give held-out median / maximum errors of 65 / 214 m on 5b (16 patches) and 20 / 2152 m on 5c (13 patches). The extreme `A5c-6-3` mismatch remains visible in the results. The [site table](alfano-5-sites.csv) records each alternative and the difference. Across all symbols these registrations displace the symbols by 363–480 m (median 423) on 5b and 131–233 m (median 203) on 5c. We prioritize direct station anchors for the symbols and move all 29 additional circle locations together in the terrain alternative. Shared background imagery, placement by the authors and post-eruption terrain changes can all contribute to these discrepancies.

Example 5b-278 uses (228.6095, 536.52551) points. Its registered position is −71.9168017°, −43.2070304°. The [worked examples](visual-check/worked.csv) give the six coefficients per panel, intermediate quantities and inverse checks. In each case `u = ax*x + bx*y + cx` and `v = ay*x + by*y + cy`. For S1, S2, J12, P1 and A1, u and v are UTM metres. For 5a–c they are longitude and latitude. The underlying measurement uncertainty and the diagram registration uncertainties enter the evidence discussion separately. No guessed positional variance is added to the thickness likelihood.
