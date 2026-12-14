# Montagne Pelée, 1902 • how well does S3 locate a site?

The published coordinates can be recovered accurately **as positions on the map**. A 0.7 km-wide circle, unknown historical survey precision and a moving coastline allow much larger physical location errors. The graphic alone gives weak evidence for assigning a report to a particular street, locality or outcrop. Only two historical thickness estimates fall within 5 km of the summit reference, and they span just 24.8°.

[Plate, actual readings and private inspection workflow](../../sources/pelee-1902-may-2/S3.md) · [Printed symbol index](mark-index.csv) · [Full position table](positions.csv) · [Nearest-symbol comparisons](neighbours.csv) · [Transformation and support](registration.json) · [Code](../../../benchmarks/pelee_may_map.py)

![Position diagram showing H historical estimates, B later exposures, the summit and all reference marks](locator.png)

This is a new diagram of the source coordinates over a modern coast. H and B labels preserve distinct scopes. The absence of dots at sea supplies no evidence of absence.

## Projection

Use the figure's WGS 84 / UTM zone 20N axes, EPSG:32620. For the upper-left native pixel centre (0,0), let x increase right and y down. [Interior controls](../../sources/pelee-1902-may-2/s3-controls.csv) are measured against white at widely separated horizontal and vertical cuts. At each graticule use the five-pixel weighted centroid with weights 255 minus grey value. The summed deficit is 192 for each line. For example, at the leftmost graticule the weights are 128 at x=771 and 64 at x=772, giving 771⅓ px. Each line gives identical profiles at cuts 230 and 3920, consistent with axes aligned to the raster. Use two independent least-squares regressions without shear or rotation.

| Axis | Source centres in pixels | Printed metres | Reconstructed metres |
| --- | --- | --- | --- |
| Easting | 771⅓, 2037, 3302 | 689000, 709000, 729000 | 676806.46368817 + 15.8061113309 x |
| Northing | 918⅔, 2184, 3449⅓ | 1640000, 1620000, 1600000 | 1654520.54794521 − 15.8061116965 y |

For **H06**, 926 pixels of fill have x and y sums 1,050,774 and 979,985. Their centre (1,134.74514, 1,058.29914) gives E694742.372, N1637792.954. Conversion to EPSG:4326 using longitude first gives (−61.19044329°, 14.80724693°). From V01 this is 2.5728 km at azimuth 262.188° on WGS 84. The local gallery draws a ring from the back-projected eight-decimal coordinates. Decimal precision permits replay.

* The largest fitted tick residual is 3.51 m east–west, with no north–south residual to the tabulated precision. Holding out one entire tick at a time gives up to 10.54 m at the omitted tick. These tests share the source graticule. The combined nine pairs of two-tick fits move any H or B centre by at most 8.91 m. H01–H04 and H23 are outside the interior control rectangle, as are the reference symbols D01 and D07.
* The printed 10 km bar from the centreline of its end strokes spans about 633 px, corresponding to 10.005 km from the fit. If the alternating black and white map border transitions are used as control centres instead, their individual displacements relative to the preferred fit reach 55.32 m. A new least-squares solution on those edges moves the H and B positions by at most 25.17 m. The residuals alternate sign with ink direction.
* A half-pixel shift on both axes would change a point by 11.18 m. Replacing each coloured circle's pixel centroid by its fill bounding-box midpoint changes H or B points by at most 9.64 m. The independent native reader's integer UTM placements differ from ours by ≤0.63 m. The approximate **22 px outer radius** (as at H01 and H03) covers 348 m on the ground. This footprint describes what a human sees. It is neither a statistical error model nor a guarantee that the original station lies within the symbol.
* V01 is a triangle. Its fill centroid gives E697288.582, N1638163.534 or about **14.8104° N, 61.1668° W**. Its fill bounding-box centre is 203 m farther north. The centroid is 20 m from the nominal modern IGN volcano location. The 1902 crater, 1902 and 1929 domes and the modern summit may refer to different locations. A source marker should carry explicit alternative vent assumptions in any fit.

## Checks independent of the graticule

[IGN source and tide assumptions](../../sources/martinique-2026/README.md) · [Historical changes to the coast](../martinique-2026/README.md) · [Predeclared profile diagnostic](SHORE.md)

All 26 H and B centres plot on the land side of both modern IGN limits. H11 lies just 6 m inland and B03 36 m inland. **Thirteen** footprints could reach the coast at the illustrative 348 m radius. These are H01, H02, H03, H05, H09, H10, H11, H12, H14, H19, H21, H23 and B03. GSHHG full resolution instead places H01 250 m offshore and H05 227 m offshore, whereas IGN places them 41 and 294 m inland. The median absolute difference in signed full-resolution versus IGN high-water distances is 667 m. The deposited positions remain as digitized.

The seven diamonds and capital star offer an independent check on **feature interpretation**. Modern IGN names for inhabited places can refer to extensive districts. Their offsets from the cartographic symbols span 135 m to 5.48 km. The present-day public town halls are 79 m to 1.89 km away. For Saint-Pierre the offsets are 449 and 208 m respectively. For Sainte-Marie they are 5.48 and 1.32 km. Three diamonds lie just outside the modern shoreline. These labels cannot serve as geodetic control points. The airport pictogram has no identified reference pixel in the figure.

## Spatial support and unresolved identities

WGS 84 distances and true azimuths from V01 use the unrounded projected points. [Registration](registration.json) tabulates the largest circular gap, including wraparound, from the azimuths rounded to 0.001°. The bins are descriptive. Their endpoints are lower-inclusive and upper-exclusive.

| Radius from V01 | Historical markers | Largest unsampled azimuthal gap |
| --- | ---: | ---: |
| 0–5 km | 2 | 335.2° |
| 5–10 km | 7 | 135.6° |
| 10–20 km | 5 | 250.1° |
| 20–40 km | 8 | 308.9° |
| 40–60 km | 1 | 360.0° |

Across all distances the largest gap is only 85.9°. Pooling radii would hide how little information constrains the proximal and distal sectors. H06 (70 cm) and H07 (34 cm) dominate the proximal evidence. The closest H–H pair, H08 and H09, is 802 m apart. No automatic merge follows from the drawing. B01, B02 and B03 lie approximately 5.12, 4.16 and 2.28 km from their nearest historical estimates respectively. The eastern pair is in a particularly poorly sampled sector. Comparing those sections directly to the nearest historical thickness would conflate position, coverage of eruptive phases and preservation. Reuse as an independent test would first require resolving lineage and exposure chronology.
