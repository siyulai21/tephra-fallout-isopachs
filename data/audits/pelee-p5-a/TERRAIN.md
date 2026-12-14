# What do modern heights tell us about Pelée P5 site locations?

**The two marks for site 229 fall on relatively high ground. The published radius reaches a different valley.** At the Fig. 2 map centre modern ground is about 59 m above the Martinique datum, compared with a reported 10 m. Within 175 m the nearest mapped channel is the Rivière Capot. Moving out along the same grid direction to the published 9.4 km reaches the Rivière Rouge at about 17 m. That is a plausible alternative to investigate. It does not justify moving the sample, assuming a 10 m exposure or changing the recorded thickness.

Two further warnings survive a broader search. **194** (Unit A) and **232** (Unit B) have ground heights compatible with their respective tables somewhere within 500 m. At neither does any such node also match the published range to within 50 m of the modern reference. An incorrect distance, mistaken symbol, displacement for readability, older relief, different field and map datums or imprecise measured altitude could contribute.

[Plan before station heights](TERRAIN-PLAN.md) · [Sources, dates and licence](../../sources/pelee-p5-a/TERRAIN.md) · [Range check](RANGES.md) · [Twelve samples](../../sources/pelee-p5-a/table-s1.csv) · [Rebuild script](../../../benchmarks/pelee_p5_terrain.py)

![Three maps of height and range compatibility with a comparison of terrain and radar surface heights relative to Table S1 at all twelve stations](terrain-comparison.png)

The maps focus on the three sections failing the joint test at 175 m in the Fig. 2 ground model. The chart shows all twelve at that scale. These modern comparisons assess consistency of the reported locations. Neither elevation product measures a tephra bed or identifies its depositional process.

## Comparison fixed before station extraction

The [exploratory design](TERRAIN-PLAN.md) was written after the [distance analysis](RANGES.md), the shoreline review and an initial IGN API query away from the marker centres. It is a targeted investigation of known concerns. The design is preserved for audit. It was not a blinded confirmatory test. All twelve published Table S1 rows are retained, including the sole B sample. This subset was collected for grain-size work and does not exhaust the mapped sections.

* For each station take the two independently registered map coordinates labelled `anchor` in [range-positions.csv](range-positions.csv). Use horizontal WGS84 / UTM zone 20N distances in metres, with the fixed [IGN modern summit reference](range-checks.json) at approximately 697305 E, 1638152 N. For each map test both the original centre (`map`) and the point on the ray in that grid direction at exactly the printed radius (`ray`). The 48 [probe centres](terrain-centres.csv) are alternatives. They are neither independent observations nor refinements of the positions. The maps can share source errors. The modern summit can differ from the original P5 vent or the reference used by the authors.
* Use complete closed disks of 50, 175 and 500 m for all probes. The 175 m choice spans the approximate symbol radii of 169 and 148 m on the two plates. Compare the nearest eligible node, in-disk height range, linear-interpolated deciles, median and counts. For printed height `h` a node qualifies if its modern height is within ±10 m of `h`. Range qualification requires its horizontal distance from the reference to be within ±50 m of the printed distance. A joint match requires **one node** satisfying both conditions. A target-bearing match alone is insufficient. The 10 m threshold is a deliberately tolerant screen. The 50 m radial threshold tests a nearest-0.1-km rounding convention. Neither estimates measurement uncertainty or models coordinate errors.
* Treat uncorrected Martinique 1987 normal heights in the IGN digital terrain model and EGM2008 heights in the radar digital surface model as separate comparisons. The paper's altitude datum, instrument, surveyed point on an exposure and relation to local ground are unspecified in Table S1. No cross-datum correction or site-specific offset was estimated. The common procedure preserves raw disagreement and cannot assign residuals to one cause.
* Keep high-water land nodes from the [modern IGN shoreline](../martinique-2026/README.md). Retain low-water counts as checks. The 2010 terrain, 2011–2012 radar source interval and 2026 hydrographic edition describe different surfaces and times. Buildings, trees, channel changes, river terraces, steep banks, cuts, vertical faces and sediment movement matter. No temporal interpolation or slope correction was made.

## Site 229

| Quantity | Fig. 2 map | Fig. 2 ray | Fig. S1 map | Fig. S1 ray |
|---|---:|---:|---:|---:|
| Distance from map mark (m) | 0 | 420 | 0 | 416 |
| Inland from high line (m) | 1260 | 905 | 1268 | 909 |
| Nearest mapped river | Capot | Rouge | Capot | Rouge |
| Offset to that river (m) | 167 | 14 | 177 | 1.5 |
| Nearest ground height (m) | 59.1 | 17.0 | 54.5 | 15.8 |
| Minimum ground within 175 m (m) | 24.7 | 14.1 | 25.1 | 14.1 |
| Nearest radar height (m) | 62.6 | 17.7 | 62.6 | 17.7 |
| Minimum radar within 175 m (m) | 31.1 | 17.7 | 31.1 | 17.7 |
| Nearest qualifying ground height within 500 m, offset (m) | 240 | 0.9 | 232 | 1.1 |
| Nearest qualifying **joint** ground node, offset (m) | 371 | 0.9 | 366 | 1.1 |
| Nearest qualifying **joint** radar node, offset (m) | 375 | 8.1 | 370 | 10.3 |

The ray construction makes the range match near its centre almost automatic. Its useful information is the separate change in ground and surface height. At Fig. 2, **248 of 312** ground nodes in the 50 m ray disk satisfy both tests, versus **zero of 311** around the marker. The corresponding surface counts are 6 of 8 and zero of 9. The heights at both ray centres still exceed 10 m. Even the lowest ground within 175 m of each ray exceeds 14 m. No data establish the absolute height at the original exposure. In the figure, an additional dark green patch toward the north illustrates why matching both tolerances need not identify a unique site. The mapped line labelled Rivière Rouge can run through plausible terrain without being the actual sampling locality.

## Evidence from all twelve stations

Each cell gives the number of stations with any node satisfying the height test, followed by the number with a joint match. Both maps give these same counts. Results for the two maps differ at individual nodes. The denominator is twelve in every cell.

| Radius of comparison | Ground, map | Ground, ray | Surface, map | Surface, ray |
|---|---:|---:|---:|---:|
| 50 m | 7 / 7 | 9 / 9 | 6 / 6 | 7 / 7 |
| 175 m | 10 / 9 | 11 / 10 | 9 / 7 | 10 / 8 |
| 500 m | 12 / 10 | 12 / 10 | 12 / 9 | 12 / 9 |

At the nearest eligible ground node six map centres and five ray centres meet the ±10 m test. Across the twelve, median absolute differences at these nodes are 13.9 and 14.3 m for Fig. 2, 13.5 and 14.8 m for Fig. S1. Thus the improvement at 229 cannot justify routine relocation along a ray. For radar the corresponding counts are five and five, with median absolute differences of 19.3 and 13.1 m on both maps. Wider disks and finer grids allow more opportunities for a height match. Fractions of qualifying nodes are descriptive and cannot be treated as station probabilities.

At 194 the printed 280 m exceeds both centre readings of 240.9 m. Maximum ground within 175 m is 258.3–259.1 m. A qualifying height first appears about 250 m away. At 232 the printed 44 m contrasts with about 63 m at the centres. Just eight of the Fig. 2 ground nodes and six of the Fig. S1 nodes are within tolerance at 175 m. The stars and adjacent circles require checking against field context. The distinct unit and its greater-than sign at 232 remain explicit. No RGE ALTI® or radar node in 500 m of either mark or either corresponding ray qualifies jointly at either station. This conclusion is conditional on this modern reference and height comparison.

## How much of the contrast comes from sampling each product?

The two sensors differ independently of their horizontal sampling interval. Only radar nodes flagged as unedited, unfilled, non-water and finite are retained on IGN land. On the twelve 175 m Fig. 2 disks the median **within each disk** of radar minus matched ground ranges from +0.58 to +3.28 m. The median of those twelve medians is +1.94 m (Fig. S1 +2.00 m). It is not a datum correction. Each pair uses the nearest native 5 m node to the retained one-arcsecond radar node, with ties rounded north or east. Both points must be inside the disk and on high-water land. Native nodes must have a valid height. Test distances and heights at each actual node, with no interpolation. No two selected radar cells match the same native node within a disk.

At 175 m on either map the paired ground subset finds a matching height at nine and a joint match at eight, compared with ten and nine on the full ground lattice. The paired surface values yield nine and seven. This isolates a change due to sampling and masks, without making the comparison a physical calibration.

Across the 144 station disks, counting repeated and nested cells separately, 1,707,833 native opportunities all lie on land, have height values and fall in IGN source class 1. Radar has 46,442 opportunities, with 4,450 removed by the flags. Of 41,992 eligible surface records 41,854 have eligible native partners. All retained station HEM values are available. The [source notes](../../sources/pelee-p5-a/TERRAIN.md) distinguish radar noise statistics, absolute height accuracy, terrain provenance classes and geographic spacing.

## Channel and shoreline controls

For every centre, find the closest point on each high and low shoreline, the nearest polyline part among all streams, and the nearest among those with a toponym. Use EPSG:5490 distances to the line segments. A tie within one micrometre is counted and the first minimum in source order retained. Examine both ends of that same part. An end within 50 m of the high line is a **candidate** mouth. A tributary, branch, disconnected part or inland end need not have one. Do not infer flow direction. Reproject each candidate mouth and each closest feature point to EPSG:32620 and apply the same eligibility rules in 50 m disks. Deduplicate identical coordinates across the 384 contextual queries and endpoints, leaving 70 evaluated locations. Nearest high-water land nodes around a low-water line can be some distance inland.

At the Fig. 2 map hypothesis, the nearest approach to the Capot is on part 13 of 13 of record 2. Its nearest ground value is 26.1 m (control C043). At the ray, the Rouge (record 1892) is at 15.6 m (C047). The nearshore ends of those parts, C044 and C012 respectively, lie within 3.2 and 11.6 m of the high line and both reach the low line. The nearest eligible ground nodes there are 2.9 and 2.2 m at offsets of 6 and 14 m from those ends. The lower values near either outlet do not assign the site to a mouth. The nearby high-line and low-line controls at the Fig. 2 centre give 8.1 and 3.7 m respectively (C041, C042). A steep shoreline can place elevated terrain very close to the sea.

Across the **14** distinct nearest high-line controls, nearest ground values range from 0.9 to 25.9 m (median 1.9). For **13** low-line controls the range is 0.4–15.2 m (median 1.8), and at **seven** candidate mouth positions 0.9–12.4 m (median 2.2). These sets overlap. Radar has no eligible cells at C026, C028, C032 and C033. Among the remaining 12, 11 and six controls the radar medians are 6.6, 9.2 and 6.4 m respectively. The high-water mask, terrain slope, surviving cells, vegetation, water editing and date differences preclude equating any of these values with a measured tide or vertical datum offset.

## Audit files

* [Centres](terrain-centres.csv) give the 48 projected hypotheses, source unit, printed altitude and radius, signed radial discrepancy and distance from each original symbol. [Features](terrain-features.csv) retains the source record, part index, distances, names, line length and end status. Blank probe IDs indicate ends that fail the mouth screen. A positive signed waterline distance is inland. Offsets and metric coordinates are retained to additional decimals for replay.
* [Coverage](terrain-masks.csv) gives native (`_5`) and radar (`_30`) opportunity counts, high and low masks, classifications unique to one mask, invalid nodes before masking and on high-water land, and final counts. Entries such as `1=311` are code frequencies. HEM summaries use the retained surface sample. Differences are radar minus ground across the matched pairs in that disk. [Height summaries](terrain-levels.csv) give all four methods, including the matched subsets, at 214 apertures. `first_height_m` and `first_joint_m` are distances from each centre. Blanks indicate no eligible node, no qualifying match or no station target at context locations. Empty controls are retained.
* [Machine summary](terrain-checks.json) covers all combinations and lists digests. The [plot script](../../../benchmarks/pelee_p5_terrain_plot.py) reproduces the map on the 5 m grid, 227 × 227 nodes per panel, using each nearest central node. Bins for ground minus reported altitude are below −40 m, −40 to below −10 m, ±10 m, above +10 to +40 m and above +40 m. Joint matches take precedence. The two purple lines are the edges of the range band. River records 2056, 2, 1892 and 425 are clipped to the panels. Their selection for display does not affect the search. All three native disk counts per panel are checked against the independent station export.

See [source replay](../../sources/pelee-p5-a/TERRAIN.md) for the two audit commands. To check the archived image use `python -m benchmarks.pelee_p5_terrain_plot --verify`. Supply `--upstream "$work"` for a full rerender. Image hashes can depend on font and rendering libraries.

© IGN, RGE ALTI® D972 2015 and BD TOPO® D972 June 2026, Licence Ouverte 2.0. [Full terms and notices](../../sources/pelee-p5-a/TERRAIN.md#terms-for-copernicus-derivatives) apply to all derived data and graphics.

> produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved

> The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30
