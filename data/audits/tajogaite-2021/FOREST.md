# Forest plots and potential repeat observations

[Field audit](README.md) · [Medina Fig. 1](figures/medina-fig1.jpg) · [Numbered panels and cards](figures/medina-cards.svg) · [JPEG preview](figures/medina-cards.jpg) · [Source inventory](literature.csv)

Two ecological papers preserve **18 plot labels** in figures. They provide useful evidence of coverage, possible station reuse and inconsistent definitions of distance. They add no independent thickness likelihoods. The candidate lists below are separate from the 584 entries in the field ledger.

## Six mapped plots

[Medina et al. (2025)](https://doi.org/10.1111/jvs.70045) monitored 30 × 30 m quadrats every three months from eruption end. Their nursery experiment used homogenised material at nominal treatment depths. Keep those categories separate from the blue symbols on Fig. 1. No protocol for measuring an individual total with both bed contacts or site-specific dates is attached to the symbols. The field methods describe a cline south from the crater, although two of the plotted points are northeast of it.

| Fig. 1 | Printed cm | Category cm | Calculated radius and azimuth | Nearest likely direct survey site | Reading decision |
|---|---:|---:|---|---|---|
| M01 | 49.5 | 45 | 1.499 km, 37° | S225, 214 m, 52 cm | Keep printed decimal. Independent measurement unclear. |
| M02 | 75 | 75 | 0.824 km, 40° | S253, 171 m, 130 cm | Large difference from local raster and sampled values. |
| M03 | >150 | 150 | 0.156 km, 167° | S263, 276 m, 136 cm | Possible class or lower bound close to cone. Surface and method unresolved. |
| M04 | 12 | 10 | 1.954 km, 158° | S338, 13.8 m, 12 cm | Likely shared station or within-plot observation. |
| M05 | 6 | 5 | 4.136 km, 169° | S343, 16.4 m, 6 cm | Likely shared station or within-plot observation. |
| M06 | 1 | 1 | 6.642 km, 169° | S346, 17.0 m, 1 cm | Likely shared station or within-plot observation. |

[Plot ledger](medina-plots.csv) · [Local source-raster check](medina-idw.csv) · [Vent controls](medina-controls.csv) · [Terrain matches](medina-terrain.csv) · [Fitted axes](medina-registration.json)

M02 and M03 also lie within about 52 and 45 m of inferred elevation-difference samples S439 and S458. At M01 and M02 the 41 × 41 cell windows (82 m wide) on the deposited Shatto raster range from 52.11 to 62.81 and 139.61 to 167.22 cm, respectively. Neither contains the printed value. M03 spans 154.12–232.32 cm, consistent with a lower bound. The southern three windows include their labels to centimetre precision. The raster provides a **dependency check**. The map is too coarse to infer pits from a match or to replace a label that disagrees.

### Reconstructing the figure coordinates

The 2079 × 1450 JPEG is the original embedded Fig. 1 image. Pixel coordinates have their origin at the upper left pixel centre, x to the right and y down. The [reconstruction](../../../benchmarks/tajogaite_forest.py) measures the bright green vent centres and blue plot centres around the recorded seeds. No depth, stated radius, field position or IDW value enters the plot registration.

1. Identify 11 green centres in the order of the [Copernicus MONIT63 vent features](../../sources/tajogaite-2021/emsr546-vents.csv). Fit easting and northing separately against horizontal and vertical pixels in UTM 28N. Leaving out each control in turn gives errors of 1.93–15.46 m. All controls are proximal. The narrow footprint makes extrapolation towards M06 particularly sensitive.
2. Compare the underlying relief with a hillshade made from the pre-eruption GLO-30 elevation model. Warp to the initial geometry, compare 30 non-overlapping 158 × 158 pixel windows and search integer offsets ±17 px in each axis. Use the difference of Gaussian-smoothed log intensity at 2 and 8 px, scaled by local RMS at 12 px. Retain 21 matches with normalised dot product ≥0.50 and peaks strictly inside the search window. Refit the two linear axes to those displacements. A 30 m source grid still limits accuracy.
3. The resulting scales are 9.140 and 9.138 m per pixel. Using the adjusted axes moves the six centres 5–32 m from the vent-only solution. The printed 0–15 km bar spans about 436 px, or 3.985 km at the recovered scale. The island overview uses another scale. Neither that bar nor the ambiguous final legend class establishes a measurement.

For example M04 at (589.13, 884.98) projects to about 220567 E and 3166591 N metres. S338 is 220560 E and 3166579 N. The difference is small relative to the quadrat and the roughly 14 px marker. Six-decimal coordinates in the ledger retain the calculation for checking. They carry no implied GPS accuracy.

## Twelve more plots and the distance reference

[Guerrero-Campos et al. (2025), Fig. 1, page 3](https://www.nature.com/articles/s41598-025-23807-0.pdf#page=3) · [Reading ledger](guerrero-plots.csv) · [Distance diagnostics](guerrero-linkage.json)

The original 2008 × 1419 px figure has a table alongside an oblique view. Reading the table avoids misinterpreting the relative marker sizes and perspective. Each row in the ledger gives the table row, pixel centre, printed radius and depth. CR1 is partially hidden. The methods describe twelve 30 × 30 m plots sampled monthly in 2022 and quarterly in 2023, cite Shatto et al. as reference 36 and refer to Fig. 1 for thickness. The data statement offers records on request. It does not supply a second direct measurement protocol.

- CR1–3 report >150 cm at 0.0, 0.1 and 0.4 km. Leave all three as unresolved lower labels. The near-crater surface and distance datum matter at this scale. A printed zero radius cannot locate a 30 m plot exactly at a vent.
- Volcán de San Juan (VS) reports 17 cm at 1.5 km. The name and sole radius are insufficient to geolocate the plot. No exact station correspondence was established.
- LE, HS, LC and FC1–5 in reported order have the same depths as S338, S335, S339 and S342–346. Three are also the likely M04–M06 matches. Of 481 Shatto positions only S331–346 have both UTM coordinates integral to 1 μm. All eight proposed matches fall within that block. This supports a shared coordinate source. It cannot establish who took a measurement or when.

The eight proposed matches give WGS84 ranges **116–199 m larger** than the printed radii from the effective vent (RMS 156.1 m). No single MONIT63 vent does better than 111.7 m RMS. In contrast, all eight round to the printed 0.1 km when measured from M03, the separate near-crater plot above (RMS 24.1 m, largest absolute discrepancy 42.4 m). A constant 154.2 m subtraction from the principal ranges also suffices. A least-squares origin about 112 m east and 139 m south of the effective vent gives 22.8 m RMS and up to 53.2 m when the checked radius is excluded. All are exploratory consistency checks **conditional on the eight links**. Similar bearings make an origin poorly constrained across the transect. The observations suggest a common plot or crater-edge reference. They do not justify moving the eruption origin.

Even using all eight proposed links as controls, a simple independent x and y axis fit of image pixels to UTM retains residuals of 59–309 m. An oblique scene has perspective and terrain displacement. No planimetric coordinates for the four unresolved rows were extracted. The [local verification command](../../../benchmarks/tajogaite_forest.py) accepts `--guerrero-pdf` to check the PDF hash, native figure bytes and yellow marks in memory. It writes no derivative figure. With `--medina-pdf` it also checks the embedded Fig. 1 JPEG against the tracked edition. The [source and licence notes](../../sources/tajogaite-2021/README.md) cover the map and relief layers.
