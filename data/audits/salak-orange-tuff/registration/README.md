# Why the two printed grids do not place the same features together

The coordinate ticks of [Harpel et al. (2019), Figure 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) fit each frame closely after removing one outlying tick. Yet the graticules place **zero of 46** located lithic marks within 75 m of a distinct field dot in the thickness panel. Registering the terrain under each map independently places **32 of 46** there. We therefore use the terrain solution as the working map registration. The frame solution remains a shared alternative across each panel.

[Source, attribution and image identity](../../../sources/salak-orange-tuff/README.md) · [Fitted transformations](coefficients.csv) · [Held-out errors](validation.csv) · [Cross-panel checks](../marks/alignment.csv) · [Reproduction](../../../../benchmarks/pacific_salak_registration.py) · [Tests](../../../../tests/test_pacific_salak_registration.py) · [Hashes](receipt.json)

## The frame and the scale bars

The paper supplies geographic ticks and no explicit map datum or projection here. Assume WGS84, with a north-up UTM zone 48S map (EPSG:32748). Use the full, unrotated RGB image with the upper left pixel centre at (0, 0). Edge ticks each constrain **one** coordinate. For each [frame measurement](../../../sources/salak-orange-tuff/frame.csv), check the tick centre against the dark print on a row or column inset from the edge. The picked intersection lies on the frame itself. The south latitude degrees and minutes are both signed.

Fit x and y scales and two origins by least squares, minimizing transverse differences between printed and inverse-projected coordinates in degrees. For this fit and the following tick residuals use 110,600 m per degree for both axes. The common conversion approximates the local scale within about 1%. The [individual residuals](graticule.csv) include the unfiltered fit, a screened fit and predictions withholding each tick in turn. S1 on panel a is the only gross outlier. Its 106°35′ E tick at (438.5, 1277.5) falls 382.77 m west of the prediction from the other ticks. The full fit includes it. The working graticule and downstream terrain searches omit it.

| Panel | Retained ticks | Fitted transverse RMS, m | Leave-one-out RMS, m | Maximum withheld, m |
|---|---:|---:|---:|---:|
| a, deposit thickness | 19 of 20 | 8.67 | 10.90 | 21.75 |
| b, maximum lithic diameter | 18 of 18 | 8.84 | 12.20 | 28.30 |

The [scale bars](bars.csv) present a separate problem. Both say 10 km. The end-to-end lengths on the ellipsoid are 9.876 and 13.655 km under the screened graticules, or 9.907 and 13.483 km after terrain registration. The second bar disagrees with both. Forcing that bar to be correct would also contradict several distributed longitude ticks. The replay preserves the measured endpoints.

## Independent terrain registration

Match the underlying hillshade to [Copernicus GLO-30](../../../sources/salak-orange-tuff/README.md#independent-geographic-control) using 63 and 54 windows, respectively. The paper used a different surface from digitized 25 m contours. Terrain texture, vegetation, shading and later surface changes can all limit the match. None of the site picks, lithic diameters, thicknesses, ages, vent centroids or inter-panel coincidences enter the calibration.

1. Use 157 × 157 pixel windows on a regular 166 pixel grid. Keep every window, including flat or poor matches. Suppress colour, black ink and pure white using the implemented luminance and channel checks. Difference the 0.65 and 8 pixel Gaussian smooths, with separate normalization for valid coverage. Clip to ±30 gray levels and mask the edges of the excluded regions.
2. At each window, use the screened graticule to approximate the local relation between pixel steps and the one-arcsecond surface postings. The GeoTIFF tie point (106° E, 6° S) is a **point** posting. Interpolate heights bilinearly, smooth by 1.25 pixels, form a northwest illumination proxy from the row and column gradients and subtract an 8 pixel smooth. The expression uses a nominal 30 m spacing in its gradient scale.
3. Search integer offsets of ±39 pixels on each axis. Maximize the normalized dot product with the printed texture over the window. Fail on any best offset at the search boundary. [Local peaks](../../../sources/salak-orange-tuff/relief-windows.csv) span +1 to +6 pixels east and 0 to +5 down on a, +3 to +20 east and −9 to −1 down on b. Median scores change from 0.151 to 0.809 and −0.016 to 0.798, respectively. These scores describe local alignment, with search over multiple offsets. They are not significance levels.
4. Regress each signed offset on an intercept and the two native pixel coordinates. Apply the fitted displacement field before the graticule transform. The resulting affine scales are nearly equal on each axis, about 31.76 m/pixel on a and 29.63 m/pixel on b. The mapping can move all nearby field points together.

**Spatial validation.** Withhold each contiguous third of the window grid along each axis, removing the next strip on either side from training as a guard. The minimum training to test separation on that axis is 332 pixels, exceeding the width of a 235 pixel search patch. Refit the affine correction using retained windows. Predict the omitted positions and compare with each window’s own local peak. The target is **horizontal distance in UTM metres**. The test measures how well a single correction transfers across the image, conditional on the chosen surface and local matcher. The nominal 1 pixel offset search step alone is about 30 m. These errors measure neither vertical discrepancies nor the accuracy of field coordinates.

| Panel | Frame RMS, m | Terrain RMS, m | Held-out terrain RMS by region, m | Worst omitted location, m |
|---|---:|---:|---:|---:|
| a | 136.29 | 14.72 | 14.64–41.03 | 69.03, north |
| b | 421.66 | 15.85 | 14.77–29.48 | 45.58, south |

Frame and terrain RMS in the first two columns use all windows. The east, west and central withholding tests share observations with the north, middle and south tests. They give two checks per location, with no presumption of independent replication. See [all residual vectors](windows.csv). In the [marker ledger](../marks/positions.csv), A001, A055, A108, B011 and B028 lie outside the rectangle of window centres. A108 is the single such measured thickness or limit in the working survey.

## Worked positions

Apply the [terrain rows](coefficients.csv) as `E = east0 + east_x × x + east_y × y` and `N = north0 + north_x × x + north_y × y`. Use the UTM inverse transform in longitude, latitude order. These are representative calculations for two nearby but independently placed marks.

| Mark | Native pixel centre x, y | Easting, northing, m | Longitude, latitude, ° | Printed quantity |
|---|---|---|---|---|
| A082 | 1064, 986 | 694489.231, 9249308.689 | 106.7598115, −6.7882269 | 140 cm deposit |
| B043 | 1110, 2449 | 694504.719, 9249335.593 | 106.7599508, −6.7879831 | 2.1 cm maximum lithic |

The two marks differ by 31.04 m. The nearest Table 4 soil coordinate SK12-43 lies 34.02 and 19.09 m away respectively. This does not identify the soil sampling exposure uniquely. A typical isolated dark dot covers 11–12 pixels on a and 10–11 on b, around 350–380 and 300–330 m across. A centre can be read more finely than this footprint. Original drafting offsets, marker overlap and displacement from the actual exposures remain unknown. Decimal places permit replay.

The [mapped source features](features.csv) use the centres of colour masks, with extrema of the southwest crater mask as alternate locations. For panel a the orange fill covers 1,968 pixels, centred at (955.142, 714.114), giving 106.7282584° E, 6.7102770° S. The independent b solution for the same feature differs by 79.5 m. Differences in source geometry can exceed the alignment error. The printed polygon, its coloured edges and the smaller Cibeureum and Kawah Ratu symbols are hypotheses about the vent region. They do not locate a unique eruption point.

## Reproduce

From the repository root, installed dependencies suffice to refit the frame, use the archived local offsets and recompute the spatial diagnostics, positions and cross-panel tests.

```sh
python -m benchmarks.pacific_salak_registration --verify
python -m benchmarks.pacific_salak_marks --verify
python -m pytest -q tests/test_pacific_salak_registration.py tests/test_pacific_salak_marks.py
```

Supply the [original PDF and surface tile](../../../sources/salak-orange-tuff/README.md) to repeat the extraction with Poppler and all 117 local searches. A different tile version or a peak offset change stops verification. The unrounded scores must agree within 0.00001. Omit `--verify` and set `--out` to a fresh directory to write diagnostic outputs separately.

```sh
python -m benchmarks.pacific_salak_registration --verify --paper /path/Harpel2019.pdf --dsm /path/Copernicus_DSM_COG_10_S07_00_E106_00_DEM.tif
```
