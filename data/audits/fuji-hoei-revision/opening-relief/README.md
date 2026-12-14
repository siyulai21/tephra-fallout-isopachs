# Can the position of the proposed Hōei opening be reproduced?

**Yes for the symbol. The vent interpretation is still a hypothesis.** Matching relief to a second elevation dataset places the star in [Baba et al. (2022), p. 353, Fig. 1c](https://doi.org/10.18940/kazan.67.3_351) at **138.7488° E, 35.3406° N**, about 4.7 m from the [GSI registration](../baba-2022/README.md). The largest difference across the 13 corresponding symbols is 5.73 m. The star is about 720, 224 and 700 m from the reconstructed centres of craters I, II and III, respectively. A choice among these sources can matter far more for proximal distance than a small change in map registration.

![Two equal-axis plans at different scales. The nearest crater centre is 224 m from the inferred opening. Estimates of that single symbol from two relief products and six regional refits differ by metres.](origins.png)

Use the inferred opening as one candidate for **Ho-Ia**. Keep the three crater alternatives for sensitivity checks. Evidence about wood, stratigraphy, crater growth and layer correlation is needed separately. There is no measurement of an active vent at this coordinate. In particular, no correction to the position of a preserved exposure makes a younger bed an observation of the first fallout.

## Independent route to the coordinates

The two analysts used the same published map, with separate terrain products, brightness models and search origins. An exploratory Copernicus fit used a manually read star at (608.7, 1941.5) and gave 138.748846° E, 35.340594° N. The comparison here uses the same [pixel centroids](../../../sources/fuji-hoei-revision/baba-2022/localities.csv) for both solutions, including (608.38, 1941.13) for the star. A difference in picking is thus separated from a difference in the fitted transformation. The GSI symbol coordinates do not enter the terrain search. The three crater centres are independently derived from mapped rims and have no pixel picks in this test.

* Read the 1 arc-second Copernicus GLO-30 **surface** grid, posted at points. Approximate local east and north spacing by WGS84 geodesic distances at 138.7495° E, 35.3392° N. Use the printed 359 px per kilometre as the starting scale. Search translation offsets up to about 900 m in both directions around this initial point. No target landmark coordinate residual enters the objective.
* Use the native grayscale image. Sample every tenth pixel over columns 15–1739 and rows 1455–2604. Exclude the legend, restrict tones to the open interval (36, 232) before smoothing, and require retained Gaussian weight over 0.72 at a width of five pixels. Subtract the 40-pixel mean from the five-pixel mean and clip differences at ±55. The [implementation](../../../../benchmarks/pacific_opening_relief.py) fixes all windows, grid conventions and boundary checks.
* The five elevation features are two differences of Gaussian means and local changes in slope angle, east gradient and south gradient. First maximize the norm of five separate masked correlations. Then minimize one minus the correlation of the local grayscale contrast with its least-squares prediction from the five features. Fit translation, orientation-preserving similarity and affine maps separately. Report the similarity result as in the GSI analysis. No coordinates or elevations from a chemistry table, KML station, or crater rim enter this fit.
* Repeat the similarity fit on each side of three cuts in approximate map coordinates. Split at northing zero, easting 600 m and radius 1,200 m from the initial star pick. Reuse the whole-map coarse starting translation. Apply the fitted slopes and location to the unused region and compute its correlation without refitting. These are spatial sensitivity checks with shared preprocessing and initialization. Neighbouring pixels, smoothed relief and the two elevation products may share information.

## What changed under those checks?

[Fit summary](fits.csv) · [All positions](symbols.csv) · [Coefficients and digests](alignment.json) · [GSI symbols](../baba-2022/symbols.csv)

With 15,626 retained grid locations, correlation rises from 0.7030 under translation to 0.7794 with a similarity and 0.7802 with an affine map. Fixing scale and orientation can move peripheral symbols by about 51 m from the full similarity solution. The affine map moves no symbol by more than 2 m. Regional similarity fits move the star 3.5–9.3 m and the largest change for any symbol is 12.24 m. Correlations on the complementary parts are 0.734–0.828. The reference surface elevation at the star is about 2,471 m, compared with about 2,469 m on the GSI model.

These displacements characterize registration sensitivity. They do not bound uncertainty in the cartography, a later change in terrain, vegetation bias in the surface model, the inferred star's location on the original map or the history of activity. Both calculations share the same geological interpretation on the same figure. A nearby pair of coordinates still requires an independent check of section identity.

## Replay

The following checks start at the saved transform coefficients. They recompute the two tables, all 117 symbol positions and the figure geometry. Native relief, coefficient estimates, correlations and surface heights require the source replay below.

~~~sh
python -m benchmarks.pacific_opening_relief --verify
python -m pytest -q tests/test_pacific_opening_relief.py
python -m benchmarks.pacific_opening_plot /tmp/hoei-origins.png
~~~

Supply the authorized [2022 PDF](https://www.jstage.jst.go.jp/article/kazan/67/3/67_351/_pdf/-char/ja), Poppler `pdfimages` and the original [GLO-30 tile](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N35_00_E138_00_DEM/Copernicus_DSM_COG_10_N35_00_E138_00_DEM.tif). The PDF, decoded image, tile, point picks and GSI coordinates have separate SHA-256 checks. Refit the maps with

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pacific_opening_relief \
  --paper /path/to/2022.pdf --dem /path/to/tile.tif --verify
~~~

For an entirely new result replace `--verify` with `--build --output /path/to/empty/directory`. The native check requires the same starting maximum, counts and transform classes. It permits absolute numerical differences of 0.00003 in correlation, 0.25 m in transformed planar positions and 0.2 m in surface height. Those thresholds concern numerical replay only. No original raster or paper is included.

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. See [licence, article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf). Crater centroids use the [GSJ source and rim interpretation](../../../sources/fuji-holocene/README.md). The comparison uses project readings from the [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/development/ichiran.html).
