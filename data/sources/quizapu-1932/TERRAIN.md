# Quizapu historical map tests

Extension of [READING](READING.md). Both readers have locked initial
records and compared Hildreth and Drake (HD) Fig. 8 thickness labels.
The companion panels have now been read for geographic context.
I have looked at the topographic sketch (HD Fig. 2b), the GVP feature
catalogue, dimensions and metadata of the terrain products and relevant
PROJ transformations. I have not looked at elevations in these grids,
tried aligning the maps to them or assessed their location errors.

## Controls for Fig. 8

* No separate station symbol consistently accompanies the thickness
  labels. Use their approximate centres in the native frame, keep
  reader-to-reader offsets, and compare the other two panels by fitting
  the graticule before matching their labels. A distinct numerical label
  in the companion need not be a counterpart and a close pair need
  not be the same site. Include a threshold sweep from 0.25 to 2 km,
  nearest and second-nearest distances and mutual matches. Do not
  infer confidence intervals from those distances.
* Use separate linear longitude and latitude from printed ticks, both
  unskewed and allowing first-order cross-terms. The short longitude ticks
  at the foot of the upper panel extend into its neighbour. Include
  top-only calibration. Report residuals, control scale, bar lengths and
  panel displacements against shared vent, river, lake and peak landmarks
  read before inspecting the terrain.
* Treat unshifted WGS 84, SAD69 and PSAD56 as competing interpretations.
  Use Chilean 32–36°S SAD69 and 26–36°S PSAD56 three-parameter
  transformations, with the continental PSAD56 solution as a check.
  Applying any Chilean transformation at Argentine sites is diagnostic
  only. Test the UTM zone 19S grid-north alternative with geographic
  ties, especially where the original map origin is uncertain.
* Compare HD Fig. 2b relative landmarks on its own printed scale and
  north arrow, starting at the 35°45′ S, 70°45′ W cross. Allow that
  schematic placements, the scan and reprinting distort the product.
  Evaluate common landmarks with Fig. 8 and independent terrain.
  If few landmarks survive, keep a weak result. Test a free similarity
  as an additional relative-scale diagnostic, reporting withheld
  residuals. Use no thickness or clast values in this step.

## Terrain comparisons

* Use [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/),
  then [Skadi](https://registry.opendata.aws/terrain-tiles/)
  separately, checking for filled SRTM posts where possible. Surface
  products can share source data. The present terrain can include
  ice movement, water stage variation and later landscape changes.
  Do not force the registered source to a modern landform.
* Distinguish the Quizapu crater from Cerro Azul and Descabezado
  Grande. [GVP 357060](https://volcano.si.edu/volcano.cfm?vn=357060)
  gives the crater separately at 35°37′59″ S, 70°45′22″ W. HD reports
  a 600–700 m crater diameter, ~300 m floor, 2928 m floor elevation
  and 3080–3230 m rim, and the GVP feature table lists 3292 m.
  Locate enclosed lows within 1 km of this point without choosing on
  the basis of the Fig. 8 location. Search for the deepest closed floor
  relative to its spill elevation, compare size, elevation, rim heights,
  and outline. Report sensitivity to how the centre is defined.
  Check whether both products support the same interpretation.
  Keep the printed position and alternatives.
* Digitize first-order drainage traces and the border divide in
  Fig. 8 before inspecting terrain values. Compare elevations on
  the mapped line with both sides at horizontal offsets 0.25, 0.5,
  0.75 km on normals, positive for the expected valley or crest.
  Sample roughly every 250 m and weight lines equally within groups
  before any global score. Preserve per-line outcomes and weak or
  opposite effects. Compare candidate datums, then estimate a free
  translation over ±1 km east and north at 50 m steps using matched
  controls. Withhold one spatially distinct river system at a time,
  and compare training solutions against the remaining controls.
  The score is a diagnostic, not a registration likelihood.
  Use fixed peak symbols and neighbouring terrain highs and the
  crater as separate checks. Compare the nearest candidates and
  competing peaks. A displaced optimum on one drainage cannot by
  itself justify relocating stations.
* Report inconsistencies among the controls, including effects of
  scan skew, approximate engraving, source geodetic datum and later
  terrain changes. Avoid an automatic choice of best offset.
  Compare candidate positions with the limits from station labelling
  and expected overlap between neighbours before proposing a location
  policy. Preserve the other positions for checks. Defer field fitting.
