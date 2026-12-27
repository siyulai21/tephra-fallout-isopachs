# Reading and registering the May 18 plates

[Scientific audit](README.md) · [Every station and section](VISUAL-CHECK.md) · [Native images and transcriptions](../../../sources/mount-st-helens-1980/reinspection/README.md) · [Replay code](../../../../benchmarks/helens_reinspection.py)

## Station and section inventory

The station marks were read from the embedded scans. Initial candidate searches used circular windows roughly matching the printed blue dots and local maxima of blue coverage. Review included faint marks, contour and text overprints, doubled peaks and a second search of patterned areas. The [recorded centers](../../../sources/mount-st-helens-1980/reinspection/markers.csv) control the replay. The color search does not assign a field value. ID numbers skip discarded type, contour fragments and repeated detections. Prefix S within a panel identifies candidates added in the second pass.

| Map | Purpose | Marks reviewed | Linked to any column | Accepted |
| --- | --- | ---: | ---: | ---: |
| 244 | Effects of surge and related ash fall | 212 | 14 | 13 |
| 261 | Density current and associated A3 | 170 | 39 | 5 |
| 355 | Total directed blast and air fall | 179 | 25 | 8 |

The linked counts include alternate locations. Fig. 244 explicitly keys rings to sections. Map 261 gives four section lines and map 355 three. The 250 excavations mentioned on pp. 603–604 are the broader survey. The authors do not give a one-to-one concordance with the Fig. 355 dots. The nonmatching 210 and 212 counts on Fig. 244 are discussed in the [audit](README.md).

## Graticules and positions

Use the [controls](../../../sources/mount-st-helens-1980/reinspection/controls.csv) in native pixel coordinates. The top and bottom frames give longitude only. Left and right frames give latitude only. Fit signed arcminutes using longitude basis (1, x, y, xy) and latitude basis (1, x, y). The product term permits different horizontal spacing between meridians at the upper and lower edge. The printed parallels are approximately straight over these small panels. The solution uses four longitude and three latitude anchors per map. The [coefficients](coefficients.json) are specific to each panel.

We use the printed graticule as geographic coordinates on WGS84. The original geodetic datum is unresolved. No inferred datum shift or precision was assigned. Held-out tests compare the printed axis only, using the geodesic distance to the matching meridian at the estimated latitude, or to the matching parallel at the estimated longitude. The seven fitted axes per panel have zero residual by construction.

| Figure | Longitude tests, max | Latitude tests, max | Ground scale x, y | Symbol radius | Screen radius |
| --- | --- | --- | --- | --- | --- |
| 244 | 8, 29.45 m bottom | 3, 10.58 m left | 21.0, 21.2 m/px | 5 px, 106 m | 137 m |
| 261 | 6, 84.53 m top | 1, 0.49 m right | 42.2, 41.9 m/px | 9 px, 380 m | 464 m |
| 355 | 8, 127.83 m bottom | 5, 168.89 m right | 42.2, 42.1 m/px | 6 px, 253 m | 465 m |

The [residuals](control-residuals.csv) test registration only. A single check on latitude in Fig. 261 cannot establish submeter accuracy. The [per-symbol scales](map-marks.csv) use one-pixel geodesic increments. A screening radius adds the larger horizontal or vertical pixel radius to the Euclidean norm of the two maximum test residuals. A check against the convex hull of all fitting controls puts only M244-177, an unlinked symbol, outside. Ground error can exceed these screens. The drawings, geographic transcription, approximate town placement, choice of profile projection and survey practice introduce additional error.

For each [example below](plate-index.csv), form the column vector (1, x, y, xy), multiply by the corresponding two-row coefficient matrix, then divide both entries by 60. The plate index records source and overlay positions separately. Seven decimals allow arithmetic replay.

| Point | Native x, y | Longitude | Latitude | Plate |
| --- | --- | ---: | ---: | --- |
| M244-139 | 1786, 1003 | −122.2910389 | 46.2719935 | [244](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) |
| M261-125 | 696, 1241 | −122.3026220 | 46.2779399 | [261](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) |
| M355-189 | 906, 2572 | −122.1596235 | 46.2104653 | [355](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) |

## Linking profiles without inventing coordinates

For Fig. 247, use the printed number. For Figs. 259 and 359, measure the fraction from the start of the illustrated profile to the column center and transfer it to the same fraction along the [traced profile](../../../sources/mount-st-helens-1980/reinspection/profiles.json) in source-map pixels. Respect the explicitly labelled bend in Fig. 359 A–A′ by anchoring both sides at the intersection with B–B′. The column fraction for each side is calibrated on that side. This checks position along a profile while allowing sites to have been projected laterally onto it.

Compare the traced ground length with the span from the printed horizontal scale ([checks](profile-checks.csv)). Differences are under 1% on 259-A, 259-B, 359-A and 359-B, −4.96% on 259-C, +3.53% on 359-C and −12.70% on the 259-D arc. All of 259-D remains held. Look for existing station matches, profile intersections, cross-panel duplicates and competing nearby marks before accepting even a geometrically close dot. The [ledger](columns.csv) records projection, first candidate, candidate displacement, next nearest and alternate IDs. A held candidate's position does not enter the quantitative input. Offsets of the selected marks range from zero to 2.19 km. Keep Randle at the named town symbol with its independent field account. The profile sensitivity moves the 12 other accepted, unnumbered log positions together to their along-line estimates.

For the [overlap comparison](site-overlaps.csv), the earlier table and resurvey coordinates are fixed. The primary test measures the center distance less the sum of any graphical screening radii. A second test uses shortest distance between the line segments from each source mark to its profile projection, computed in a local azimuthal equidistant plane at the first mark. A third subtracts both full profile offsets from the primary clearance, as if position could drift equally far in any direction. A nonpositive clearance means overlap is possible under that assumption. These geometry tests cannot prove independent observations. For the [land-section check](aliquot-comparison.csv), reproject the BLM polygons to WGS84 UTM zone 10N and union multipart features by section ID. Report the minimum distance to the polygon and the distance to its center separately.

### Independent endpoints

The [endpoint comparison](profile-ends.csv) challenges the station assignments of **all 20** Fig. 359 columns. Measure absolute distance from each end using the 479 pixels per 10 km horizontal bar. For A–A′, use the labelled bend as a shared endpoint of two segments. Advance on the WGS84 geodesic joining the registered endpoints, allowing overruns. Compare the first and second closest of the 179 dots regardless of thickness, admission or proximity to other stations. This tests the association obtained by rescaling each profile to its full mapped length. It cannot independently identify an exposure.

| Retained bracket | Dot | Distance from normalized profile position, m | Nearest older accepted point, km |
| --- | --- | ---: | --- |
| A1 | M355-189 | 0 | CAREY1, 7.79 |
| A3 | M355-151 | 921 | CAREY1, 3.65 |
| B5 | M355-025 | 1,688 | ASW6_25_9B, 4.66 |
| C1 | M355-174 | 42 | RBW-045, 6.17 |
| C2 | M355-150 | 711 | RBW-044, 3.75 |
| C7 | M355-028 | 1,127 | RBW-036, 2.25 |

Both endpoint calculations select the same dot as the normalized profile for all six brackets. Two held sections, C4 and C6, do change candidate under one of the tests. C2's advantage over its alternative under the reverse calculation is just **228 m**, less than the screening radius. B5 and C7 have large transverse offsets of 1.68 and 1.12 km. For A3 most of the offset is **along** the profile, 886 m, despite remaining nearest under either calculation. A1 is tied directly to a line endpoint. The [source overlap checks](site-overlaps.csv) also test proximity to held records, the other additions and both later surveys.

## Contact reading brackets

Two reviewers read the same USGS scans on 13 December 2026. The first reader recorded inclusive stroke ranges, and a separate reviewer recorded center rows and scales without seeing the first reader's column values. These are two visual readings of one illustration. They cannot establish field precision. The [first picks](../../../sources/mount-st-helens-1980/reinspection/contacts.csv) and [second picks](../../../sources/mount-st-helens-1980/reinspection/independent-contacts.csv) retain the evidence. Both readers left 247-1, 259-B1 and 259-C1 unresolved. All 56 other pairs fall inside the archived brackets. The largest difference between centers is 0.223 cm at 247-14. The review checked the datum for 259-A4 and A5 and the choice of the airborne contact on the B transect. A4 remains positionally unresolved. Internal silt or gravel subdivisions are not needed to recover Fig. 359 totals.

Use each profile's [vertical scale](../../../sources/mount-st-helens-1980/reinspection/scales.csv) in cm. The scale direction is immaterial to the distance between contacts. There are 6.75 pixels/cm in Fig. 247, approximately 19 in Fig. 259 and 31.15 in Fig. 359. The internal tick differs from linear interpolation between endpoint centers by −0.75, −2.83, +1.31, +1.00, +0.42 and +0.50 pixels respectively for 247, 259 A–D and 359. These checks test scale linearity. The intervals do not model all page distortion.

Let the top stroke occupy inclusive rows t₀ through t₁ and the base b₀ through b₁. Widen each stroke to include the independent pick. Counting whole pixels between inner edges and outer edges gives spans p₋ = b₀ − t₁ − 1 and p₊ = b₁ − t₀ + 1. Use the same edge calculation on the scale bar to obtain s₋ and s₊. For a bar covering L cm, the drawing supports the bracket [L p₋ / s₊, L p₊ / s₋]. Round outward to 0.1 cm. Graphical components use only the rounded lower endpoint as a minimum. Their upper endpoint bounds a graphical read of that component only. The alternate center reading uses the first reader's stroke centers and the center-to-center scale.

| Column | Contact rows | Span, px | Bar span, px | Reading | Use |
| --- | --- | --- | --- | --- | --- |
| [247-2](figures/fig-247-01.png) | 2864–2866, 2889–2891 | 22–28 | 335–340 over 50 cm | 3.2–4.2 cm | ≥3.2 cm |
| [259-A3](figures/fig-259-01.png) | 633–635, 642–644 | 6–12 | 1145–1151 over 60 cm | 0.3–0.7 cm | ≥0.3 cm |
| [359-A1](figures/fig-359-01.png) | 596–597, 1152–1153 | 554–558 | 621–625 over 20 cm | 17.7–18.0 cm | Reading interval |

At the profile crossings the first reader found about 14.4 and 14.9 cm for A4 and B1, and 7.1 and 7.2 cm for A5 and C5. The second reader also distinguished the first pair. The differences are retained in the ledger. The intersecting drawings add no duplicate thicknesses.

## Placement of colored ink

The source's combined map [355](../../../sources/mount-st-helens-1980/reinspection/pp1250-p604.jpeg) and its layer maps [356](../../../sources/mount-st-helens-1980/reinspection/pp1250-p605.jpeg), [358](../../../sources/mount-st-helens-1980/reinspection/pp1250-p608.jpeg), [361](../../../sources/mount-st-helens-1980/reinspection/pp1250-p612.jpeg) and [362](../../../sources/mount-st-helens-1980/reinspection/pp1250-p614.jpeg) share a black geographic frame. Colored symbols appear offset relative to that base. Randle, Morton and the Cowlitz sites make this visible on [sheet 1](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/mount-st-helens-1980/reinspection/figures/phase-01.png). See also [sheet 2](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/mount-st-helens-1980/reinspection/figures/phase-02.png) and [sheet 3](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/mount-st-helens-1980/reinspection/figures/phase-03.png). Top and left pointers show the location transferred by the black frame. Bottom and right pointers include the common shift estimated for the ink. Both arrows refer to the same unaltered crop.

1. Transfer each native Fig. 355 coordinate into each other scan using a bilinear transform fitted only to the four black corners. Twelve additional [frame ticks](phase-registration.csv) check the result. The largest mismatch is under two pixels on every map.
2. At all 179 Fig. 355 candidates, count colored pixels inside a 6.2-pixel radius disk, 121 pixels total. Repeat for every integer shift from −65 to +65 in both directions. Use all candidates, including weak marks. Normalize by total disk area. The [code](../../../../benchmarks/helens_reinspection_layers.py) records RGB thresholds, deterministic tie handling and the masks for blue and red printing. A line, overprint or nearby point can also contribute to these counts.
3. Compare the maximum with zero displacement, including a self-check on Fig. 355. Repeat after omitting each occupied 500-pixel vertical strip, starting at x = 290, and evaluate the chosen shift on just that omitted strip. See [aggregate and withheld results](phase-offsets.csv) and [counts per window](phase-ink.csv).

| Plate and ink | Best displacement x, y in px | Mean coverage at frame | Mean coverage after shift |
| --- | ---: | ---: | ---: |
| 355 blue, combined | 0, 0 | 96% | 96% |
| 356 blue, A3 | +45, −5 | 4% | 48% |
| 358 blue, B thickness | +4, −5 | 9% | 14% |
| 358 red, largest pumice | +8, −6 | 6% | 18% |
| 361 blue, C | +1, −11 | 14% | 34% |
| 362 blue, D | +3, −5 | 16% | 25% |

For A3 the preferred shift remains +44 to +45 pixels east and 5–7 pixels north in the four deletion checks. At about 42 m/px this is **roughly 1.9 km**. The result establishes a displacement of the shared color pattern relative to the registered black base. It does not identify whether plate preparation, field compilation, drafting or printing caused the shift. This precludes reading nominal cross-panel offsets as independent station differences. We apply no correction to Fig. 355, the map explicitly referenced by the columns.

The unit-specific dots can occur near pinch-outs. Near B5, Fig. 358 has a blue mark for B and Fig. 361 has a blue mark for C. The log explicitly labels its thin upper cap D and shows no separately identifiable B. The A3 and B illustration at C2 also lacks separately drawn C and D despite nearby phase marks. A blue dot can establish investigation of a unit without specifying its local thickness. A missing mark supplies no zero. The legends mix thickness in centimetres, millimetres for D, and red maximum pumice size on Fig. 358. No layer thickness or local absence is inferred by color coverage.

B5 has an additional internal ambiguity. Two small plus-shaped marks in its thin labelled D cap resemble the legend for brown silt in C. A letter, symbol pattern and nearby unit map cannot resolve this distinction reliably here. Either interpretation contributes to the airborne stack. There is no basis for adding a separate unillustrated layer or transferring that cap to a phase-specific likelihood.

## Agricultural transect

For reproducibility the small square tick systems on the three earlier maps are solved with rational arithmetic before rounding to binary64. The agricultural map below uses a nonlinear inverse projection. Relative perturbations of the near-zero translations produced machine-dependent last digits in a field coordinate on independent replay. A single pair of displacements at 4 m could still amplify rounding enough to fail a control deletion on another platform. For each metric axis the revised calculation takes 12 pairs of symmetric displacements at multiples of 16 m. Regressing paired differences on displacement and its cube gives twice the derivative as the linear coefficient. This cancels even terms and accounts for cubic curvature. The affine chain rule gives derivatives for all six parameters. Eight Gauss–Newton steps resolve the final displacement below 0.01 mm at every control. Reversing the fit order and changing the displacement spacing to 4 or 64 m must change each field position by less than 0.1 mm, including the deletion fits. These checks assess numerical reproducibility. Cartographic uncertainty is much larger.

The [Fig. 447 overlay](figures/ritzville.png) covers the wheat fields of Gough and colleagues. The [source controls](../../../sources/mount-st-helens-1980/reinspection/ritzville-controls.csv) use four labelled ticks and three bends on county boundaries as ten scalar constraints. Fit an affine map from native pixels centered on (1303, 822) to EPSG:32149 coordinates relative to 118°W, 47°N. Reproject each trial to longitude and latitude and minimize only the printed components or the coordinates of the designated county vertex, with 76,000 and 111,000 m per degree respectively. Check the control points against the archived county polygons. Neither ash isopleths nor weather data determine these locations.

The [fit and control deletions](ritzville-registration.csv) move no field center by more than 361 m. The largest of 13 withheld point discrepancies is 1,264 m. The [40 km bar](ritzville-registration.json) reproduces 39.843 km. Define a positional screen as the 14-pixel dot radius in the larger mapped pixel dimension, plus the largest withheld discrepancy, plus 50 m at paired fields. The resulting [screens](ritzville-external.csv) are about 2.46–2.51 km wide in radius. Use them to flag potential overlaps and probe local gradient sensitivity. They are heuristic distances. There is no statistical error model for the cartographic generalization or the field-site sampling.

The recovered A–F distance is 87.77 km against about 75 km in the text. The [physical check](VOLUME-CHECK.md#a-separate-field-campaign-near-ritzville) keeps the map registration and tests both shortening scenarios separately. The [code](../../../../benchmarks/helens_ritzville.py) compares all six depths to the paired-site labels in Table 108 before any field comparison. No part of this transect contributes to fitting.
