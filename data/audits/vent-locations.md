# Where the fallout model starts

A vent in the catalogue is the common geographic origin for the whole section and all its mapped components. It sets the centre of the distance and bearing calculations, including the near-source extrapolation. An inferred model peak at that point cannot independently identify a buried vent. Separate vents within an eruption remain a geological uncertainty, especially for an opening fall followed by caldera collapse.

Use the outlet identified for the sampled deposit when one is known. Prefer a mapped or reconstructed eruption source to a generic volcano coordinate. For caldera-wide ash with no better constrained outlet, use a documented centre of the relevant collapse structure. A recent cone requires independent evidence tying it to the target. Treat positions of edifice summits, inferred centres and composites as proxies. Precision in a GIS file only makes a location reproducible.

The [vent register](vent-locations.csv) covers the 120 eruptions in this edition. I checked the three active tables and the atlas against the recorded source decision for each event, with targeted re-examination of original studies, field maps and terrain where the choice was in doubt. The source locator identifies the evidence available for each row. Some retained positions rely on the earlier field audit or a volcano catalogue. They have no independent confirmation of an exact outlet.

The labels describe the principal basis of the decision. **Published** means a named study or feature coordinate, **mapped** a registered symbol, fissure or rim, **inferred** a source reconstruction, **edifice** a cone or summit proxy, **caldera** a basin proxy and **multiple** a shared reference for distinct outlets. For a composite, the register records one working origin. These categories do not assign an accuracy to the last decimal. Coordinates are WGS84 with south and west negative. Distances are WGS84 geodesics.

## Aira

**Use 31.65251° N, 130.70164° E for the combined event.** The [phase register](../inputs/aira-osumi-phases.csv) spans Ōsumi AT1 and later Aira-Tn fallout including AT3 and AT4. The original 31.577222222° N, 130.658888889° E was a modern Minamidake summit surrogate for the opening fall. The new origin is 9.28 km away.

- **Opening.** [Kobayashi, Hayakawa and Aramaki (1983)](https://doi.org/10.18940/kazanc.28.2_129), §3 p. 131 and [Fig. 3 p. 134](../sources/aira-osumi/kobayashi-fig3.png), explicitly place their provisional triangle at the Sakurajima summit and allow an offset to the southeast. They cite the directions of small associated flows. The buried vent predates the cone. The triangle registers near 31.5950° N, 130.6522° E. It does not distinguish a present-day crater.
- **Collapse.** [Aramaki (1984)](https://doi.org/10.1029/JB089iB10p08485), Fig. 6 p. 8490 and Fig. 8 p. 8491, identifies the central star with the inferred Kamewarizaka and Ito source. The lithic block-size pattern supports this interpretation. The paper links the later widespread ash to Ito. [Kobayashi (2014)](https://doi.org/10.5026/jgeography.123.739), pp. 742 and 746, describes a northeastward shift by Tsumaya time, earlier than Aramaki's interpretation. Both distinguish the opening from the later history. Neither locates each co-ignimbrite plume at one point.
- **Registration.** Use the star identifying the caldera centre on Kobayashi et al. (1983) Fig. 3 as the mapped counterpart to the central-source interpretation. Read the symbol centres at (469.5, 496.5) and (438.75, 534.5) pixels for star and triangle. Apply the [24-station registration](aira-osumi/README.md#original-map-and-registration) on the 1075 × 1520 image. Longitude is 129.94119382 + 0.0016137992x + 0.0000055688y. Latitude is 32.38927373 + 0.0000166521x − 0.0014996689y. The star gives 130.70163745, 31.65250628. A pixel spans about 0.16 km. The eight independent station errors reach 0.43 km. Fitting the [border ticks](../sources/aira-osumi/map-controls.csv) alone gives 130.70369, 31.64141, with uncertain original datum. No thickness contours enter the calculation.
- **Independent comparison.** Closing the modern GSJ rim gives 31.637898° N, 130.715299° E. The GSJ [K18](https://gbank.gsj.jp/volcano/Quat_Vol/volcano_data/K18.html) catalogue position is 31.6333° N, 130.7000° E. These alternative centres differ from the mapped star by about 2 km. The opening source lies farther south. The common AT1 map necessarily shares the event origin and should be interpreted cautiously near Sakurajima.

## Aso-4

**Use 32.893789° N, 131.068807° E.** The [target](Aso-4/occurrence-review/PHASES.md) includes distributed ignimbrite-derived ash. [Takarada and Hoshizumi (2020)](https://doi.org/10.3389/feart.2020.00170) document the distributed currents and fallout. I found no unique Aso-4 outlet at the former 32.884444° N, 131.103889° E Nakadake reference. GSJ maps the younger central cones separately. The rim centroid moves the origin 3.44 km. GSJ [J32](https://gbank.gsj.jp/volcano/Quat_Vol/volcano_data/J32.html) places the caldera reference 1.65 km from that centroid. Successive collapses, later infill and distributed lofting limit the geological precision.

### Reproducing both rim centres

Use the two polyline parts in file order, preserving each part's direction. Transform to a local WGS84 Lambert azimuthal equal-area plane centred at the corresponding GSJ K18 or J32 point. Concatenate the parts, bridge gaps by straight chords, close the ring and inverse-project the area centroid. This avoids overweighting densely sampled segments. No post-caldera cone outlines are used. Both polygons are simple. Convex hull centres test the choice of closure.

| [GSJ distribution maps](https://www.gsj.jp/Map/JP/lvi.html), GIS table 1 | Part vertices | Connecting gaps (km) | Area (km²) | Hull centre (lon, lat) |
|---|---|---|---|---|
| [LVI 1 v01](https://www.gsj.jp/data/LVI/01/GSJ_MAP_LVI_01_2022_V01.zip) · Aira_Caldera_rim · JGD2000 | 944 + 86 | 0.002, 10.282 | 360.234 | 130.715985, 31.638851 |
| [LVI 3 v02](https://www.gsj.jp/data/LVI/03/GSJ_MAP_LVI_03_2023_V02.zip) · Aso_Caldera_rim · WGS84 | 2420 + 3328 | 2.883, 3.284 | 370.999 | 131.070018, 32.895216 |

SHA-256 for the two SHP members in table order is `f9c4c0b358be4679de87e0473c08dc17b6b8f01fbf97f0648be3eff34de375d9` and `a523ca6e2b4c44b3a166e40b59d4b0cc8217f338e1b7b6204d05639dc0aa0827`.

## Fuji Hōei

**Use 35.346128037° N, 138.744679958° E.** [Yoshimoto et al. (2004)](https://doi.org/10.2183/pjab.80.103), p. 103, associate Ho-I and Ho-II with craters 2 and 3 and Ho-III and Ho-IV with the highest crater, No. 1. The earlier [Unit A survey](fuji-1707/README.md) used a rounded group reference at 35°20′ N, 138°45′ E close to No. 3. The current register also includes the extended basaltic sequence. Use the mapped, closed main crater as a reproducible common reference for that broader target. This choice moves the origin 1.50 km. It cannot locate the opening pumice source or resolve changing plume positions.

In the [GSJ OFR 777 geometry](../sources/fuji-holocene/Fuji_craters.zip), C001 record 82 is the uppermost, largest complete ring (430 points). Use the [polygon centroid](../../benchmarks/pacific_fuji_sources.py) in a local equirectangular plane. For lower-crater sensitivity only, concatenate records 110 reversed, 141 and 85 reversed for No. 2 and 64, 141 and 113 for No. 3. Close gaps by chords. These approximations to incomplete rims at 35.338717°, 138.747500° and 35.334369°, 138.749992° are alternatives, never extra observations.

## Mocho-Choshuenco

**Use 39.93029° S, 72.02792° W.** [Rawson et al. (2015)](https://doi.org/10.1016/j.jvolgeores.2015.04.003), §2 and §3.2, p. 107, distinguish the young Mocho cone inside the glacier-filled caldera from Choshuenco on the northwest rim. They specify the centre of the Mocho scoria cone for summit distances. The former Smithsonian reference at 39.927° S, 72.027° W lies on the north side of that cone, 374 m from the centre estimate.

Use the [Copernicus GLO-90 crop](../../src/empirical_isopach/assets/relief/surveys-sources.json) `mocho-outcrops.npz` at 3 arc seconds. Starting at zero-based row 921, column 747, take the four-connected patch at or above 2250 m, roughly midway from the ice surface to the summit. Average the 98 cell centres. For column c and row r the coordinates are −72.65 + (c + 0.5)/1200 and −39.159166667 − (r + 0.5)/1200. This gives −72.0279167°, −39.9302891°. Moving the cut between 2150 and 2375 m in steps of 25 m gives shifts of 367–393 m from the old point. The highest pixel alone would put the reference farther southwest on the rim. The centre is reproducible to about a grid cell for this purpose. Unknown outlet migration and ice cover add geological uncertainty.

The [four earlier surveys](../sources/mocho-choshuenco/README.md) use this same distance convention, as does [Hua-Hum MC18](mocho-hua-hum/README.md). The estimate does not imply that the historic cone existed in its present form for MC4, MC5, MC9 or MC15. The suggestion of a nearby scoria cone in §3.2.1.3 applies specifically to MC9B, above the main Huilo pumice MC9A.

## Where a single source remains unresolved

**Sakurajima.** Compare the [GSJ historical account](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html) with the [2013 GIS map](https://www.gsj.jp/data/VOLC/VCT/GSJ_MAP_VOLC_01_2013_V01.zip), JGD2000, layer `ol1`. Numbers below are one-based geometry records. Give each open rim a straight closing chord and compute its area centroid in longitude and latitude. The coordinates reproduce the map reading. Partial rims can bias these centres.

* **Bunmei, 1471–76.** Both NE and SW chains are described. The five B outlines 11–15 only trace the SW chain from 31.566239° N, 130.640977° E to 31.568759° N, 130.646237° E. The count of surviving rims gives no weight for dividing the fallout.
* **An-ei, 1779–82.** GSJ dates Plinian activity on both S and NE flanks to 8 November 1779. Ten exposed A outlines (3, 4, 6, 9, 16–19, 30, 37) include southern 6 at 31.574682° N, 130.656825° E and northeastern 3 and 30 at 31.590672° N, 130.664222° E and 31.598913° N, 130.668893° E. Seven concealed A features (41, 42, 51–53, 59, 60) and subsequent offshore activity do not locate the opening fall. Keep Minamidake as a between-flank proxy for both historical sequences. No evidence fixes the relative output of the chains.
* **Nabeyama and Kitadake.** The Nb arc 35 yields 31.577682° N, 130.688855° E, within 60 m of the adopted P4 position and well within the roughly 320 m radius. K arcs 1–2 bracket the Kitadake summit longitude. Their centres are 31.589715° N, 130.657671° E and 31.590637° N, 130.655168° E. They support the choice of edifice without resolving the prehistoric outlets. See [Nishihara et al. (2022)](https://doi.org/10.3389/feart.2022.988373), Fig. 6 and Supplement S1. A western origin for P14 remains a hypothesis.

**Deception Island, December 1967.** [Baker et al. (1975), Fig. 15](https://nora.nerc.ac.uk/id/eprint/509208/) shows both sources. The [Telefon Bay registration](deception-island-1967/README.md) places the land centre at 62.921442° S, 60.637870° W. Keep it as the reference for the measured transect. The simultaneous island source was about 2.39 km west-southwest. The original audit reports a 14.1% higher whole volume and a 26.1% higher joint volume if the entire sequence is assigned to the island. Relative contributions remain unresolved.

**Minoan Santorini.** [Druitt (2014)](https://doi.org/10.1007/s00445-014-0794-x), Fig. 13b–d, separates the subaerial Plinian source near the Kameni Line, its subsequent flooding, movement into the northern basin and late multiple outlets. The combined register includes precursory, Plinian and co-ignimbrite material. Keep 36.404° N, 25.396° E as a basin reference. The present island cannot identify the initial vent.

For a scale check, register the 518 × 660 px Fig. 13 to the 610 × 452 px Fig. 1a on eleven coastal landmarks. Coordinates in pixels from the upper left, 13b → 1a, are (357,10)→(185,9), (334,55)→(155,74), (291,53)→(94,72), (305,149)→(114,207), (299,193)→(101,279), (305,242)→(115,350), (437,291)→(309,419), (506,154)→(412,223), (506,202)→(411,289), (411,78)→(272,112), (493,244)→(402,352). Apply a least-squares affine transform, then use grid eastings 350–360 km at x = 56–306 and northings 4035–4025 km at y = 102–339 in UTM 35, northern hemisphere, assuming WGS84. The mean control residual is about 0.15 km. The blue source zones are kilometres across. Their approximate centres give scenarios at 36.419° N, 25.410° E for the opening (392.5,128) and 36.432° N, 25.384° E for phase 3 (92,440 in panel c, shifted +262, −335 to panel b). These representative points lie about 2.1 and 3.3 km from the common origin. Only the coastline and source symbols enter this registration.

## Sensitivity to alternative origins

These are whole-section and, where supported, joint volumes in km³. Each trial substitutes one coordinate in every row of the same register and reconstructs the fields with the same primary settings. They are conditional tests without a new holdout evaluation. They neither identify the source by goodness of fit nor form confidence intervals.

| Deposit | Origin | Whole | Joint |
|---|---|---:|---:|
| Aira | Registered central star | 296.908 | 299.885 |
| Aira | Rim centroid | 294.542 | 296.510 |
| Aira | GSJ K18 | 303.642 | 296.796 |
| Aira | Opening triangle | 298.580 | 297.239 |
| Aira | Central star from border ticks | 294.983 | 297.009 |
| Aso-4 | Rim centroid | 693.974 | — |
| Aso-4 | GSJ J32 | 693.729 | — |
| Aso-4 | Convex hull | 693.929 | — |
| Hōei | No. 1 | 0.28660 | 1.60791 |
| Hōei | No. 2 | 0.29768 | 1.53711 |
| Hōei | No. 3 | 0.31231 | 1.50260 |
| Bunmei | Shared / SW 11 / SW 15 | 0.704 / 0.649 / 0.682 | — |
| An-ei | Shared / S 6 / NE 3 / NE 30 | 1.953 / 2.057 / 1.317 / 0.557 | — |
| Minoan | Shared / opening / phase 3 | 32.195 / 33.357 / 33.658 | 30.754 / 37.435 / 37.370 |

## Effect on the maps

The [118 source decisions](vent-locations.csv) record the active origin, its basis and the distance to the nearest registered section. All 118 whole-section prediction grids attain their maximum at zero radius at the published precision. A tie can extend beyond the centre. This is a property of these reconstructions and cannot validate an outlet. Check by decoding the signed `Single` grid for each [atlas packet](../../docs/fits/) and comparing its largest log value with that in the first radial row.

Only the two vent fields changed in 1,160 phase rows and in the corresponding 744 rows of each survey table. No observation was added, moved or reclassified. All five supported joint maps remain available. The comparison uses the same method and observations as [the previous catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0dd99a31d827). Arrows show previous → revised. The peaks are whole-deposit model values. The last column holds the site fixed.

| Deposit | Shift (km) | Peak (m) | Whole (km³) | Joint (km³) | Nearest section · prediction (cm) |
|---|---:|---:|---:|---:|---|
| Aira | 9.281 | 18.96 → 20.23 | 295.85324 → 296.90771 | 293.52494 → 299.88505 | KM99-01 · 217.76 → 498.06 |
| Aso-4 | 3.442 | 2.81 → 2.93 | 693.09421 → 693.97400 | — | AS10042 · 221.13 → 216.65 |
| Fuji Hōei | 1.5 | 2.19 → 2.77 | 0.31482 → 0.28660 | 1.49606 → 1.60790 | MY84-B036 · 46.99 → 142.95 |
| Mocho Neltume | 0.374 | 17.59 → 17.67 | 5.72986 → 5.76029 | 4.81785 → 4.83191 | SD6-023 · 16.48 → 17.47 |
| Mocho Pirehueico | 0.374 | 2.32 → 2.28 | 1.51968 → 1.49433 | — | SD6-104 · 107.66 → 111.02 |
| Mocho Huilo | 0.374 | 14.39 → 14.71 | 2.44813 → 2.41928 | 1.54178 → 1.51821 | SD6-140 · 963.76 → 953.42 |
| Mocho Enco | 0.374 | 3.79 → 3.78 | 0.87033 → 0.87274 | 0.51549 → 0.51414 | SD6-188 · 105.82 → 101.64 |

### Measured-section holdouts

Mean absolute log error, lower is better. The spatial blocks and the outer quarter are rebuilt for the assigned origin, so membership can change. These are development comparisons. Source selection preceded the volume and holdout comparisons.

| Deposit | Whole blocks | Whole outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Aira | 0.8867 → 0.9020 | 0.5783 → 0.5710 | 0.8667 → 0.8641 | 0.5892 → 0.5821 |
| Aso-4 | 1.0168 → 1.0164 | 0.9190 → 0.9185 | — | — |
| Fuji Hōei | 0.7143 → 0.6350 | 0.5620 → 0.5511 | 0.7253 → 0.7421 | 0.6555 → 0.6846 |
| Mocho Neltume | — | — | — | — |
| Mocho Pirehueico | 0.7688 → 0.7782 | 1.2988 → 1.3010 | — | — |
| Mocho Huilo | 0.4401 → 0.4990 | — | 0.1599 → 0.1144 | — |
| Mocho Enco | 2.5547 → 2.4768 | 3.1377 → 3.1997 | 4.1368 → 4.0356 | 4.2783 → 4.2383 |

Neltume has no point-measured section totals. Huilo and Enco have only one each in the block test and zero and one respectively in the outer test. Compare the minimum constraints separately. For these, a prediction above the lower bound incurs no error.

| Minimum sections | Whole blocks | Whole outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Neltume (63 / 15) | 0.2719 → 0.2709 | 0.8185 → 0.8325 | 0.1900 → 0.1942 | 0.2514 → 0.2526 |
| Huilo (35 / 9) | 0.1165 → 0.1176 | 0.1053 → 0.0851 | 0.3603 → 0.3657 | 0.1198 → 0.1167 |
| Enco (42 / 10) | 0.6623 → 0.6607 | 0.3827 → 0.4212 | 1.1647 → 1.1689 | 0.9278 → 0.9409 |

Aira’s whole volume changes by 0.36%, but the near-source geometry changes substantially. At Yokoyama (KM99-01) the prediction more than doubles. G016 and G017 each retain a 40 m minimum for AT1, above even the new 20.23 m whole-field peak. The smoothed field underpredicts these sections. Sharing a single origin between the opening and collapse products remains a limitation. At Hōei the whole and joint volumes move in opposite directions and the joint holdouts worsen. Choosing the crater by the best score would obscure this dependence.
