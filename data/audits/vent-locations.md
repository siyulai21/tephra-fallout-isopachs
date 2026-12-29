# Where the fallout model starts

A vent in the catalogue is the common geographic origin for the whole section and all its mapped components. It sets the centre of the distance and bearing calculations, including the near-source extrapolation. An inferred model peak at that point cannot independently identify a buried vent. Separate vents within an eruption remain a geological uncertainty, especially for an opening fall followed by caldera collapse.

Use the outlet identified for the sampled deposit when one is known. Prefer a mapped or reconstructed eruption source to a generic volcano coordinate. For caldera-wide ash with no better constrained outlet, use a documented centre of the relevant collapse structure. A recent cone requires independent evidence tying it to the target. Treat positions of edifice summits, inferred centres and composites as proxies. Precision in a GIS file only makes a location reproducible.

## Aira

**Use 31.65251° N, 130.70164° E for the combined event.** The [phase register](../inputs/aira-osumi-phases.csv) spans Ōsumi AT1 and later Aira-Tn fallout including AT3 and AT4. The original 31.577222222° N, 130.658888889° E was a modern Minamidake summit surrogate for the opening fall. The new origin is 9.28 km away.

- **Opening.** [Kobayashi, Hayakawa and Aramaki (1983)](https://doi.org/10.18940/kazanc.28.2_129), §3 p. 131 and [Fig. 3 p. 134](../sources/aira-osumi/kobayashi-fig3.png), explicitly place their provisional triangle at the Sakurajima summit and allow an offset to the southeast. They cite the directions of small associated flows. The buried vent predates the cone. The triangle registers near 31.5950° N, 130.6522° E. It does not distinguish a present-day crater.
- **Collapse.** [Aramaki (1984)](https://doi.org/10.1029/JB089iB10p08485), Fig. 6 p. 8490 and Fig. 8 p. 8491, identifies the central star with the inferred Kamewarizaka and Ito source. The lithic block-size pattern supports this interpretation. The paper links the later widespread ash to Ito. [Kobayashi et al. (2014)](https://doi.org/10.5026/jgeography.123.739), pp. 741 and 746, describe a northeastward shift by Tsumaya time, earlier than Aramaki's interpretation. Both distinguish the opening from the later history. Neither locates each co-ignimbrite plume at one point.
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
