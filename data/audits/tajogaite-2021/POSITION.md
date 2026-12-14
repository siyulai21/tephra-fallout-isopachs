# Position, ground surface and local disagreements

[Field audit](README.md) · [Placement by site](placement.csv) · [Recording regimes](shatto-recording.csv) · [Close pairs](close-pairs.csv) · [Source and licence details](../../sources/tajogaite-2021/README.md)

The placement ledger includes 579 anchored candidates. It uses WGS84 geodesic radii, bearings clockwise from true north and nearest other **accepted Shatto** locations, in metres. Proximity to an excluded Shatto entry must be checked separately. Distances to the mapped lava boundaries use UTM zone 28N and are negative inside, positive outside. The map polygons carry their own uncertainties. Rounded distances of a few metres merit review even if the calculated sign is positive.

## Coastline and lava

The [IGN boundary](../../sources/tajogaite-2021/la-palma-ign-2026.geojson.gz) is the union of 14 Spanish municipal units with 137 connected polygons including islets. BDLJE CC-BY 4.0 ign.es. The [script](../../../benchmarks/tajogaite_shoreline.py) pins the responses and normalises geometry. This late-2026 edition is a post-eruption check. It cannot restore an exact shoreline during September–December 2021 or March–April 2022.

All 481 Shatto positions and all fitted locations fall inside that boundary. Seven Shatto positions fall outside the alternative full-resolution GSHHG 2.3.7 polygon. At each of the seven, pre-event GLO-30 is above zero and ESA WorldCover 2021 is non-water. Four are northern zero reports in high coastal terrain. The three positives are S016 at 0.15 cm, offset 41.5 m, and S336 and S341 at 2 cm, offset 527.2 and 266.4 m. Their older elevations are about 9, 15 and 19 m. These checks support land even before the eruption. Keep the original coordinates. Never shift a point to the closest coastline.

[Copernicus EMSR546](https://mapping.emergency.copernicus.eu/activations/EMSR546/) MONIT13 and MONIT18 use late September–1 October and 7–10 October imagery, respectively. MONIT63 is based on the 17 December COSMO-SkyMed observation and was issued 18 December. Only features labelled `Lava flow` are used. The 11 vent positions come from the point product. Empty or zero thickness metadata and polygon classes are not field readings. [Original products and credit](../../sources/tajogaite-2021/README.md).

The [PEVOLCA 25 December bulletin](https://www3.gobiernodecanarias.org/noticias/wp-content/uploads/2021/12/251221-INFORME-Comit%C3%A9-Cient%C3%ADfico-PDF.pdf) reports 48 ha above water in the new deltas, also reported in the [GVP bulletin](https://doi.org/10.5479/si.GVP.BGVN202202-383010). Using pixels with pre-event GLO-30 elevation exactly zero within the final flow gives about 46.95 projected ha, of which about 43.98 ha lie inside the modern IGN mask and 1.17 ha have a valid Shatto IDW cell. A zero in the older 30 m DEM is a proxy for the former coastline, with uncertain low ground, cliff position and mixed pixels. The small IDW overlap is consistent with earlier land support. It cannot identify the authors' clipping file.

All accepted locations are outside the final lava geometry. The [early survey](ROMERO.md) flags one strong disagreement at R05. The closer accepted locations include S400 at 5.2 m, LP35 at 10.6 m, R16 at 12.8 m and R20 at 13.5 m outside. The intersection tests concern the source coordinates only. GPS uncertainty, mapped boundary error and timing of burial or exposure can change apparent membership.

## Recording precision and heights

[All native coordinates and PointZ values](shatto-points.csv) · [Height comparison](shatto-relief.csv) · [Code](../../../benchmarks/tajogaite_recording.py)

The original file mixes coordinate grids. S001–211 and S357–396 lie on a five-decimal degree grid. S212–215, S315–330 and S347–356 lie on six-decimal grids. S331–346 use whole projected metres. S397–415 agree with degrees and decimal minutes at a 0.001′ increment. Some other positions have eight decimals or finer. Compatibility with a coarser grid can occur by chance at an individual point. Runs of adjacent identifiers are more informative. These are observed formatting patterns. Instrument, team and collection date are unknown by row. Do not interpret decimals or a PointZ field as a statement of geodetic accuracy.

The shapefile stores 422 exact Z zeros. At the remaining 59 points compare Z numerically, assuming metres solely for this check, with the native pre-eruption Copernicus GLO-30 surface at the coordinate. For a position sensitivity check, retain the range among all GLO-30 pixel centres within 50 and 250 geodesic metres. Of these 59 values, 56 and 30 respectively fall outside those envelopes. Groups were inspected after seeing the values and are descriptive.

| Records with nonzero Z | Difference from local surface assuming metres | Implication |
|---|---|---|
| S212–215 | −19 to −6 | Small relative to the larger inconsistencies elsewhere. |
| S232–244, S262–280 | +24 to +92 | A datum difference, sensor or canopy offset is possible. |
| S317–320 | +1,007 to +1,051 | Three Z values exceed [La Palma's 2,426 m summit](https://volcano.si.edu/volcano.cfm?vn=383010). |
| S325–330 | +400 to +470 | All six retain field zeros, with Z distinct from ash depth. |
| S347–351, S353–356 | −143 to −91 | All nine are below the minima within 250 m. S352 has zero Z. |

Comparing a surface model with an undocumented vertical field cannot diagnose a horizontal correction. The surface predates the eruption and is neither the contemporary pit floor nor a bare-earth survey everywhere. GLO-30, GPS and possible barometric elevations can use different references. No depth, displacement or correction was calculated from Z. Retain the stated map positions and seek original field logs before attributing the differences to a single cause.

## Short-range differences

The [100 m pairs](close-pairs.csv) use the 262 complete totals and 151 inspected zero readings. Each unordered pair appears once. Exact-coordinate conflicts have already been set aside. There are 21 positive pairs, seven zero pairs and three mixed pairs. The [early lower limits](romero-neighbours.csv) are evaluated separately.

- The closest pair, S289 and S327, consists of two zeros 6.55 geodesic metres apart on different coordinate grids. They might revisit the same area. Neither enters the likelihood. The closest totals, S343 and LP45, are 30.96 m apart and differ by 1.5 cm.
- S235, a zero, lies 50.80 and 61.46 m from measurements of 1.5 and 1 cm. S177, also zero, is 58.81 m from S022 at 5 cm. A local zero can reflect detection, discontinuous deposits, site selection or disturbance. Treating every zero as an upper bound equal to the smallest island-wide positive would be an unsupported precision assumption.
- S348 is 23 cm. S400 and S401 are 63 and 95 cm at 60.70 and 62.81 m from it. S402 gives 86 cm nearby. All three high values use the decimal-minute grid. S348 belongs to the group with low Z values. S400 is especially close to the final flow margin. A locally steep gradient, boundary disturbance, surface selection and a registration discrepancy all remain viable. No exact duplicate, documented contamination or numerical basis for relocation resolves the discrepancy. Retain them and treat fine-scale interpolated structure with caution.

## Building and surface check

[Distances within 50 m](buildings.csv) · [Dates, hashes, WMS requests and pixel centres](building-screen.json) · [Reconstruction](../../../benchmarks/tajogaite_placement.py)

The 21 August 2026 Spanish cadastre release contains 35,048 building footprints in the 14 municipalities. After a 50 m spatial screen, 622 bounding boxes needed footprint tests. Of 579 coordinates, six intersect a current footprint including two archive-only positions. The linked PNOA 2021 orthophotos show the original 120 × 120 m windows. Pixel indices refer to the upper left pixel centre in each 800 × 800 image. The 0.15 m request spacing does not determine effective acquisition resolution or date within the 2021 mosaic.

| Image | Pixel x,y | Depth inside current footprint | Reading and review |
|---|---|---:|---|
| [S003](figures/S003-pnoa2021.jpg) | 396.6,400.4 | 2.78 m | 28 cm. Point over a built structure, nearby open ground. |
| [S025](figures/S025-pnoa2021.jpg) | 397.5,401.2 | 3.75 m | 1 cm. Developed saltworks among ponds. Only Shatto location classed as water in the 10 m land-cover product. |
| [S074](figures/S074-pnoa2021.jpg) | 400.7,399.0 | 0.68 m | 5 cm. Close to a building edge. |
| [S083](figures/S083-pnoa2021.jpg) | 396.7,398.3 | 4.37 m | 0.5 cm. Densely developed site near paving and parking. |
| [LP1](figures/LP1-pnoa2021.jpg) | 401.1,399.1 | 0.50 m | Occurrence only. |
| [LP4](figures/LP4-pnoa2021.jpg) | 396.9,402.4 | <0.01 m | Occurrence only. |

All four numeric cases use five decimal places. The reported protocol describes flat undisturbed ground. A waypoint could record a nearby landmark or have a horizontal error of several metres. The photos do not show the pits or demonstrate roof sampling. Retain the four original rows with an explicit [joint omission test](SENSITIVITY.md). A record tying a pit to cleaned, redistributed, sheltered or otherwise unrepresentative material would justify a new review.

D. G. of the Cadastre (Ministry of Finance), author and owner of the information. PNOA 2021 CC BY 4.0 scne.es. The [source notes](../../sources/tajogaite-2021/README.md) give all imagery, terrain and product credits and the full replay commands.
