# Ōruanui in the southern North Island loess

## Table Flat

[Childs & Searle (1975), NZ Soil Bureau Scientific Report 20](https://doi.org/10.7931/DL1-SBSR-20) identify their core as Cowie & Milne column 13 near the Oroua River (p. 10, §3.2). Use the drilling reference N139/428841 from Fig. 1, p. 8. In [Cowie & Milne (1973), p. 4](https://doi.org/10.7931/DL1-SSR-06) Aokautere Ash is the rhyolitic marker in Ohakea loess. Count the correlation column and this core once.

Milne's Appendix 2 (p. 55) places samples 13–16 between loess intervals. It gives the ash at 1.20–1.60 m, with horizon boundaries shown to the nearest 10 cm. Top 115–125 and base 155–165 cm imply a **30–50 cm** range, allowing either direction of rounding at each contact. This is a depth-resolution envelope. No loss is noted and both bounding horizons are present, so infer local completeness. It does not correct for compaction or soil formation.

[Kohn (1973), pp. 107–109](https://doi.org/10.26686/wgtn.16945579) correlates Aokautere with Ōruanui through stratigraphy, ferromagnesian minerals and titanomagnetite compositions, including Aokautere samples 256–263. Childs & Searle p. 22 compare middle-bed Ca with the type section. Use the authors' marker identification. Neither the Ca comparison nor Kohn's regional correlation fingerprints individual phases in this core. Retain undivided ash.

NZMS 1 North Island Grid gives 342800 E, 284100 N yards. Invert EPSG 27291 and use NZGD49 to WGS84 (2). This puts CS75-TF near Āpiti 130.9 km from source, 27.75 km from W01-1893. Allow at least one 100-yard cell.

## A southward transect

[Palmer & Barker (1984), NZ Soil Bureau Scientific Report 68](https://doi.org/10.7931/DL1-SBSR-68), pp. 5, 7–8, 14 and 16, distinguish visible graded ash at two columns from microscopically confirmed but indistinct markers farther south. Use Appendix D-horizon boundaries for the local width. Never sum the parallel field, core and physical-property observations. Figs. 2–5 help identify the horizons, without furnishing extra thicknesses. All four are Kawakawa Tephra without an individual F1–F10 assignment.

| Site, Table 1 grid | Appendix and printed page | D horizon in cm | Decision | From vent, nearest earlier section in km |
|---|---|---|---|---|
| PB84-CF Checkley Farm T26/355344 | 4, p. 24 | 103–110 | **7 cm**. Graded medium sand to silt loam. The 0.1 m description on p. 14 is consistent at one decimal place. The discontinuous 5–10 cm glass-rich layer at the base is part of the marker. | 233.3, W01-1200 at 24.35 |
| PB84-BH Bidwill Hill S27/162038 | 3, p. 23 | 136–142 | **6 cm**. Fining upwards, pinkish at base, over glass-free silt loam and beneath fragipan. Matches 60 mm on p. 7. | 266.4, W01-2644 at 59.44 |
| PB84-OT Otaraia S27/056886 | 2, p. 21 | 82–89 | **≤7 cm** within D only. Tephric loess with mottles and concretions, with tephric material also apparent above. | 283.3, W01-2644 at 76.14 |
| PB84-LF Lake Ferry S28/901763 | 1, p. 20 | 122–127 | **≤5 cm** within D only. Sand-sized glass and pumice in loess. The surrounding Ohakea loess is eroded. | 298.8, W01-1734 at 94.63 |

At CF and BH the authors identify a primary basal fall, and infer upward dilution by loess redeposited from the source area. The strongest changes in density and water content also occur at these sites. Count the bounded graded D bed as the intact local inventory. Exclude overlying tephric loess even where its signature extends 0.5 m above the base. At OT and LF the D span bounds only the surviving ash component conditional on comparable packing. Reworking could have removed ash, distributed it beyond D or imported all of it. These partial host ceilings cannot bound total fallout. Keep them outside the reported and fitting totals.

Invert the six-figure NZMS 260 references (p. 7, Table 1) in NZMG metres using the [repository transformation](../../../benchmarks/nz_airfall.py), including NZGD49 to WGS84 (2). The easting/northing pairs in table order above are 2735500/6034400, 2716200/6003800, 2705600/5988600 and 2690100/5976300. Allow at least 100 m. Table Flat uses a different grid.

The Manaaki Whenua archive search included Kawakawa Tephra, Aokautere Ash and Oruanui Ash. This recovers the four columns directly even though the earlier Palmer (1982) journal article remained unavailable. The survey report on regional loess and the historic age of its marker do not supply additional dated stations. Source PDF digests accompany the [audit](paoanui-provenance.json).

## Sensitivity of the section fits

Single and joint volumes change from 280.08 and 231.59 to 264.45 and 224.62 km³. Omitting Table Flat gives 275.49 and 225.26. Omitting both graded Wairarapa beds gives 273.10 and 230.81. Taking the coarser 10 cm description at Checkley gives 261.79 and 225.60. Removing the two partial host ceilings leaves the volumes unchanged.

Measured spatial-block and distal mean absolute log errors worsen from 1.70 and 2.71 to 1.91 and 2.91. The measured samples increase from 35 to 37 and from 15 to 16 respectively. The steeper inferred southern thinning needs additional control between the valley and coast.
