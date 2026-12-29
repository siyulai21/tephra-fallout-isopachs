# Lake Stewart, Monte Burney MB2

**Two coring positions replace the STU1 lake proxy.** [Klaes (2022)](https://doi.org/10.25353/ubtr-xxxx-302e-72b4), pp. 92, 94 and 96, gives approximately **1.5 cm** of visible MB2 in **each** of two distinct 2009 UWITEC gravity cores. The legend and caption of [Fig. 6.1b](https://d-nb.info/1274428955/34#page=113) identify exactly two drilling positions. They lack individual labels. Use the west and east marks as the site IDs. Swapping the core numbers leaves the same two geographically located observations, with the same thickness, interpretation and units. Preserve the separate logs below without assigning either depth to a particular dot.

| Core | Water depth | Recovery | MB2 within core | Other horizons |
|---|---:|---:|---:|---|
| STU1 | 50 m | 670 mm | 500 mm | MB4 at 32 mm, MB3 at 250 mm, hiatus near 540 mm |
| STU3 | 100 m | 585 mm | 565 mm | MB3 at 290 mm |

[Fig. 6.1c](https://d-nb.info/1274428955/34#page=113), §6.1.4, [§6.2.1](https://d-nb.info/1274428955/34#page=117), [Table A16](https://d-nb.info/1274428955/34#page=200) and [Figs. A23–24](https://d-nb.info/1274428955/34#page=201) distinguish the two visible layers from the three younger cryptotephra occurrences. Both MB2 assignments use the same transferred age of 4220 ± 70 cal yr BP (Breuer et al., 2013). The core depths are marker positions. Use the investigator's explicit widths, independent of the sample spacing or the widths of chemical peaks. Infer complete local coverage for each undivided bed from the reported thickness in laminated silt and organic sediment, with no reported break through MB2. STU3 warrants particular caution because the marker lies only 20 mm above the end of the drive and the basal contact is unclear in the photograph. Shared lake focusing, resedimentation and age errors could affect both readings. Test the pair as a group and retain the [single-site alternative](README.md#lake-stewart).

![Drill marks, surface-water check and enlargement](stewart-check.svg)

## Replay the missing positions

On 28 December 2026 UTC the searches for `Klaes Stewart Lake`, `STU1 STU3`, `Gran Campo II cruise Kilian`, `Lago Stewart Patagonia` and `Lago Stuart estrecho Magallanes` across OpenAIRE, DataCite and Crossref found no station register. [Zenodo 6660137](https://doi.org/10.5281/zenodo.6660137) describes supplementary analytical data on both cores. DataCite yielded metadata. The files were unavailable, as was the full [Breuer paper](https://doi.org/10.1016/j.geomorph.2013.01.009). Prefer an original station table if recovered.

Use the [DNB dissertation](https://d-nb.info/1274428955/34), SHA-256 `cbf18debcc47651e0b806ca353d6e99e85bb8a7ac254c75e60890ed475bd4f3d`, A4, 595.28 × 841.89 pt, full MediaBox, rotation zero. Poppler 26.05.0. The original page stays at DNB. The diagram above uses derived positions and simplified edges. Panel a locates the lake. Panel b supplies both drilling marks. The blue legend dot outside the panel and the star on the regional map are keys. Panel c shows the two split cores.

```sh
pdftoppm -singlefile -r 700 -png -f 113 -l 113 -x 2600 -y 5230 -W 1350 -H 1130 thesis.pdf roi
pdftoppm -singlefile -r 360 -png -f 113 -l 113 -x 1340 -y 2695 -W 710 -H 580 thesis.pdf roi2
```

Count x right and y down from the upper left of each crop, first pixel centred at (0.5,0.5). For each disk average the centres with R < 15, 135 < G < 170 and B > 235 in 8-bit RGB. The second render is a self-check. Convert its centres by adding (1340,2695), multiplying by 700/360 and subtracting (2600,5230). Each agrees within 0.1 pixel.

| ID | 700 dpi centre | 360 dpi check | Adopted longitude, latitude | Move from lake proxy |
|---|---|---|---|---:|
| 1 · STU-W | 485.6, 412.6 | 246.89, 206.86 | −72.8250°, −53.4817° | 260 m |
| 2 · STU-E | 545.7, 392.5 | 277.80, 196.55 | −72.8203°, −53.4820° | 60 m |

1. Find the blue lake in the 700 dpi render with R < 75, B > G + 3 and G > R + 10. Use SciPy binary closing with three iterations, then fill holes and label with four-neighbour connectivity. Keep the component at row 390, column 530. Its 25,477 pixel centres average (528.000805,400.234113).
2. Take [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221), tile S54W075, columns 25920–26399 and rows 29640–29939 zero based. Label class 80 with four-neighbour connectivity. Keep the component containing crop row 145, column 220. Obtain 12,060 cells centred on average at crop pixel (219.181592,143.872471). For centres (j+0.5,i+0.5), longitude is −72.84 + (j+0.5)/12000 and latitude is −53.47 − (i+0.5)/12000. Assume WGS84. Local metres east and north from the printed lake position (−72.821166667°, −53.482166667°) use 66386.89675 and 111295.31720 m per degree. The centroid lies at (−37.721,19.732) m.
3. Match centroids and areas. The square root of 618791.12 m² divided by 25477 pixels, taking the ratio inside the root, gives 4.92831 m per pixel. North points up and left about 24° from vertical, from (1106,1050) towards (1076,983). The resulting local similarity transform is E = 4.50223393x − 2.00452369y − 1612.62545, N = −2.00452369x − 4.50223393y + 2880.06973. STU-W gives (−72.824984°, −53.481726°) before rounding. Both positions lie within the registered lake. Their 314 m separation exceeds the approximately 250 m printed symbol diameter. Allow at least a symbol radius for positional uncertainty.

**Checks.** Use the 587 lake pixel centres lost to a one-step four-neighbour erosion and measure nearest distances to the corresponding WorldCover edge centres. Median, RMS and largest discrepancy are 26.6, 33.9 and 80.9 m on the calibration lake. Against [2020 v100](https://doi.org/10.5281/zenodo.5571936), withheld from calibration, these are 23.6, 34.0 and 88.8 m. The 2021 maximum is on the west side. These distances measure shoreline agreement. Individual station errors remain unresolved. Both 41 × 41 windows centred at the rounded stations contain only water in both years. The broader coastline mask misses this small lake. © ESA WorldCover project 2020 and 2021, CC BY 4.0. Contains modified Copernicus Sentinel data processed by the ESA WorldCover consortium.

**Alternatives.** Recalibrating both sites with 2020 gives (−72.8248°, −53.4816°) and (−72.8200°, −53.4819°). The printed 1000 m bar spans about 433 pixels (x = 879–1312), implying only 2.309 m/pixel. Holding the centroid and angle fixed would give (−72.8233°, −53.4819°) and (−72.8211°, −53.4820°), 146 m apart before rounding. The resulting lake outline misses the 2021 shore by 207 m at the median. Prefer the local calibration. The oblique background, approximate north arrow and coarse symbols limit registration. Do not extrapolate the local fit to the fjord or assign a particular bathymetric depth to either mark.

| Crop | SHA-256 |
|---|---|
| roi.png | `53583ae61392b2fb56536e777d8320e209e0f8ffc5208f2ebe5903d7cdcc1b1e` |
| roi2.png | `b88a112a60e761295691ee1e075e349f75c3c2df1df8cfe0cba3e57dad200794` |

## Sensitivity and predictive checks

The [section-exposure fit](../../../docs/methods/section-evidence.md) gives 11.46 km³ against 12.85 using the previous proxy and 14.72 without either core. About 8.50 km³ lies in the modeled tail. The predictions at both sites round to 3.84 cm, above the observed 1.5 cm. Geographic block mean absolute log error on measurements rises from 0.553 (29/29 available) to 0.586 (25/30). Only two of four ranges are scored, formerly four of four. The single minimum remains unscored. Measured outer-quarter error rises from 0.485 to 0.517 (9/9). The block scores cover different subsets.

On the 1,440-bearing by 385-radius survey grid, using the 2021 outline, the 2020 outline or the printed scale yields 12.221, 12.223 or 12.222 km³. Retaining just the east or west mark gives 14.015 or 14.004, against 14.012 for the previous proxy and 13.807 without the lake. The change depends mainly on including two correlated measurements. Regard the one-lake check as an important alternative given the shared depositional environment and weak azimuthal coverage.

**One-basin check, 29 December 2026 UTC.** Refitting the primary whole-section model with just the eastern mark gives 12.856 km³ and with just the western mark 12.848 km³. Retaining both gives 11.460 km³ and dropping both gives 14.723 km³. The number of lake observations matters more here than which one represents the basin. The marks still lack a verified tie to STU1 versus STU3 in Klaes §§6.1.4 and 6.2.1. Keep the two physical stations and carry this dependence into interpretation.
