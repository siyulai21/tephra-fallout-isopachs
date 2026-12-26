# May 18 fallout preserved in lake and soil sections

[Current reconstruction](../../../eruptions/mount-st-helens-1980/README.md) · [Reported depths](../../inputs/mount-st-helens-1980-expanded-reported.csv) · [Phase register](../../inputs/mount-st-helens-1980-phases.csv)

The 213 stations comprise the [206 original field constraints](../../replay/mount-st-helens-1980-reinspection-reported.csv) and seven additional locations. The field release is the control for excluding all later surveys. Later sampling introduces preservation bias. Interpret the five soil limits conditionally and the two waterlain beds as local sediment thicknesses.

## Two deep Lake Coeur d’Alene profiles

[Skille et al. (1983), IWRRI 198320](https://objects.lib.uidaho.edu/iwdl/iwdl-cda_skille_1983.pdf), PDF pp. 16, 22, 24, 26–29, 41–42, 47–49 and 63–65, support two October 1982 measurements. The [original review](reinspection/SEARCH.md) held the [26 groups](../../sources/mount-st-helens-1980/reinspection/skille-1983.csv) outside its 1980 target. A second reading ties **both** the ash and the overburden in each deep-lake summary to one distinct bar on the corresponding sounding. The October 1982 sections are the basis for inclusion. Use the nominal millimetres from Table 3 once per matching section.

| Site | Profile, from west | Hatched ash | New sediment | Retained |
| --- | --- | ---: | ---: | ---: |
| Gasser Point deep | Fig. 4, third bar | ⅜ in, 9.5 mm | ½ in, 12.7 mm | 0.95 cm |
| Brown’s Bay deep | Fig. 5, second bar | ¼ in, 6.4 mm | 1¼ in, 31.7 mm | 0.64 cm |

The authors took 24-inch cores and measured the primary May 18 layer to the nearest ⅛ inch (3.175 mm). Table 3 reports averages. The displayed decimal places reflect conversion and reporting only. Ash thickness alone recurs within a profile. The paired hatched and unhatched heights identify one match each. Do not add the 1981 means, the other bars, the shallow groups or the district-wide eyewitness range.

The report describes the cohesive bed separated from parent sediment and younger cover, with rapid settling and little secondary import to quiet water (printed pp. 15, 30–31). Tables 7 and 8 report 0% glass among mineral particles in the 1982 deep-lake cover category and in the parent sediment at each site. The 1981 Brown’s Bay parent sample had 29%, a warning against substituting the other survey. Fig. 22 points 1 and 2 cluster with the May 18 reference and apart from Mazama. The authors assign the recent surface marker to May 18 from fallout history and stratigraphy. The Ca–Fe–K chemistry alone cannot date a St. Helens pulse. Each complete local core bed remains undifferentiated. Focusing, compaction and redistribution could bias comparison to fresh land observations. Floodplain scour, current transport and multiple ashes at the river delta weigh against extending this treatment elsewhere.

### Approximate position reconstruction

Use Fig. 3 on PDF p. 22 in landscape at 1,200 pixels wide. The GP and BB symbols are at (353,291) and (527.5,431), measured from upper left. Register the shore using [Census TIGER/Line 2024 Kootenai](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_16055_areawater.zip) and [Benewah](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_16009_areawater.zip) area-water polygons. Use a local grid with u = 3000 × (longitude + 116.90), v = 4400 × (47.54 − latitude). The manually selected shoreline controls (image x, y, grid u, v) are

```text
319 304 104 357
334 253 130 276
371 344 186 420
405 305 245 358
435 340 288 409
455 377 322 452
464 316 336 380
493 449 384 588
556 426 481 553
547 441 467 570
555 462 482 600
528 505 451 661
```

An unweighted least-squares similarity gives u + iv = (1.578101 − 0.025638i)(x + iy) − 404.9601 − 114.3449i. The shoreline RMS discrepancy is about 192 m and the largest about 428 m. Use only the transect latitudes from the symbols, v = 335.8323 and 552.2927. Approximate each profile by an east–west crossing. Read the **left** edge of each plotted bar, consistent with the GP1 and GP2 dashed lines. At 1,708 × 2,200 pixels on PDF pp. 28 and 29, the west bank, selected bar and east bank x coordinates are approximately (467,905,1397) and (461,728,1328). GP1 coincides within a pixel. The Brown’s Bay core is 88 pixels west of the BB1 line at x ≈ 816, about one tenth of the illustrated crossing. Use the bar position.

Interpolate the fractions 438/930 and 267/867 between the outer lake banks at u = 122.17–202.41 and 384.29–480.24, respectively. This places the cores at approximately (−116.847, 47.464) and (−116.762, 47.414), about 9.0 and 12.1 km from the nearest earlier station SW400. Allow several hundred metres of uncertainty from the schematic shoreline, transect orientation and the distinction between profile and monitoring positions. No isopach contours entered the estimate.

## Preserved May 18 marker beds measured in 2018

The [1980 field release](reinspection/README.md) has 206 stations. The five additional sections here have a later observation date and a preservation filter. Read their thicknesses as **conditional minima** for the original fall, assuming compaction and loss can reduce the thickness and any local concentration or entrained soil is negligible. Fitting uses these endpoints as measurements by the catalogue convention. The 1980 field release remains the comparison without this assumption.

[Cutler et al. (2020)](https://doi.org/10.1016/j.jvolgeores.2020.106883), §§2.1–2.3, 3.2 and 4.1, Fig. 5 and Table A.1, describe test pits and direct measurements of a distinct layer on locally flat ground screened for fire disturbance and obvious bioturbation. Team MSB generally reported a single section. Glass analysis screened out older and mixed deposits, including UA 3177 and 3178. The authors report good preservation and sharp contacts at many distal sites. They also acknowledge matrix contributions cannot be quantified. No station-by-station demonstration of intact contacts or freedom from subsequent redistribution is available for these five. All are coded partial.

The [workbook](../../sources/mount-st-helens-1980/Cutler-thickness.xlsx) sheet *MSB thickness data*, columns A–G, links positive layers to [glass analyses](../../sources/mount-st-helens-1980/Cutler-geochemistry.csv) by UA number. Source credit for both files goes to Nick Cutler (2020), [Mendeley Data v1](https://doi.org/10.17632/xczg45yfh9.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Report coordinates from E and D to six decimals, convert F from mm to cm and count distinct sample and composition records ignoring repeated plotting legends. Distances use a 6,371.0088 km sphere and all 206 earlier positions. Each later position is independent. No cross-date sum, duplication or substitution.

| Site | Sheet row | Preserved mm | Limit cm | Analyses | Nearest 1980 station |
| --- | ---: | ---: | ---: | ---: | --- |
| UA 3166 | 73 | 20 | 2 | 48 | MSH-SW379 (4.002 km) |
| UA 3167 | 74 | 5 | 0.5 | 10 | MSH-SW328 (37.885 km) |
| UA 3168 | 75 | 0.25 | 0.025 | 23 | MSH-SW328 (1.076 km) |
| UA 3180 | 80 | 5 | 0.5 | 12 | MSH-RBW-046 (16.014 km) |
| UA 3186 | 84 | 7 | 0.7 | 16 | MSH-SW431 (21.431 km) |

The authors identify UA 3180 as blast fall alone and find no appreciable Plinian deposition there. This is the airborne blast component A3. The other four glass suites include Plinian material, and §3.2 reports blast material throughout the sampled deposit. Glass proportions cannot partition thickness or establish a complete phase sequence. Retain one undifferentiated distal bed per section. Table A.1 confirms the unusually thin UA 3168 value. The remaining later positive entries lack this direct assay link, UA 3174 lacks a thickness key and later non-detections cannot constrain the fresh deposit.
