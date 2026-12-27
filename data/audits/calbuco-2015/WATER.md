# Were the cores taken under water?

**All eight gravity cores in [McNamara et al. (2019), Table 1](https://doi.org/10.1007/s00445-019-1270-4) fall in permanent water in both the 2020 and 2021 WorldCover grids.** The four pit coordinates fall on tree cover. In contrast, the full-resolution GSHHG 2.3.7 land mask places seven of the cores on land. Its mapped Llanquihue margin misses the two LQ cores and Laguna Patas is absent. We use the 2021 classification to draw this part of the [archived observation atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/072807f7134f5827070c8c4bc3655e74b913ac9a/eruptions/calbuco-2015/observations/README.md) and the [isopachs](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/README.md). Neither the input coordinates nor any likelihood term changes.

[Printed station table](../../sources/calbuco-2015/McNamara-T1.csv) · [All classifications and positions](lake-placements.csv) · [Field decisions](README.md#additional-field-constraints) · [Native source windows](../../sources/calbuco-2015/lakes/lake-windows.npz) · [Pixel indices and checksums](../../sources/calbuco-2015/lakes/lake-grids.json)

| Site group | Printed setting | GSHHG water | WorldCover water in both editions | Nearest GLO-30 post (m) |
|---|---|---:|---:|---:|
| LQ02 and LQ03 | Lago Llanquihue | 0/2 | 2/2 | 48 |
| LPT01, LPT05, LPT06, LPT07, LPT08 | Laguna Patas | 0/5 | 5/5 | 65 |
| TLS03 | Lago Todos Los Santos | 1/1 | 1/1 | 186.5 |
| KAL-49, KAL-06 and KAL-12 | Terrestrial section | 0/3 | 0/3 | 68.4–196.0 |
| EN02 | Disputed terrestrial section | 0/1 | 0/1 | 70.0 |

Agreement at one coordinate does not establish the precision of the printed position. Within 100 geodesic metres of LPT06, 331 of 483 native pixel centres are water in 2021 and 374 in 2020. At KAL-06 the corresponding counts are 192 and 216 of 486. Both locations lie near the margin. These neighbourhood counts use an illustrative radius, with no assumed distribution of survey error. The two WorldCover editions draw on related sensors and differ in algorithm. Both postdate the March 2017 study. The Copernicus surface model includes flattened water surfaces, so the repeated heights are consistent with a lake. They do not measure water depth.

The land classification of EN02 fails to distinguish its competing positions. Its printed location is over 2 km from the LQ cores, in conflict with the reported proximity. LPT07 and LPT08 are in the water near the river inlet and have evidence of fluvial disturbance. All three stay outside the fit. The other six cores retain their field classifications.

## Reproduction

The [reader](../../../benchmarks/andes_calbuco_water.py) converts the reported degrees and decimal minutes using rational arithmetic. The native WorldCover cell containing a point is indexed from the upper left corner of S42W075. The nearest GLO-30 grid post is indexed from the northwest sampling point of S42W073. The archive has one 129 × 129 window per station per WorldCover edition and one 13 × 13 elevation window per station in printed row order. All pixel indices are zero-based. The separate land check applies the GSHHG nesting order directly at the printed positions.

For the maps, the entire 13,200 × 5,520 cell crop extends from 73.10° W to 72° W and 40.90° S to 41.36° S. Each true bit denotes class 80, permanent water. This keeps small islands, tributaries and classification errors at their source resolution. Outside the crop the ordinary regional mask applies. The display samples the containing cell at each map pixel. A small feature may disappear at a coarser plotted scale. The programme compares classifications at the stations before rasterising the plate.

```sh
python -m benchmarks.andes_calbuco_water --verify
python -m pytest -q tests/test_coastal_surveys.py
```

For an independent re-extraction, download the three GeoTIFFs from the recorded URLs and put them under their original filenames in a single directory. With GDAL available, the second command below would rebuild the data on disk. The first compares all native samples and the complete packed mask without writing repository files.

```sh
python -m benchmarks.andes_calbuco_water --geotiffs /path/to/grids --verify
python -m benchmarks.andes_calbuco_water --geotiffs /path/to/grids
```

## Sources and terms

[ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) and [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221), Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Native extracts, point comparisons and a binary map derivative of 2021.

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. See article 6 of the [GLO-30 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf) for redistribution and the [GSHHG source terms](../../../src/empirical_isopach/assets/shorelines/README.md) for the reference mask.
