# Mount St. Helens source records

[Field audit](../../audits/mount-st-helens-1980/README.md) · [All file checksums](../../audits/mount-st-helens-1980/provenance.json)

## The 1980 deposit

The IAVCEI Commission on Tephra Hazard Modelling hosted the Mount St. Helens files at INGV Catania. [Cutler et al. (2018), Online Resource 1](https://doi.org/10.1007/s00445-018-1251-z) identifies the station URL explicitly. Its live directory was unavailable at intake. These are byte-preserved Internet Archive copies.

| Original file | Archived source | Use |
| --- | --- | --- |
| [MSH80_location-thickness.txt](MSH80_location-thickness.txt) | [24 November 2023](https://web.archive.org/web/20231124105232id_/https://www.ct.ingv.it/iavcei/data/MSH/MSH80_location-thickness.txt) and [8 November 2024](https://web.archive.org/web/20241108215157id_/https://www.ct.ingv.it/iavcei/data/MSH/MSH80_location-thickness.txt) | Locations, vent, thickness in millimetres, densities and two loading columns. Both captures match byte for byte. |
| [vent.txt](vent.txt) | [8 November 2024](https://web.archive.org/web/20241108202131id_/https://www.ct.ingv.it/iavcei/data/MSH/vent.txt) | Independent, coarser volcano position and elevation |
| [MSH_grainsize.txt](MSH_grainsize.txt) | [8 November 2024](https://web.archive.org/web/20241108220718id_/https://www.ct.ingv.it/iavcei/data/MSH/MSH_grainsize.txt) | Bulk distribution after [Carey and Sigurdsson (1982)](https://doi.org/10.1029/JB087iB08p07061) |
| [MSH_wind.txt](MSH_wind.txt) | [8 November 2024](https://web.archive.org/web/20241108214649id_/https://www.ct.ingv.it/iavcei/data/MSH/MSH_wind.txt) | Spokane radiosonde, 16:00 local |
| [plume_height.txt](plume_height.txt) | [8 November 2024](https://web.archive.org/web/20241108220034id_/https://www.ct.ingv.it/iavcei/data/MSH/plume_height.txt) | Maximum plume altitudes from 08:50 to 16:50 local |

Only the station file contributes thicknesses. Its first line says “From Adam et al. 2009”. The [commission bibliography](https://web.archive.org/web/20241108203619id_/https://www.ct.ingv.it/iavcei/reference1.htm) and the field records point to Adam J. Durant and colleagues. [Durant et al. (2009)](https://doi.org/10.1029/2008JB005756) describe recovery of the original field maps, notebook checks, coordinate reconstruction and named transects in §3.1 and Table 5. See also [the institutional copy](https://digitalcommons.uri.edu/gsofacpubs/457/).

[USGS Open-File Report 80-1078](USGS-OFR-80-1078.pdf) by Sarna-Wojcicki, Shipley, Waitt, Dzurisin, Hays, Davis, Wood and Bateridge is the [1980 field account](https://doi.org/10.3133/ofr801078). The [archived USGS PDF](https://web.archive.org/web/20170211134720id_/https://pubs.usgs.gov/of/1980/1078/report.pdf) documents the Missoula loading calibration and the rainfall during the Davis traverse. No map positions or contour labels were digitized.

## The preserved layer

Nick Cutler (2020), [Mendeley Data, version 1](https://doi.org/10.17632/xczg45yfh9.1), published 27 May 2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two members of the [original ZIP](https://data.mendeley.com/public-api/zip/xczg45yfh9/download/1) retain their deposited bytes and have shorter local filenames. The published SHA-256 values were checked against the extracted files.

| Original member | Local copy | Use |
| --- | --- | --- |
| Thickness measurements.xlsx | [Cutler-thickness.xlsx](Cutler-thickness.xlsx) | Sheet 1, MSB thickness data, columns A–G. All 141 locations cross-checked with [Cutler et al. (2020)](https://doi.org/10.1016/j.jvolgeores.2020.106883), Appendix A, Table A.1. |
| Geochemical analysis.csv | [Cutler-geochemistry.csv](Cutler-geochemistry.csv) | Glass chemistry and reference groups, including repeated records for plotting. |

The [author manuscript](https://nora.nerc.ac.uk/id/eprint/527558/1/1-s2.0-S0377027319305773-main.pdf) uses the earlier title *How reliable are tephra layers as records of past eruptions? A calibration exercise*. The published article is titled *How does tephra deposit thickness change over time? A calibration exercise based on the 1980 Mount St Helens tephra deposit*. The [crosswalk](../../audits/mount-st-helens-1980/cutler-review.csv) adds site decisions, matches and separations. It keeps the original units and records the workbook's stored numbers before print rounding.
