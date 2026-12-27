# Hunga Tonga–Hunga Haʻapai, 15 January 2022

[Land table](land.csv) adapted from L. J. Kelly, K. E. Fauria, M. Manga, S. J. Cronin, F. H. Latu’ila, J. Paredes-Mariño, T. Mittal and R. Bennartz, [Bulletin of Volcanology 86, 59](https://doi.org/10.1007/s00445-024-01744-6), © The Authors 2024. [Supplemental Table 1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-024-01744-6/MediaObjects/445_2024_1744_MOESM2_ESM.xlsx), worksheet Hunga_Deposits rows 6–76. Selected factual columns A–E, G–I, L and R with row number, shorter headings, trimmed whitespace, original date serials or text and decimal formatting. L concerns mass. R marks the ocean-colour analysis. See the [audit](../../audits/hunga-2022/README.md) for interpretation of notes S–U.

[Core comparison](cores.csv) combines station facts in S. Seabrook et al. (2023) [Table S1](https://doi.org/10.1038/s41467-023-43607-2) (core ID, signed decimals, reported cap), M. A. Clare et al. (2023) [Table S2](https://nora.nerc.ac.uk/id/eprint/535788/1/ClareYeoetalScienceAAM.pdf) (station positions in decimal degrees and alternative cap, same station position for both tubes at 087), and our readings of [Nash et al. (2026)](https://doi.org/10.1038/s41467-026-71658-8) Fig. S5 (distinguishable facies 1c) with new comments. The [rebuild](../../../benchmarks/hunga.py) also adapts a single location and unit descriptions from [Chaknova et al. (2025)](https://doi.org/10.1029/2024GC011629), Table 1 and Fig. 6. All thicknesses in cm.

Article credit remains with the respective authors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse these extracts with attribution and indicate changes. The article licences apply subject to any separate credits. These article extracts include numerical observations, identifiers and our synthesis. No source workbooks, narrative logs, papers or source figures are included. Source retrieval and comparison on 18 December 2026.

## Source checksums

The [provenance file](../../audits/hunga-2022/provenance.json) records SHA-256 for the original Kelly workbook, both reduced source tables and the input pair. Values in D–E and G–I are rendered with 15 significant digits. In the core table `facies_1c` denotes recognition at station scale. Only the 18.5 cm return is clearly matched at 087. Zero in Clare's column for 070 means no recognized cap.

| Primary edition checked | SHA-256 |
|---|---|
| [Clare accepted manuscript and supplement](https://nora.nerc.ac.uk/id/eprint/535788/) | `6d6a3639248fe0e95f029bb259f6564b61a5bf8ef467e63922d6b9783b46eaf1` |
| Seabrook supplementary PDF, MOESM1 | `79d7d140296aa1fe5fed810b41bd7577e8b9cea10d7acc11a155ad107b69ef85` |
| Nash supplementary PDF, MOESM1 | `d2c22e500505d3901e5878ec1df0d0a04577e48773813344c4ac23fe812b771b` |
| [Chaknova public PDF](https://nora.nerc.ac.uk/id/eprint/539352/) | `b021ce12ca138d16ba0c99cd5363b59e0eeb8a9b8941c72e32b7b9e23649aea5` |
| [Operator report](https://niwa.co.nz/sites/default/files/TAN2206-Voyage-Report.pdf), comparison only | `a16362521562a4fb8dcefeb82d0377244d56174350040df1871a17f521f0ce04` |
| [Wu 2026](https://doi.org/10.1016/j.epsl.2026.120041), AUT copy | `ae7bde06ff9326ff0d0ada6b535481f81e89ec90b0fa7c654abc1f122a79299b` |
| [Colombier 2023](https://doi.org/10.5880/FIDGEO.2023.014), GFZ data description | `b3ce7ff886cbe740f34751b4c0eb5348d23f738c6864bcf889b1e786dfc74309` |

## Island maps

**Keep the published coordinates.** The [ledger](../../audits/hunga-2022/localities.csv) recomputes WGS84 ranges and bearings from D–E and gives computed minus printed distances. The largest discrepancies are −3.79 km at HT1, −1.65 at HT9 and about 1.44 in absolute value at HT56. HT1 and HT9 are close to the apron and geology office. HT8's building designation is uncertain. HT115 and HT116a do not match their directional descriptions relative to the village and lake. Exchanging them would not resolve both discrepancies. Treat Fonoi and Fonoifua as names for the same island. The two sample positions differ.

Full-resolution [GSHHG](../../../src/empirical_isopach/assets/shorelines/README.md) places 13 of 58 island observations in water. In [WorldCover 2021](https://doi.org/10.5281/zenodo.7254221) all 58 are on land, including Tau and Nuku. The native cells are 32 grassland, 20 built-up, five tree cover and one bare or sparse. A terrestrial class is a location check only. The [2020 edition](https://doi.org/10.5281/zenodo.5571936) places HT104 on water, with 28 of 81 cells on land in its 9 × 9 neighbourhood. The same 2021 window has 44 land cells. The 2020 S21W177 and S24W177 v100 map files have SHA-256 `5c2bae8a9a3df2122871547291a776dfb3205d92814246b779a655af91ff6a12` and `f25d6a7da58b6c0fe6f395a7b8b1f2341ee237d9efb4cf96efa530e695c16265`.

An independent location check against © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [Geofabrik Tonga](https://download.geofabrik.de/australia-oceania/tonga.html) snapshots of 1 January 2022, 1 January 2023 and 17 December 2026, found all 62 Kelly positions within mapped land. HT103 and HT104 are close to the shore (roughly 18 and 20 m inside). The three snapshots share data. They do not establish storm, tide or tsunami conditions on the measurement dates. No OSM layers are distributed here.

For the [archived observation atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/84116b58621a595342452865ac26597f299edbeb/eruptions/hunga-2022/observations/README.md), the [source receipt](geography.json) pins seven public rasters and two WGS84 windows. At each projected pixel use the containing 2021 cell at 12,000 pixels per degree. Class 80 gives permanent water. Use GSHHG where unclassified or outside these windows. Use the same mask for fill, shoreline and relief. In the windows the 1 arc-second GLO-30 posts are rounded to metres with negative values set to zero, then sampled bilinearly. The crops omit the volcanic complex. This background does not track shoreline change during the eruption. The three-scale isopachs retain the regional model basemap.

[Compact water, validity and elevation arrays](islands.npz) · [Processing](../../../benchmarks/hunga_geography.py) · [Direct station tests](../../../tests/test_hunga.py). With the named GeoTIFFs together and GDAL available, run `python -m benchmarks.hunga_geography /path/to/tiles` to compare every cell. Source-free replay uses the arrays and receipt.

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. The derived masks use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Product manual §5](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf#page=19).

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. Subsequent redistribution of the derived elevation arrays and imagery is subject to article 6 of the [GLO-30 licence](https://registry.opendata.aws/copernicus-dem/). [Regional terrain, licences and source records](../../../src/empirical_isopach/assets/relief/README.md).
