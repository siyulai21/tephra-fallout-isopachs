# Third-party data and sources

**Contains data supplied by UKRI.** The original [Calbuco spreadsheets and source metadata](comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md), accession 114389 at the British Geological Survey, are available under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The [Mingari et al. archive](https://doi.org/10.5281/zenodo.7259531) is CC BY 4.0. The [comparison](comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md) is our own interpretation.

Current maps bundle the [Natural Earth 1:10-million coastline](https://github.com/nvkelso/natural-earth-vector/blob/ace5fed0eaf3c6c03c951e75b439ba8fffbc218e/geojson/ne_10m_coastline.geojson), version 5.0.0 GeoJSON, losslessly compressed as `src/empirical_isopach/assets/ne_10m_coastline.geojson.gz`. [Pinned source, original/compressed SHA-256 and transformation record](src/empirical_isopach/assets/coastline-source.json).

The bundled Natural Earth polygons provide geographic context. The primary isopach plates use GSHHG shorelines and shaded relief from NOAA ETOPO 2022 and Copernicus DEM. [Shorelines](src/empirical_isopach/assets/shorelines/README.md) · [Elevation sources and licence](src/empirical_isopach/assets/relief/README.md) [Pinned land and lake sources, hashes and display simplification](src/empirical_isopach/assets/land-source.json)

The principal input figures use Natural Earth Populated Places Simple for place-name labels. [Pinned version, retained fields and hashes](src/empirical_isopach/assets/places-source.json)

Natural Earth data are public domain. See [the terms of use](https://www.naturalearthdata.com/about/terms-of-use/). The scale is 1:10 million, not ten-metre accuracy. Shorelines supply geographic context only and never enter fitting or volume calculation. This attribution does not change ownership or licensing of the original code, measurements or historical figures.


Minoan source workbook: Karstens et al. (2023), [doi:10.1038/s41467-023-38176-3](https://doi.org/10.1038/s41467-023-38176-3), CC BY 4.0. Core-catalogue cross-check: Kutterolf et al. (2021), [doi:10.1594/PANGAEA.937486](https://doi.org/10.1594/PANGAEA.937486), CC BY 4.0. Full attribution and derived-data changes are documented in [the source record](data/sources/minoan/README.md) and [audit](data/audits/Minoan/README.md).

B-Tm supporting workbook: Yang et al. (2021), [doi:10.1007/s00445-021-01487-8](https://doi.org/10.1007/s00445-021-01487-8), downloaded from the [University of Cambridge repository](https://www.repository.cam.ac.uk/handle/1810/330433), which states a [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). The original workbook is preserved unchanged; derived tables add source-row identities and comparisons with the current input. [Attribution, source checksum and observation qualifications](data/audits/B-Tm/yang-workbook-review/README.md).

The historical Sakurajima audit reproduces Nishihara, Geshi and Naruo’s supplementary Figs. S1 and S2 and Araya et al.’s preprint supplementary Fig. S1 under CC BY 4.0. The numbered overlays and transcriptions identify the modifications. [Originals, authors and licences](data/sources/sakurajima-historical/README.md) · [Station audit](data/audits/Sakurajima-historical/README.md)
