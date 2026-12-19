# El Reventador field evidence

Jean-Luc Le Pennec, Séverine Delpit, Silvana Hidalgo, Daniel Basualto, Pablo Samaniego, Daniel Hermitte and Patricio Ramón (2026). [Size and style of the November 3, 2002 eruption of El Reventador volcano (Ecuador) assessed from tephra studies](https://doi.org/10.1016/j.jsames.2026.105997), *Journal of South American Earth Sciences* 174, 105997. [Appendix A](https://ars.els-cdn.com/content/image/1-s2.0-S0895981126000490-mmc1.pdf), SHA-256 `4bbf7156e6fb742c484b8bbd691bab6172e0e7caf27dc974d8be5a30d6ae99b7`, accessed 19 December 2026 UTC. The publisher marks the paper open access and [the version of record](https://api.crossref.org/works/10.1016/j.jsames.2026.105997) carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Survey](survey.csv) is our transcription of factual observations and quantities from A1, pp. 1–2, with new column headings, one station per line. Asterisks mark northern positions. Distances are printed km. All three depths are in mm. The last column is the percentage of the layer affected by rain. The [audit](../../audits/reventador-2002/README.md) explains the coordinate interpretations, unit conversions, additional sites and alternatives. The publisher PDF, photographs, maps, article text and unrelated supplements are excluded. Preserve credit and distinguish derived work from author estimates. No endorsement is implied.

To check all entries and the crater against a separately acquired copy with Poppler installed, run `python -m benchmarks.reventador --pdf PATH`. Without the file the offline replay starts at the pinned transcription.

## Relief

The [observation atlas](../../../eruptions/reventador-2002/observations/README.md) uses [Copernicus GLO-90](https://registry.opendata.aws/copernicus-dem/) at 3″ for detail frames up to 45 km across and [NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74) at 15″ for the overview and locator insets up to 365 km across. The grids show modern relief. They do not reconstruct the November 2002 crater surface or change the fitted observations. GSHHG supplies the water mask.

The [receipt](terrain.json) gives the six GeoTIFF URLs, SHA-256 digests and WGS84 crop windows. The [rebuild](../../../benchmarks/reventador_terrain.py) mosaics each source across the equator at native spacing, clips negative heights to sea level and rounds to metres. The [grids](relief.npz) store Copernicus posts from the northwest corner and ETOPO values at cell centres. The renderer uses bilinear interpolation and requires a single crop to cover the frame. To verify the sources and both arrays, put the six files in one directory and run `python -m benchmarks.reventador_terrain FOLDER` with GDAL and NumPy. Add `--write` only to create absent files.

NOAA National Centers for Environmental Information (2022). [ETOPO 2022 15 Arc-Second Global Relief Model](https://doi.org/10.25921/fd45-gt74). Surface elevation grids accessed 19 December 2026 under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90. Subsequent users distributing or communicating these derived arrays or imagery must follow Article 6 of the [Copernicus WorldDEM™-90 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf).
