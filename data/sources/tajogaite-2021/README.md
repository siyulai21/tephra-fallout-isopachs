# Tajogaite 2021 field sources

[Field audit](../../audits/tajogaite-2021/README.md) · [Original files and hashes](../../audits/tajogaite-2021/literature.csv) · [Source and result hashes](../../audits/tajogaite-2021/provenance.json) · [Source extraction](../../../benchmarks/tajogaite_sources.py)

The three principal records concern the 2021 Cumbre Vieja eruption on La Palma. All published coordinates use WGS84 longitude then latitude. The projected site and raster coordinates use WGS84 / UTM zone 28N (EPSG:32628). Heights and projected distances are in metres, bed depths in centimetres. Positions retain extra decimals for cross-referencing. They do not imply sub-metre survey accuracy.

## Survey files

| Retained material | Source, status and changes |
|---|---|
| [ash-points.zip](ash-points.zip) | Christopher Shatto, Anna Walentowitz, Frank Weiser, Reinhold Stahlmann and Carl Beierkuhnlein (2023), [Zenodo 8338991](https://doi.org/10.5281/zenodo.8338991), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The six files under `ash-points/` are byte-identical after decompression. The original archive also contains `ash-idw-2m.tif`. Use `ash_field` with the qualifications in the [audit](../../audits/tajogaite-2021/README.md). Keep the original text, including `45?`. |
| [idw-cells.csv](idw-cells.csv) and [idw-footprint.json](idw-footprint.json) | Derived checks against that archived GeoTIFF. The zero-based column and row identify the containing cell. The CSV joins the point archive by `fid`. The JSON records the geotransform, NoData sentinel, cell counts and integrals. Neither file supplies observed bed depths. [Audit samples, interpolation checks and leave-location-out predictions](../../audits/tajogaite-2021/RASTER.md) are additional derivatives under the same credit. Full raster SHA-256 `bc1084d04d4bcddbe2a5a0fcf5a83eec489c19998d0637851f20bca9f4673f5b`. |
| [bonadonna-gsd.xlsx](bonadonna-gsd.xlsx) | Costanza Bonadonna et al. (2023), [Data Sheet 1](https://doi.org/10.3389/feart.2023.1166073.s001), [Figshare file 40550567](https://ndownloader.figshare.com/files/40550567), CC BY 4.0. The [change record](bonadonna-gsd-changes.json) gives upstream and local hashes. The copy omits a single Office editor folder field and its empty wrapper in `xl/workbook.xml`. ZIP headers are normalized. All 14 worksheet parts, shared strings and every other member match the source after decompression. The last sheet, `GSD data`, supplies positions and reported distances. Grain size and depth are different quantities. |
| [bonadonna-outcrops.csv](bonadonna-outcrops.csv) and [bonadonna-totals.csv](bonadonna-totals.csv) | Original factual readings from Bonadonna et al. (2022), [Figs. 1 and 4a](https://doi.org/10.1029/2022JB025302). The [visual record](../../audits/tajogaite-2021/FIGURES.md) links the publisher pages. The article is © 2022 The Authors, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). No reproductions of its figure pixels are distributed here. The article's [separate Zenodo deposit](https://doi.org/10.5281/zenodo.7241538) is CC BY 4.0. The [comparison extract](../../audits/tajogaite-2021/figures/bonadonna-thinning.zip) retains unchanged shared strings and worksheet 3 XML. |
| [bonadonna-trays.pdf](https://doi.org/10.3389/feart.2023.1166073.s012), [transcript](bonadonna-trays.csv) and [bonadonna-fragmentation.pdf](https://doi.org/10.3389/feart.2023.1166073.s015) | Bonadonna et al. (2023), [Table S3](https://doi.org/10.3389/feart.2023.1166073.s012) and [Table S6](https://doi.org/10.3389/feart.2023.1166073.s015), CC BY 4.0. Use the linked PDFs to check the transcript. The seven tray stations have partial-window loading in kg/m². The classification table gives thickness brackets at the locations selected for grain-size comparisons. |
| [romero-lu.zip](romero-lu.zip) | Jorge E. Romero et al. (2022), [article](https://doi.org/10.1016/j.jvolgeores.2022.107642) and [Supplement 2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027322001731-mmc2.xlsx), © 2022 The Authors, CC BY 4.0. ZIP of the workbook, shared strings and two worksheet XML parts without alteration. Excel display assets are omitted. The first sheet, `Tephra thickness`, contains the field rows. The second sheet gives a separate volume calculation. See the [position check](../../audits/tajogaite-2021/ROMERO.md). |
| [pares-samples.csv](pares-samples.csv) and [additional-sites.csv](additional-sites.csv) | Factual transcriptions from [Parés et al. (2022), Table 1](https://doi.org/10.3390/geosciences12070271) and the references attached to each record. West longitude is a positive magnitude in the first file. Sources, individual uncertainties and decisions are preserved in [localities.csv](../../audits/tajogaite-2021/localities.csv). |

### Additional figures in the audit

- [Romero Fig. 6](../../audits/tajogaite-2021/figures/romero-fig6.jpg) is the publisher's original [large JPEG](https://ars.els-cdn.com/content/image/1-s2.0-S0377027322001731-gr6_lrg.jpg), © 2022 Jorge E. Romero et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its 12 October lava outline credits Copernicus Emergency Management Service.
- [Medina Fig. 1](../../audits/tajogaite-2021/figures/medina-fig1.jpg) is the original JPEG stream in the [CSIC edition](https://digital.csic.es/bitstream/10261/434015/1/Seed-Bank-Ashfalls.pdf) of [Medina et al. (2025)](https://doi.org/10.1111/jvs.70045), © 2025 The Authors, CC BY. The authors credit Frank Weiser and Anna Walentowitz with preparing the figure. See the [forest plot comparison](../../audits/tajogaite-2021/FOREST.md).
- The numbered SVGs and JPEG previews add cropped views, labels, registration marks and review decisions. Retain the original attributions when reusing them. Local checks on the separate [Guerrero-Campos et al. (2025)](https://doi.org/10.1038/s41598-025-23807-0) figure use its [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) edition. The public comparison carries a factual transcript and pixel positions only.

- The [Biass et al. Fig. 3a crop](../../audits/tajogaite-2021/figures/biass-fig3a.png) retains the first 600 RGB rows from image object 120 of [the article](https://doi.org/10.1007/s00445-023-01700-w), © The Author(s), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit for precipitation in the figure goes to AEMET (2023). See the [section comparison](../../audits/tajogaite-2021/CORAZONCILLO.md) for attribution, observational units, substrate checks and location-only derivatives of Fig. 1c.
- The [19 additional ash samples](../../audits/tajogaite-2021/ruggieri-samples.csv) are a numerical cross-check of [Ruggieri et al. (2023), Table 1](https://doi.org/10.1016/j.scitotenv.2023.167103). Minutes and seconds are transcribed in [the reader](../../../benchmarks/tajogaite_ranges.py). No source PDF is republished.

## Terrain and placement

**BDLJE CC-BY 4.0 ign.es** · Instituto Geográfico Nacional, Spain. The [metadata](https://www.idee.es/csw-inspire-idee/srv/spa/csw?SERVICE=CSW&VERSION=2.0.2&REQUEST=GetRecordById&outputSchema=http://www.isotc211.org/2005/gmd&ElementSetName=full&ID=spaignLLM) give 26 November 2026 as the dataset revision and 3 December 2026 as the record date. [ign-units-2026.zip](ign-units-2026.zip) contains 14 original municipal GeoJSON responses from the IGN INSPIRE WFS. [la-palma-ign-2026.geojson.gz](la-palma-ign-2026.geojson.gz) is the normalized union in geographic degrees, including islets. [Rebuild and per-response checksums](../../../benchmarks/tajogaite_shoreline.py). This is a post-eruption administrative boundary used for position checks. It does not reconstruct the shoreline on a particular eruption day. The reference comparison uses the repository's [GSHHG 2.3.7](../../../src/empirical_isopach/assets/shorelines/README.md).

**Copernicus Emergency Management Service (© 2021 European Union), [EMSR546](https://mapping.emergency.copernicus.eu/activations/EMSR546/) La Palma (AOI01) Grading Map**. [emsr546-areas.zip](emsr546-areas.zip) packages the three original `observedEventA` GeoJSON files from monitoring steps 13, 18 and 63. The analysis selects `obj_desc = Lava flow`. [emsr546-vents.csv](emsr546-vents.csv) gives 11 MONIT63 vent positions from the point shapefile with their zero-based OGR identifiers. Keep mapping dates, product credits and [Copernicus terms](https://mapping.emergency.copernicus.eu/terms-and-conditions/) with these extracts.

**ESA WorldCover 2021 v200** [Zanaga et al.](https://doi.org/10.5281/zenodo.7254221), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the class at each Shatto point is retained.

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. Article 6 of the [GLO-30 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf) applies to subsequent redistribution. Point elevations, [local relief envelopes](../../audits/tajogaite-2021/shatto-relief.csv), estimated delta areas and [forest registration checks](../../audits/tajogaite-2021/medina-terrain.csv) are derived from the N28 W018 tile.

**D. G. of the Cadastre (Ministry of Finance), author and owner of the information.** The [building review](../../audits/tajogaite-2021/building-screen.json) gives the source feed and all 14 file hashes for the 21 August 2026 INSPIRE building packages. The analysis retains only distance and membership for each survey position.

**PNOA 2021 CC BY 4.0 scne.es**. The six local 120 m orthophoto windows come from the historical IGN WMS layer `PNOA2021`. Requests and pixel-centre positions are in the building review. These checks use the 2021 mosaic. Acquisition times relative to the eruption are unresolved.

**PNOA 2021 and 2024 CC BY 4.0 scne.es**. Additional historical WMS views support [the two profile locations](../../audits/tajogaite-2021/SEARCH.md) and the Corazoncillo readings. Requests and hashes for those seven regional or local views appear in the retrieval table. The replay retains the images locally.

## Regeneration

Use the standard project Python for the field audit. The full raster replay also needs GDAL with Python bindings, NumPy and pyproj. The edition was checked with GDAL 3.10.3. A full source cache needs several GB. From the repository root use a local cache outside tracked data.

~~~sh
python -m benchmarks.tajogaite_shoreline --verify
python -m benchmarks.tajogaite_airfall --verify
python -m benchmarks.tajogaite_placement --verify
python -m benchmarks.tajogaite_recording --verify
python -m benchmarks.tajogaite_contours
python -m benchmarks.tajogaite_idw --verify
python -m benchmarks.tajogaite_forest --verify
python -m benchmarks.tajogaite_romero --verify
python -m benchmarks.tajogaite_plates --verify
python -m benchmarks.tajogaite_panels --verify
python -m benchmarks.tajogaite_ranges --verify
python -m benchmarks.tajogaite_profiles_map --verify
python -m benchmarks.tajogaite_corazoncillo --verify
python -m benchmarks.tajogaite_sensitivity --verify
~~~

These checks use the archived selections. To verify the full upstream joins, keep the previous edition whenever an online response changes.

~~~sh
cache=results/tajogaite-sources
python -m benchmarks.tajogaite_shoreline --cache "$cache" --download --verify
python -m benchmarks.tajogaite_placement --cache "$cache" --download --verify
python -m benchmarks.tajogaite_profiles_map --cache "$cache" --download --verify
python -m benchmarks.tajogaite_corazoncillo --cache "$cache" --download --verify
python -m benchmarks.tajogaite_sources "$cache" --download --verify
python -m benchmarks.tajogaite_recording --cache "$cache" --verify
python -m benchmarks.tajogaite_idw --cache "$cache" --verify
python -m benchmarks.tajogaite_forest --cache "$cache" --verify
~~~

The four final commands need the GDAL environment. The IDW check also needs SciPy. The forest comparison needs Pillow and SciPy. Live WFS, WMS and cadastral services can change. Their current editions may require a new documented comparison. A source hash failure never justifies silently replacing a pinned file. Use [the audit](../../audits/tajogaite-2021/README.md) for the links from field evidence through to the published model checks.
