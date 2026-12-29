# Western Chaitén evidence

[Source editions and exact query URLs](originals.csv) · [Dated reports and source units](dispatches.csv) · [Geographic features](places.csv) · [Checksums](SHA256SUMS) · [Independent reading checklist](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/CHECKLIST.md)

## Observation

SERNAGEOMIN's [18th technical report, §1.2, PDF pp. 66–67](https://www.ign.gob.ar/descargas/cnuggi/chaiten.pdf#page=66) is the basis for `S18-Chumilden`. It reports about 2 mm of fine ash at Chumildén by the 2 June 2008 field visit. Archive the approximation, ongoing wind redistribution and uncertain accumulation period alongside the decimal conversion. The observation comes from this dated narrative. The settlement position comes from GeoNames. Three school directories, three official census layers and other named features test its interpretation.

`dispatches.csv` gives the observation and additional checks on timing, support and measurement type. The 43 rows include multiple reports of some events. Read `raw` together with `unit` and `status`, since some measurements concern distance, clast size, transport bands or mud. A `place` key identifies a geographic comparison only. Empty cells do not indicate zero. `W0430`, `W0514`, `W0723`, `W0813` and `W0218` refer to the Smithsonian/USGS weekly reports by start date, with IDs in `locator`. The last item falls in 2009. The May [Smithsonian bulletin](https://doi.org/10.5479/si.GVP.BGVN200805-358041) is a summary of prior reporting.

## Positions and credit

* GeoNames, accessed 14 December 2026 UTC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected populated, coastal and geodetic features and retained the listed longitude and latitude in [places.csv](places.csv). The coastal input uses [feature 3884914](https://www.geonames.org/3884914/chumilden.html). Distances, assignments to events and position sensitivities are our analyses.
* Ministerio de Educación de Chile, [Directorio de establecimientos educacionales](https://datosabiertos.mineduc.cl/directorio-de-establecimientos-educacionales/), 2008, 2017 and 2023. Selected public administrative facts for school RBD 8303, comuna 10401. Decimal commas in the original coordinates are changed to points and trailing zeroes removed. No coordinates are taken from the 2008 directory. Only the institutional name, code and position checks are retained.
* **Instituto Nacional de Estadísticas de Chile (INE), Censo de Población y Vivienda 2024, cartografía de entidades y localidades, consulta del 14 de diciembre de 2026 UTC.** [Official viewer](https://experience.arcgis.com/experience/53c18d70045b456a88b54b323bdc919f) · [Open-data terms, §III](https://www.ine.gob.cl/terminos-de-uso-y-licencia-de-datos-abiertos) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [Censo2024_v2 layer service](https://services5.arcgis.com/hUyD8u3TeZLKPe4T/arcgis/rest/services/Censo2024_v2/FeatureServer) is credited to INE-CHILE. We filtered the service by `CUT=10401 AND UPPER(LOCALIDAD) LIKE 'CHUM%'`, retaining identifiers and place fields, with EPSG:4326 geometry. [Layer 0](INE-label.geojson), [layer 7](INE-locality.geojson) and [layer 9](INE-entities.geojson) preserve the returned GeoJSON bytes. No census microdata are required. The label, name and polygon selections and adaptations of those census layers, including derived spatial screens, are provided here under **CC BY-SA 4.0**. We calculate distances, project the boundaries and evaluate model predictions. INE does not endorse this analysis.

## Reproduction

From the repository root run the ordinary offline replay using the pinned factual records and included census geometries.

```sh
python -m benchmarks.andes_chaiten_west --verify
```

To independently re-read the five main source files, obtain `SERN`, `GN`, `E08`, `E17` and `E23` from [originals.csv](originals.csv). Save them outside the checkout in `$ORIGINALS` under the indicated filenames. Obtain the two CSV members listed below from the 2017 and 2023 RAR files. Leave them beside their archives. For example, with libarchive's `bsdtar`, a shell and Poppler's `pdftotext` installed, run

```sh
(
    cd "$ORIGINALS" || exit 1
    bsdtar -xf Directorio-oficial-EE-2017.rar Directorio_Oficial_EE_2017.csv
    bsdtar -xf Directorio-Oficial-EE-2023-1.rar 20230912_Directorio_Oficial_EE_2023_20230430_WEB.csv
)
python -m benchmarks.andes_chaiten_west --core-originals "$ORIGINALS" --verify
```

The core replay checks exact hashes of the report and school materials, the critical Spanish phrases on specified pages, the named RBD in each table and the five GeoNames feature records. It reports a changed web page even if those geographic facts are identical. For the fully strict replay, obtain every non-bundled file with its recorded name and use `--originals` in place of `--core-originals`. That replay also checks every original digest, including those of dynamic pages. Retrieval dates are UTC and the public services can change. Preserve differing source editions separately.

Omitting `--verify` regenerates the coastal input pair, additions, coverage, positions and provenance. The earlier survey is read without alteration. Check that the prior accepted coordinates and values remain in the same order and only the new estimate is appended.
