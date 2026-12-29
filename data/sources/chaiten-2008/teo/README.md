# Lago Teo and related Chaitén observations

The [evidence review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/teo/README.md) explains the 3 cm lake-bed record and the deferred positions. These inputs document the extension to the [329-site survey](../west/). They contain measurements, positional readings and numerical summaries, with no source articles or individual analytical tables.

## Editions inspected

[Search receipts](../search/originals.csv) identify LT, Q, QD, CA and RB. [Two further receipts](articles.csv) identify LTM and QJ. Exact bytes matter for display indices. All references to PDF pages count from 1. Where text line numbers are given for Q, they refer to the accepted manuscript.

| Key | Source and use |
| --- | --- |
| LTM | Moreno et al. (2015), [A past-millennium maximum in postglacial activity from Volcán Chaitén, southern Chile](https://doi.org/10.1130/G36248.1). Geology 43, pp. 47–50. The Lago Teo record, Fig. 1A. |
| LT | [GSA Data Repository 2015031](https://doi.org/10.1130/2015031). [Supplemental PDF](https://ndownloader.figshare.com/files/23298521). Appendix 1 pp. 1–3, captions pp. 6–7, figures on pp. 8 and 13, tables pp. 14–17. |
| Q, QJ | Alloway et al. (2017), [An 18,000 year-long eruptive record from Volcán Chaitén](https://doi.org/10.1016/j.quascirev.2017.05.011). Quaternary Science Reviews 168, pp. 151–181. [Author manuscript](https://pure.aber.ac.uk/ws/files/18288378/C_UserscmhDocumentsSCANSLorna_ClarkBrent.pdf) Figs. 1–5 and 10, Table 2, methods. Compared with journal Fig. 2 on p. 155. |
| QD | Brent Alloway (2017), [data for the Chaitén record, version 1](https://doi.org/10.17632/ykz2xssxyt.1), Mendeley Data. [Six file checksums](../search/alloway-files.csv). [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Derived group counts, selected identifiers and localities, component sums and sums of squares. Keep the downloaded analyses outside the repository. The source archive retains its own terms. |
| CA | Cid-Agüero et al. (2017), [Effect of the 2008 Chaitén volcano eruption over the Antarctic snowfall](https://doi.org/10.4067/S0718-686X2017000100005). Fig. 1A and collection methods pp. 7–8. |
| RB | Ruggieri et al. (2012), [Science of the Total Environment 425](https://doi.org/10.1016/j.scitotenv.2012.03.011). Preprint §3.1, Table 1 pp. 5 and 33. See [the tabulated readings](../search/ruggieri.csv). |

## What to verify

* [Sections](sections.csv) hold southern and western DMS magnitudes. The positive depth axis is downward, in centimetres. Lago Teo, Pumalín-2 and Section 11 are visible in Q Fig. 2, also QJ Fig. 2. LT Fig. DR5 independently prints the Teo DMS. Q Fig. 4 repeats Pumalín-2 coordinates at Pumalín-7. Keep route distances attached to each label. The Campo Grande photograph has no printed DMS.
* [CA stations](cid-fig1.csv) preserve the integer seconds from Fig. 1A. [QD reference groups](reference-samples.csv) retain the reported group labels, dates, sample series, nominal counts and coordinate tokens. Spaces separate DMS or decimal minutes, preserving comma decimal marks where needed. The Earth datum is unreported, treated as WGS84. Neither the degree conflict at Bariloche nor the missing separators for El Celta were used to add a place. Read the [assay crosswalk](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/teo/chemistry/aliases.csv) with the row-level interpretation.
* [Section shapes](graphics.csv), [density and column highlights](profile.csv) and [map control readings](map-reference.csv) are scalar measurements of the original PDF geometry in upper-left coordinates. Paths are zero-based PyMuPDF `get_cdrawings()` indices. The [comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/teo/map-check.csv) takes the 72°45′W and 43°S ticks as origin, with north up and isotropic scale from the 0–10 km bar. It compares offsets against WGS84 azimuth and distance to the printed DMS. Only a placement diagnostic is warranted.
* [Glass moments](glass-moments.csv) are aggregated from QD SI Table 1 with component values in hundredths of wt %. The [targets](glass-targets.csv) are printed means and standard deviations from LT Tables DR3 and DR4. The recovery checks every printed oxide, available chlorine and total under the published normalization. Assay IDs, depth and analytical run are kept distinct. Trace duplication is checked against QD SI Tables 2 and 4.
* [Terrain metadata](terrain.json) supplies public raster URLs, exact tile hashes and zero-based pixel windows as x offset, y offset, width and height. [Extracted windows](teo-windows.npz) store the two categorical grids as bytes and the GLO-30 surface as binary32, without resampling. Raster evidence checks the lake position.

## Replay

Use the project environment from the repository root. The following checks require no network or original articles.

```sh
.venv/bin/python -m benchmarks.andes_chaiten_teo --verify
.venv/bin/python -m benchmarks.andes_chaiten_teo_assays --verify
.venv/bin/python -m benchmarks.andes_chaiten_teo_groups --verify
.venv/bin/python -m benchmarks.andes_chaiten_teo_basin --verify
.venv/bin/python -m pytest -q tests/test_andes_chaiten_teo.py
```

For a source audit, set the five environment variables `LT`, `LTM`, `Q`, `QJ` and `QD` to the matching original files, with `QD` the versioned ZIP. Place the three full geographic tiles named in `terrain.json` in `TILES`. These optional checks use Poppler `pdftotext -layout` (25.03.0) and GDAL `gdal_translate` (3.10.3). Run the independent PDF vector checks with a Python interpreter providing PyMuPDF 1.26.6. Readers without that optional package can audit the retained dimensions and calibrations directly.

```sh
.venv/bin/python -m benchmarks.andes_chaiten_teo_assays --verify --dr "$LT" --qd "$QD"
.venv/bin/python -m benchmarks.andes_chaiten_teo_groups --verify --qd "$QD"
.venv/bin/python -m benchmarks.andes_chaiten_teo_basin --verify --originals "$TILES"
python benchmarks/andes_chaiten_teo_vectors.py --verify --dr "$LT" --paper "$Q"
python benchmarks/andes_chaiten_teo_profile.py --verify --main "$LTM" --dr "$LT" --journal "$QJ"
```

The vector replay uses Q for the measured sections. The QJ comparison was visual, with the journal checksum enforced. Original classification, station-label reading, source interpretation and linkage decisions remain human work. Compare those with the cited pages as well as the derived numbers. A source revision requires a fresh decision before changing the manifest or signed survey.

## Geographic data terms

[ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) and [2021 v200](https://doi.org/10.5281/zenodo.7254221), Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include local subsetting, repackaging, connected-component measurements and area calculations.

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. See article 6 of the [GLO-30 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf) for redistribution.
