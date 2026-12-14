# Cerro and Vega Benítez sources

[Registered questions](../BENITEZ-CHECK.md) · [Interpretation and tables](../../../audits/reclus-r1/benitez/README.md) · [Earlier age evidence](../AGES.md)

The inputs are individual numerical readings, original classifications and checks on publicly available records. Obtain the papers and PATICE tables at the providers. Neither article figures nor copies of the database are included.

## Papers and sites

* **S11**. [Stern et al. (2011)](../AREA.md), Table 1, p. 87 and Tables 2–3, p. 88. Use the published coordinates for Vega Benítez and Aleros Dos Herraduras under the authors' UTM 18S WGS84 convention. See the [table entries](../S11-T1.csv), [contact identities and limits](../../../audits/reclus-r1/ages/CONTACTS.md) and [signed age inputs](../age-contacts.csv).
* **M21**. [McCulloch, Mansilla, Martin, Borrero, Staff & Tisdall (2021)](https://doi.org/10.1016/j.quaint.2021.07.018), Quaternary International 601, 116–129. Use the [Glasgow manuscript](https://eprints.gla.ac.uk/248801/3/248801.pdf), SHA256 `6756f27af9154da9c86a0bbb005064b4396a976d1e2da2aa19809d33db0e534d`. All page numbers here use its internal numbering. Add one for PDF page numbers. The [Stirling manuscript](https://dspace.stir.ac.uk/bitstream/1893/33180/1/McCullochetalCerroBenitezAAM.pdf) is another copy, SHA256 `e9605adad3188df4b307ad4aac50609f3f3431cc527a9609e3f7dadf947d630c`. It supplies no independent estimates. The article's Table S1 is absent from both files. The microprobe interpretation therefore remains attributed to the authors.
* **PATICE**. [Davies et al., Mendeley Data v2](https://doi.org/10.17632/rjnw46vbdw.2) (2021), [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Use `Supplementary data.zip` from version 2, SHA256 `6d191a63078dcc96293c6ecd43f4b838041194fc62db72c31a49521418507240`. Within `Supplementary data/Ages_Excel_Data_tables/Radiocarbon_ages.xlsx`, Terrestrial sheet, see C–F, J–P, R–S and X–Y at row 596 for Site 9, CAMS 107093. Row references count the header as row 1. The location is an attributed regional compilation point. The [reader](../../../../benchmarks/andes_reclus_patice.py) also checks the citation in rows 592–602 and five separate R1 leads in `Tephra.xlsx`, Sheet1. Its fixed inherited tephra age and the centimetre depths in core descriptions supply neither bed widths nor independent event ages. Do not infer whole-core equivalence from a station name.

[Positions](positions.csv) retain the native readings, with W and S implied on the M21 DMS pair. Apply WGS84 as a working assumption for both non-UTM reports. M21 does not state the horizontal datum in §2.1. Decimal digits in geographic positions do not guarantee survey precision. Compare elevations as reported, without inferring common vertical datums or survey times.

## McCulloch readings

* [Table 1](M21-T1.csv) records the 11 Beta rows, including the two parenthesized ages with blank model columns, and one inherited R1 row. `R_yr` and `sigma` are conventional radiocarbon years BP and stated one-sigma errors. The unmodelled and modelled fields are the endpoints and, where reported, mean in calendar years BP. Superscripts 1 and 2 cross-reference the Aguilera tephra-bearing sample and a Sagredo et al. age respectively. They are not part of the depth or assay labels. See §§2.2 and 3.1–3.2, pp. 5–9.
* [Physical depth intervals](M21-levels.csv) use top-inclusive, base-exclusive centimetres. They combine the stratigraphy on pp. 6–7, depths and age-model anchors on p. 8, the rapid deposition discussion on pp. 8–9 and Fig. 3 on p. 38. The ash base is at 1,034 cm. Its top also follows from subtracting the stated 23 cm thickness and agrees with the Table 1 age-model anchor. Apply the declared exclusions as a check on the printed depths. Smaller interbeds have no complete thickness ledger.
* [Fig. 2a](M21-F2.csv), p. 37. Direct tip and 4 km bar readings in the native JPEG with SHA256 `303a6730da5b325002c5e0fbc134b9ca6aded9102e1bab2839fd63dc15893e72`. Pixel x increases rightward and y downward, starting at zero. The comparison assumes local north up, with the registered reading allowances.
* [Fig. 3](M21-F3.csv), p. 38. The uncompressed 1,101 × 943 RGB bytes in row-major order have SHA256 `e8755aa0288d9d9d290263298800f1c130f86c53560f90e4775c26624831d8ca`. Use pixel-centre coordinates. The mean row of each dark run at column 270 gives a physical-depth tick. In the original bytes the mean blue channel across columns 405–513 crosses 87.5 at rows 717.1 and 730.2, linearly interpolated and rounded to a tenth. This threshold lies halfway between the approximate yellow and grey levels. Read the physical scale only, independently of the chronology.

## Replay

Use the repository environment and run from the checkout root. The offline path recalculates the spatial checks, depths and figure scale, then verifies saved age results against their manifest. The second path additionally recalculates ages, checks both native figure files, reads the individual original workbooks in memory and reproduces the native geographic windows.

```sh
.venv/bin/python -m benchmarks.andes_reclus_benitez
.venv/bin/python -m benchmarks.andes_reclus_benitez_core
.venv/bin/python -m benchmarks.andes_reclus_openings
.venv/bin/python -m benchmarks.andes_reclus_maps
.venv/bin/python -m pytest -q tests/test_andes_reclus_benitez.py
```

Use a local temporary folder outside the checkout, Poppler `pdfimages` and GDAL command-line tools. The original geographic files require about 170 MB of available space. File hashes and exact pixel conventions are in [rasters.csv](rasters.csv). [SHCal20](https://doi.org/10.1017/RDC.2020.59) comes from [the earlier curve inventory](../age-curves.csv).

```sh
set -eu
work="$(mktemp -d)"
curl -fL https://eprints.gla.ac.uk/248801/3/248801.pdf -o "$work/m21.pdf"
pdfimages -f 38 -l 38 -j "$work/m21.pdf" "$work/f2"
pdfimages -f 39 -l 39 -png "$work/m21.pdf" "$work/f3"
curl -fL https://data.mendeley.com/public-api/zip/rjnw46vbdw/download/2 -o "$work/patice.zip"
.venv/bin/python -m benchmarks.andes_reclus_patice "$work/patice.zip"
curl -fL https://intcal.org/curves/shcal20.14c -o "$work/r1-shcal20.14c"
tail -n +2 data/sources/reclus-r1/benitez/rasters.csv |
  while IFS=, read -r layer file url digest rest
  do
    curl -fL "$url" -o "$work/$file"
    printf '%s  %s\n' "$digest" "$work/$file" | sha256sum -c -
  done
.venv/bin/python -m benchmarks.andes_reclus_benitez \
  --directory "$work" --figure "$work/f2-000.jpg"
.venv/bin/python -m benchmarks.andes_reclus_benitez_core \
  --directory "$work" --pdf "$work/m21.pdf" --figure3 "$work/f3-000.png"
```

[Spatial checks](../../../../benchmarks/andes_reclus_benitez.py) · [Ages and core](../../../../benchmarks/andes_reclus_benitez_core.py) · [Opening gaps](../../../../benchmarks/andes_reclus_openings.py) · [Map](../../../../benchmarks/andes_reclus_maps.py) · [Tests](../../../../tests/test_andes_reclus_benitez.py)

## Geographic notices

The compressed [native windows](windows.npz) retain the source values, registration and precision. Window metadata and hashes of uncompressed values appear in [grids.json](../../../audits/reclus-r1/benitez/grids.json). The geographic comparison and original illustration use these extracts. Reproduce the following credits with the data and derivatives.

[ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) and [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221), Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The map uses a custom palette.

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30 or Copernicus WorldDEM™-90. Distribution and onward redistribution of the terrain data and derivatives are subject to [the Copernicus DEM licences, including Article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf). No endorsement is implied.
