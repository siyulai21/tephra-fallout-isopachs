# Stern et al. (2011) site evidence

[Findings](../../../audits/reclus-r1/stern/README.md) · [Location protocol](../S11-CHECK.md) · [Basin protocol](../S11-BASINS.md) · [Earlier R1 figure check](../AREA.md)

This directory holds factual readings and analysis inputs. Obtain the papers, compilation files and full maps at their providers. [documents.csv](documents.csv) identifies the examined PDFs, relevant pages, SHA256 values and public download URLs. No copies of the papers, PATICE workbooks, BOOM records or road geometries are included.

## Printed sections

S11 is [Stern et al. (2011)](https://doi.org/10.5027/andgeoV38n1-a06), *Andean Geology* 38, 82–97. [Table 1](../S11-T1.csv), [Table 2](../S11-T2.csv) and [Table 3](../S11-T3.csv) preserve the location, chemical analyses and conventional radiocarbon reports. Interpret the UTM convention on p. 86 as WGS84 zone 18 south. Use zone 19 south as a separate test at Juni Aike. [Anchors](anchors.csv) gives the alternate positions and two independent Puerto Natales reference points. Coordinates calculated to many places retain transform precision only.

[readings.csv](readings.csv) assigns each observation to a bed, states the alternative interpretations and identifies the evidence that could change the decision. `table2_rows` is a vertical-bar-separated list of **one-based data rows**, excluding the header. Sample designations and reported depths come from Table 2. Short station keys are ours. A dash in the thickness field preserves the dash printed for Lago Grey. Neither an empty field nor a dash means zero. A blank for a named analysis means none was identified under that name in Table 2. The assignment of AV to the Cueva de la Ventana row remains a hypothesis. Chemistry alone cannot transfer a measurement to another site.

For the post hoc Alero Quemado check use [Sierpe et al. (2009)](https://doi.org/10.4067/S0718-22442009000200011), Fig. 5 p. 181, PDF p. 5. Poppler extracts the 452 × 773 grayscale image, object 18. Its unsigned 8-bit row-major SHA256 is `8167a6b4a968e99d6277bae5a6ea978aa38b99fee5f9d7d3fb00836a192dc5c1`. The [scale readings](Q5-scale.csv) are approximate native pixels. For each column 250 to 355 inclusive take the midpoint of the first connected dark vertical run in each row band, left-inclusive and right-exclusive. The bands are [148, 177) for ground, [560, 610) for the ash top, [625, 676) for the ash base and [690, 715) for the first rock boundary. A pixel is dark if below the selected threshold, repeated for 128, 160 and 192. Zero-based rows increase downwards. The resulting [widths](Q5-widths.csv) span a readable portion of the sketch away from the profile edge and unexcavated area. These are correlated readings from one illustration. The shaded unexcavated sector, level numbering and assumed local vertical scale limit the interpretation.

## Other source positions

* [Davies et al., PATICE v2](https://doi.org/10.17632/rjnw46vbdw.2), distributed [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Read the inner `Supplementary data.zip`, SHA256 `6d191a63078dcc96293c6ecd43f4b838041194fc62db72c31a49521418507240`. The earlier [workbook check](../../../../benchmarks/andes_reclus_patice.py) pins the individual Excel files. Use `Radiocarbon_ages` sheet `Terrestrial` rows 592–602, columns A, C–F, J–L, O–P, S, X–Y and AA. The native EPSG:32718 points in `Shapefiles/Chronology/Radiocarbon` are paired to DBF attributes by record order, then to sheet records by Unique_ID and checked identifiers. The source member fingerprints are in [the unpacking check](../../../../benchmarks/andes_reclus_stern_patice.py). Read the [paper](https://doi.org/10.1016/j.earscirev.2020.103152) for the precision and reliability conventions. The six reference positions and derived checks credit Davies et al. Keep the source’s noncommercial terms with the PATICE data. Obtain permission as appropriate before reuse of their compilation.
* [BOOM](../../../audits/andes-boom/README.md), Martínez Fontaine and colleagues, [public repository snapshot](https://github.com/consuelola/BOOM/tree/6971f2dc2d5cf945006a06a680e35bda24564218). Use the pinned CSV to count chemical determinations against S11 and test coordinate agreement. All reported distances from Reclus use the [regional study origin](../../../audits/andes-boom/origins.csv), Smithsonian GVP 358063.
* [GeoNames](https://www.geonames.org/3874958/puerto-natales.html) 3874958, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The second reference is ObjectId 36 in INE Chile 2024 localidades through SENAPRED, Dirección Regional de Magallanes y de la Antártica Chilena. [roads.csv](roads.csv) records the exact ArcGIS requests and expected GeoJSON hashes. MOP corresponds to Dirección de Vialidad, Ministerio de Obras Públicas via SENAPRED. INE-DL and INE-ESA use INE 2017 via Centro de Datos OCUC, Observatorio de Ciudades UC. These are checks on the modern alignment of Ruta 9 N. Their lineage may overlap. The independently selected town references are point representations, with no claim that either is the authors’ origin.
* [GSHHG 2.3.7](https://doi.org/10.5281/zenodo.7007502), Paul Wessel and Walter H. F. Smith. The [full resolution packs and licence](../../../../src/empirical_isopach/assets/shorelines/README.md) supply the coast, clipped here for the first figure. Ocean tests use midpoint quadrature and the same full-resolution polygons, including nesting levels.

## Replay

Use the repository environment from the checkout root. The short replay checks the printed section joins, derives the profile dimensions, and verifies file identities including the spatial results. The second also rebuilds all spatial comparisons and both graphics from the included native windows. Neither uses the network.

```sh
.venv/bin/python -m benchmarks.andes_reclus_stern_ledger
.venv/bin/python -m benchmarks.andes_reclus_stern_ledger --full
.venv/bin/python -m pytest -q tests/test_andes_reclus_stern.py
```

For a separate upstream comparison, use about 1 GB of temporary space outside the checkout and install Poppler and GDAL command-line tools. The table entries contain original publisher URLs. Availability and exact ArcGIS response bytes can change. Inspect any failed hash separately. Supply each optional flag only for the original files you have acquired. `--directory` requires both the road queries and all nonmissing GeoTIFFs and automatically enables the full check.

```sh
set -eu
work="$(mktemp -d)"
src=data/sources/reclus-r1/stern
.venv/bin/python - "$work" "$src" <<'PY'
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
work, src = map(Path, sys.argv[1:])
for table in ("documents", "roads", "rasters"):
    with (src/(table + ".csv")).open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("http") == "404":
                continue
            target = work/row["file"]
            subprocess.run(["curl", "-fL", row["url"], "-o", str(target)], check=True)
            if sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(target)
PY
curl -fL https://data.mendeley.com/public-api/zip/rjnw46vbdw/download/2 -o "$work/patice.zip"
curl -fL https://raw.githubusercontent.com/consuelola/BOOM/6971f2dc2d5cf945006a06a680e35bda24564218/assets/Data/BOOMDataset.csv -o "$work/boom.csv"
.venv/bin/python -m benchmarks.andes_reclus_stern_ledger \
  --documents "$work" --directory "$work" --archive "$work/patice.zip" --boom "$work/boom.csv"
```

The comparison uses [the geographic windows](windows.npz) and [basin windows](basins.npz) at native resolution. Re-extraction uses GDAL without interpolation. Archive entries `keys` give station order, with arrays indexed by layer name, then station, north-to-south row, west-to-east column. The basin DEM arrays contain the first five (dry) sites only. Expanded versus initial groups and array sizes are in [the basin implementation](../../../../benchmarks/andes_reclus_basins.py) and [the grid description](../../../../benchmarks/andes_reclus_stern_grids.py). Stored values are little-endian float32 elevation or unsigned 8-bit cover. Raw-array SHA256 checks ignore ZIP timestamps. The [file receipt](../../../audits/reclus-r1/stern/files.json) separately identifies the distributed archives.

## Geographic data terms

[rasters.csv](rasters.csv) lists product, southwest tile corner, filename, HTTP result, SHA256 and source URL. At these latitudes GLO-30 posts use 2,400 columns and 3,600 rows per degree, GLO-90 uses 800 and 1,200. Native tiles own the north and west posts. WorldCover uses 12,000 cells per degree in each direction. The initial windows span 3 × 3 posts for GLO-90, 11 × 11 posts for GLO-30 and 183 × 115 cells for each cover edition. Larger windows support the basin tests. Treat absent DEM tiles as unavailable and WorldCover code 0 as unclassified. Only code 80 designates water here. Reproduce the following credits with the extracts and derivatives.

[ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) and [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221), Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The map uses a custom palette.

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30 or Copernicus WorldDEM™-90. Distribution and onward redistribution of the terrain data and derivatives are subject to [the Copernicus DEM licences, including Article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf). No endorsement is implied.
