# Modern ground and surface data for the Pelée P5 elevation check

The [results](../../audits/pelee-p5-a/TERRAIN.md) compare twelve printed altitudes with two modern height products. [Download manifest](terrain-inputs.csv) lists the public files and the exact archive members, byte counts and SHA-256 digests. All retrieved on 14 December 2026. The current study uses summary statistics and derived coordinates. Original rasters, shapefiles and manuals stay outside Git. The public [range sources](RANGES.md), [two original readings per section](range-anchors.csv), [Table S1](table-s1.csv) and [Martinique shoreline source](../martinique-2026/README.md) are prerequisites.

## IGN ground heights

© IGN, [RGE ALTI®](https://www.data.gouv.fr/datasets/rge-alti-r), Martinique D972, [edition 21 October 2015](https://data.geopf.fr/telechargement/resource/RGEALTI/RGEALTI_2-0_5M_ASC_WGS84UTM20-MART87_D972_2015-10-21), distributed under [Licence Ouverte / Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/Etalab-Licence-Ouverte-v2.0.pdf). Credit IGN, edition date and these transformations when redistributing. The 5 m terrain model represents normal heights of ground. The package metadata gives a temporal extent of 2 February–6 March 2010, delivery metadata 24 June 2020 and feed update 23 October 2023. Only the first pair bounds the listed source epoch. Exact survey days by point are unspecified.

* `rge5.7z` is the unaltered RGE ALTI® 2.0 release. Twelve of the 74 elevation tiles suffice. Each ASCII file is a 1,000 × 1,000 grid of points in WGS84 / UTM zone 20N (EPSG:32620), elevation in metres in Martinique 1987 (MART87, EPSG:5756). The first centre has the easting and northing in the filename in km. ASC `xllcorner` and `yllcorner` are the lower left outside corner, so the lower left node is 2.5 m north and east of that corner. Row number increases south. The grid spacing is 5 m, with −99999 as missing value. The files do not share edge nodes.
* `source.shp` and `source.dbf` describe acquisition classes. Attribute codes 1, 2, 3 identify respectively 1 m laser topography and topo-bathymetry (Emq < 30 cm), 5 m topographic and bathymetric lidar and multibeam sounder (Emq < 50 cm), and 10 m laser topography (Emq < 80 cm). Code 0 reads NR throughout. The [archived dictionary](../../audits/pelee-p5-a/terrain-checks.json) retains the French fields exactly. EMQ denotes root mean square error. These source classes do not quantify the absolute vertical error of every output node. In particular the site positions, field instrument and heights of exposure above the mapped ground can add larger differences.
* The generic lineage statement in `IGNF_RGEALTIr_2-0_ASC_5M_WGS84UTM20_MART87_D972.xml` gives lidar precision as `0.10 et 0.30 cm` and aerial image correlation as `0.50 et 0.70 cm`, with external acquisitions at `2 et 7 m`. Sub-centimetre wording in the first two is suspect. Retain it as a discrepancy. Do not silently reinterpret it as metres or apply it to individual sites.
* The 2,848 ESRI polygon records include paths touching other parts or themselves. Feeding these directly to an area builder loses some areas. The reader nodes the rings at all intersections, builds exteriors and holes, and checks each GEOS area exactly against the signed area from the original, half-cell-offset coordinates with ESRI clockwise exteriors. All source areas together must equal the area of their union and the 74 tile footprints. Every sampled node must fall in exactly one class. No geometry is used for interpolation.

## River and shore geometry

© IGN, **BD TOPO® 3.5**, Martinique D972, [edition 15 June 2026](https://data.geopf.fr/telechargement/resource/BDTOPO/BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15), under the same Open Licence 2.0. For this check, `bd-06.7z` supplies all 2,117 validated `HYDROGRAPHIE/COURS_D_EAU` features. These include 492 named records and 1,625 without a toponym. The 2,314 parts are kept separate and searched in full. UTF-8 attributes and RGAF09 / UTM zone 20N (EPSG:5490) coordinates are verified by member digests. The edition label and individual modification timestamps are retained separately, including updates dated later than the edition label. Neither is a reliable channel-survey date. This is mapped linework with no demonstrated correspondence to the thalweg, the exact bank exposed or a particular flow regime.

The land masks at `Plus hautes eaux` and `Plus basses eaux` come from the [archived complete shoreline](../martinique-2026/limite-terre-mer.csv.gz) of the very same edition. Full shore replay is documented [there](../martinique-2026/README.md). Horizontal transformations use pyproj with easting first. EPSG:32620 ↔ 5490 uses the WGS 84 / RGAF09 transformation with stated 1 m horizontal accuracy in the installed PROJ database. This transformation does not reconcile height datums.

## Copernicus radar surface

The [GLO-30 cloud-optimized GeoTIFFs](https://copernicus-dem-30m.s3.amazonaws.com/readme.html) cover N14 W062. The XML identifies TDM1_DEM__04_N14W062 with TSX-1 and TDX-1 observations from 11 October 2011 to 24 December 2012. The 21 April 2015 timestamp identifies the underlying DEM generation. The metadata also include 24 July 2018 analysis and 18 October 2019 product creation dates. WorldDEM is a radar-derived digital **surface** model. Trees and structures may raise its elevations relative to bare earth. The terrain and radar observations have different sensing modalities and dates. They still share the landscape, projection assumptions and local geographic selection. Neither establishes the other as a validation truth.

The [product handbook, issue 6.1](https://dataspace.copernicus.eu/sites/default/files/media/files/2026-10/geo1988-copernicusdem-spe-002_producthandbook_i6.1.pdf) specifies geographic WGS84, heights in metres relative to the EGM2008 geoid (EPSG:3855), one arcsecond spacing here. The latitude and longitude steps correspond to roughly 31 m and 30 m horizontally. The handbook's global absolute vertical accuracy <4 m (90% linear error) and absolute horizontal accuracy <6 m (90% circular error) are aggregate specifications with local deviations possible. They do not describe these valleys individually. The height error mask (HEM, §1.2.5.3) models standard deviations from phase and coverage statistics. It excludes systematic and phase unwrapping errors. The −32767 flag indicates missing HEM in edited regions. It is not an elevation.

The five raster layers share a verified 3,600 × 3,600 point lattice, WGS84 EPSG:4326, geokey `GTRasterTypeGeoKey = 2`, tie point at longitude −62° and latitude 15° for column and row 0. Original eastern and southern duplicate edges were removed in COG conversion. Use native rows as `latitude = 15 − row/3600` and columns as `longitude = −62 + column/3600`, with no half-pixel shift and no overviews. To reduce dependence on edited or substituted elevations the audit requires original radar source flags `EDM = 1` (unedited), `FLM = 2` (unedited and unfilled) and `WBM = 0` (no water) jointly, in addition to finite elevation and the IGN land mask. Counts of the raw values are retained. Resampling during upstream product creation and nearby surface returns can still affect these nodes.

### Terms for Copernicus derivatives

[Original licence](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N14_00_W062_00_DEM/INFO/eula_F.pdf), especially Article 6, applies to downstream distribution and communication of the Copernicus material in this packet. Retain these notices and ensure subsequent users are bound by those obligations. No endorsement by the programme, provider or licensor is implied.

> produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved

> The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30

## Replay

Run from the repository root with the project environment. Offline verification recalculates survey hypotheses, checks coverage, elevation, range and support counts, and regenerates the compact summary from the archived tables.

```sh
python -m benchmarks.pelee_p5_terrain --verify
python -m pytest -q tests/test_pelee_p5_terrain.py
```

For full independent replay, obtain the public archives and auxiliary files in a fresh directory outside the repository. The shell example uses curl and a 7-Zip executable supporting listfiles. The 7-Zip step extracts only the listed members. The [reader](../../../benchmarks/pelee_p5_terrain_inputs.py) verifies all 30 hashes again and fails on ambiguous file matches.

```sh
work=$(mktemp -d)
python - "$work" <<'PY'
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from benchmarks.pelee_p5_terrain_inputs import INPUTS, centres, read

out = Path(sys.argv[1])
centres()  # also verify the manifest
rows = read(INPUTS)
for row in rows:
    if row["member"]:
        continue
    dest = out / row["file"]
    subprocess.run(["curl", "-fL", "--retry", "2", "-o", str(dest), row["url"]], check=True)
    if sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(dest.name)
    members = [r["member"] for r in rows if r["member"] and r["url"] == row["url"]]
    if members:
        listing = out / (dest.name + ".txt")
        listing.write_text("\n".join(members) + "\n", encoding="utf-8")
        subprocess.run(["7zz", "e", "-mmt=1", "-o" + str(out / dest.stem),
                        str(dest), "@" + str(listing)], check=True)
PY
python -m benchmarks.pelee_p5_terrain --upstream "$work" --verify
```

The archives are large. The example downloads two IGN bundles, five Copernicus images, a licence, the metadata XML and the handbook. An upstream version change must be reviewed before recomputation. The [summarizer](../../../benchmarks/pelee_p5_terrain.py) can rewrite only the four result tables and JSON from the pinned originals if `--verify` is omitted.
