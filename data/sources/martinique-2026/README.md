# A modern geographic reference for Montagne Pelée

© IGN, **BD TOPO® 3.5**, Martinique D972, edition **15 June 2026**. Derived station checks, names and high-water land mask distributed under the source [Licence Ouverte / Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/Etalab-Licence-Ouverte-v2.0.pdf). Credit IGN, the edition date and this transformation when reusing the derivatives. The [official dataset](https://www.data.gouv.fr/datasets/bd-topo-r) lists licence `lov2`. The [edition feed](https://data.geopf.fr/telechargement/resource/BDTOPO/BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15) lists the [70,168,843-byte archive](https://data.geopf.fr/telechargement/download/BDTOPO/BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15/BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15.7z). Retrieved 14 December 2026. Archive SHA-256 `617b3cdb5dd0f59319211d3fae370da68c435054b435a48920e4275d4eed2b7a`.

[Rebuild code](../../../benchmarks/martinique_ign.py) · [Shoreline checks and historical limits](../../audits/martinique-2026/README.md) · [Topology and hashes](../../audits/martinique-2026/topology.json)

## Contents

* `limite-terre-mer.csv.gz` includes all 281 records in `HYDROGRAPHIE/LIMITE_TERRE_MER`, both levels, dense vertices intact. Coordinates are easting and northing in **RGAF09 / UTM zone 20N**, EPSG:5490, metres. Source row numbers start at 1. Every source vertex is exactly on the 0.1 m grid at the precision supplied. Geometry is two-dimensional WKT. `NIVEAU` reads `Plus hautes eaux` or `Plus basses eaux`. All records are validated in the source. `DATE_CREAT` and `DATE_MAJ` are record timestamps. The most recent edit is 19 March 2026. Scene and tide observation dates remain unknown. `SRC_COORD` specifies satellite or aerial imagery. IGN supplies `ACQU_PLANI` as photogrammetry (188), BDTopo (92) and orthophotography (1). `PREC_PLANI` gives 2.5 m for 280 rows and 3 m for one. The CSV preserves those attributes without assigning them as statistical errors to historical markers.
* [`references.csv`](references.csv) includes all `LIEUX_NOMMES/DETAIL_OROGRAPHIQUE` point records within 1,150 m of (697305, 1638152) and all `LIEUX_NOMMES/TOPONYMIE` records whose lowercased `GRAPHIE` belongs to the explicit geographic name list in the code. Raw order within each source layer is retained. The two sets cover eight summit-area features plus 66 toponym records, including duplicate names and distant homonyms. `layer` and `row` form the primary key. `name` preserves `TOPONYME` or `GRAPHIE`. Source IDs, validation status, provenance, dates and nominal position precision are included where available. Some apparent default dates are placeholders. Many names refer to whole districts or extensive features. A name match alone cannot locate a historical field reading.

## Replay

For the usual offline check and to write a local map, run from the repository root.

```sh
python -m benchmarks.martinique_ign --verify
python -m benchmarks.martinique_ign --vector results/martinique-ign-2026.geojson.gz
python -m benchmarks.martinique_ign --verify --vector results/martinique-ign-2026.geojson.gz
python -m pytest -q tests/test_martinique_ign.py
```

To replay the upstream extraction from the open archive, use a separate download directory outside the checkout. A 7-Zip extraction utility is needed only at this step. The published bytes have SHA-256 checks for the archive and all twelve required members. Both sets of geographic reference points and the complete waterline table are re-extracted and compared to the stored data. Omitting `--verify` rewrites the derivatives after the digest checks.

```sh
work=$(mktemp -d)
bundle=BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15
curl -fL "https://data.geopf.fr/telechargement/download/BDTOPO/$bundle/$bundle.7z" -o "$work/D972.7z"
echo "617b3cdb5dd0f59319211d3fae370da68c435054b435a48920e4275d4eed2b7a  $work/D972.7z" | sha256sum --check
7zz x -mmt=1 "-o$work/derived" "$work/D972.7z" -r 'LIMITE_TERRE_MER.*' 'TOPONYMIE.*' 'DETAIL_OROGRAPHIQUE.*'
python -m benchmarks.martinique_ign --archive "$work/D972.7z" --extracted "$work/derived" --verify
```

Only land–sea boundaries and selected place names enter this audit. No building, parcel, personal or other feature layers are required. The full archive is unnecessary for ordinary replay. The .prj and .cpg files specify RGAF09 / UTM zone 20N and UTF-8. Large WKT fields exceed the Python CSV reader’s default. The code temporarily raises and then restores the limit. Compare uncompressed hashes for gzip files across compression library versions.
