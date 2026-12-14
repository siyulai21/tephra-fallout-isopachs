# Three river names, two location tests

Modern channels offer an imperfect check on the geographic alternatives. The two Río Tres Brazos readings in [Del Carlo et al. (2018)](../del-carlo/README.md) lie within **0.4 km** of the mapped river. The archive location is at least **9.5 km** away. This disagrees with the direction of the regional Fig. 1 check. At Juni Aike the printed UTM zone puts the point more than 400 km from the named river. Zone 19S brings it within 0.5 km.

[Distances](distances.csv) · [Feature inventory](features.csv) · [Sources](../../../sources/reclus-r1/hydrography.csv) · [Checksums](SHA256SUMS)

| Site | Location | Chilean named channel (m) | OpenStreetMap named channel (m) | DGA named point (m) |
|---|---|---:|---:|---:|
| RTB-1 | Table 1 | 364 | 326 | |
| RTB-2 | Table 1 | 319 | 279 | |
| RTB-1 and RTB-2 | BOOM | 9,526 | 15,126 | |
| RR-2 | Table 1 | 579 | 595 | 8,490 |
| RR-2 | BOOM | 7,648 | 7,625 | 13,626 |
| Juni Aike | Zone 18S | | 410,717 | 412,422 |
| Juni Aike | Zone 19S | | 391 | 479 |

This is a **post hoc** test prompted by large map and table discrepancies. We examined three named rivers available in the selected public layers. Río Tres Brazos and Río Rubens are section names. For Juni Aike, [Gómez Otero (1989–90)](https://bibliotecadigital.umag.cl/server/api/core/bitstreams/7af7a5fc-c8ef-4025-b8e3-1a38d09da3ad/content), pp. 48–49, places the study area near 52° S and 70°41′ W and puts Juni Aike 2 by the Río Gallegos Chico. [Prieto (1997)](https://bibliotecadigital.umag.cl/server/api/core/bitstreams/7648b94c-83ff-4327-9a04-e73a3f5afb0d/content), pp. 138–143, describes the section and excavation. Convert the [Stern et al. Table 1](../../../sources/reclus-r1/S11-T1.csv) numeric pair 385588 E, 4237589 N under each candidate WGS84 zone without moving the point to the river. [Paper and licence](../../../sources/reclus-r1/AREA.md). Do not infer a specific excavation pit, riverbank or survey accuracy from this check.

## Evidence and limitations

The [two](https://www.arcgis.com/home/item.html?id=6d8c8fece73a44ab99f136bcc56bd4c2) [copies](https://www.arcgis.com/home/item.html?id=81ddc3d2b5834e059913524457a38bd0) of Chilean hydrography yield the same six ArcGIS features, including attributes and geometry, after sorting by ID. Count them once. The [DGA shared-water inventory](https://www.arcgis.com/home/item.html?id=9643df7a8f6f47b991280af67da1975d) is a **point** inventory. Feature 498 gives Río Gallegos Chico at UTM 19S 386060 E 4237670 N. The point need not be the nearest reach of that river. The Chilean line query returns no matching Río Gallegos Chico, and neither service returns Chorrillo Rosario in the query window. A missing name is no evidence of local absence.

Use © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), via the [Geofabrik Chile extract](https://download.geofabrik.de/south-america/chile.html), archive `chile-260101-free.shp.zip`. Names match the included three features exactly across 16 way IDs in the waterways table. Source geometries and BOOM coordinates remain with their providers. Coverage and labelling of tributaries differ between the line products. Their agreement in direction can occur despite different network extent. Upstream dependence is unknown. Treat the products as sensitivity checks, never independent replications. Locality names can cover an entire valley and river courses can change.

Use WGS84 azimuthal equidistant centred on each tested point. Split straight lon/lat segments at 0.0005° maximum spacing before projecting, then take the minimum distance to all parts of that named watercourse. Repeat in the regional Lambert azimuthal equal-area projection used in the [figure check](../del-carlo/README.md), converting kilometres to metres. Use DGA GeoJSON positions for point distances. The largest projection change is below 27 m, at the distant zone-18S candidate. Reported decimetres allow numerical replay and do not imply knowledge of channel or field positions at that precision.

## Replay

Use the same `BOOM_CSV` as in the [station check](../../../sources/reclus-r1/D18.md). The first command verifies the public receipts and station calculations. For the full run, the download below requests only two complete ZIP members with their local headers. The service should return the exact ranges. If only the full archive is available, extract the listed *inclusive byte ranges of the ZIP itself* to the same local filenames. Do not unpack them first. Preserve ArcGIS feature IDs, geometry and attributes. Raw response hashes are recorded, and the replay verifies explicitly sorted GeoJSON features so a harmless return-order change is allowed.

```sh
.venv/bin/python -m benchmarks.andes_reclus_rivers
work=$(mktemp -d)
.venv/bin/python - "$work" <<'PY'
import csv, pathlib, subprocess, sys
with open("data/sources/reclus-r1/hydrography.csv") as f:
    for row in csv.DictReader(f):
        dest = pathlib.Path(sys.argv[1]) / row["file"]
        bounds = ["--range", row["range"]] if row["range"] else []
        subprocess.run(["curl", "--fail", "--location", *bounds,
                        "--output", str(dest), row["url"]], check=True)
PY
.venv/bin/python -m benchmarks.andes_reclus_rivers \
  --directory "$work" --inventory "$BOOM_CSV"
.venv/bin/python -m pytest -q tests/test_andes_reclus_del_carlo.py
```

[Computation](../../../../benchmarks/andes_reclus_rivers.py) · [Tests](../../../../tests/test_andes_reclus_del_carlo.py)
