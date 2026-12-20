# Elevation for observation and isopach maps

The map generator reprojects surface elevation into each vent-centred equal-area frame. Green lowlands, tan uplands and brown ridges combine with northwest hillshade. By default one GSHHG 2.3.7 mask supplies the land, ocean and lake fill and the shoreline outline. The atlas uses full-resolution GSHHG up to 0.3 km per projected map sample, high resolution up to 1.5 km, and intermediate resolution at broader scales. Natural Earth supplies place names. The thickness legend refers to the site markers. [GSHHG assets and licence](../shorelines/README.md)

| Frame span | Preferred elevation grid |
|---|---|
| Up to 45 km | Copernicus GLO-90, nominal 3 arc-seconds |
| Up to 365 km | NOAA ETOPO 2022, 15 arc-seconds |
| Up to 1,450 km | NOAA ETOPO 2022, 60 arc-seconds |
| Worldwide fallback | NOAA ETOPO 2022, 120 arc-seconds averaged from the 60 arc-second grid |

The preferred crop must cover the entire frame. The renderer tries coarser grids when needed. The offshore tile at 14° N, 119° E is absent from the Copernicus feed. The overlapping crop uses ETOPO wherever Copernicus has no cells. Elevations are rounded to whole metres and floored at zero for display. Overlapping borders support global interpolation at tile seams and the antimeridian. [Source tiles, crop bounds and hashes](source.json)

NOAA ETOPO is distributed under CC0 1.0. [NOAA source and licence](https://doi.org/10.25921/fd45-gt74)

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90. Subsequent redistribution of the Copernicus-derived arrays and imagery is subject to the obligations in article 6 of the GLO-90 licence. [Copernicus GLO-90 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf)

To rebuild the pinned assets, put the named GeoTIFFs from the receipt in one directory and run this command with GDAL and the repository’s Python dependencies installed.

```sh
python -m benchmarks.build_observation_relief /path/to/geotiffs
python -m benchmarks.principal_input_figures
python -m benchmarks.principal_input_figures --verify
```

For a new frame outside the packaged crops, project its perimeter back to WGS84 and round the bounding box outward to the target grid with interpolation padding. Add the source GeoTIFF filenames, URLs and digests to `geotiffs` in the receipt. NOAA’s 15-arc-second filenames identify the tile’s **northwest** corner. Add the new window to `tiles` using the desired arc-second spacing, a unique array key and the affected plate names. Rebuild from the pinned sources, then check the actual output against the coastline, insets and site symbols. Keep the global fallback for frames that extend beyond the regional crops.

For the Laacher See and Campanian atlases, additional 3- and 15-arc-second windows cover the close-ups and regional maps. Each window lists its source rasters and WGS84 bounds. The 15-arc-second background fills the missing offshore Copernicus tile N39E014. Use the GeoTIFFs named in the supplement with `python -m benchmarks.build_european_relief /path/to/geotiffs`. [European crop definitions and checksums](european-sources.json)

## Isopach plates

The three-scale isopach renderer selects the finest packaged crop that covers the map panel at its span. The closest frames can use Copernicus GLO-30 (1 arc-second) or GLO-90 (3 arc-seconds). Wider views use ETOPO 2022 at 15, 60 or 120 arc-seconds. Water and coastlines use GSHHG with the [documented local replacements](../shorelines/README.md#regional-water-masks). Each plate’s rendering receipt gives the resolution and the asset fingerprint. [Isopach crop definitions and source hashes](isopach-sources.json)

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

Run `python -m benchmarks.build_isopach_relief /path/to/geotiffs` with GDAL and the pinned source files to regenerate the isopach crops.

Eight additional crops cover southern Kyushu and Hokkaido for the Ōsumi and Spfa-1 maps. Download the signed GeoTIFFs listed in the regional inventory to one directory. To reproduce those crops, pass the inventory path to both `--manifest` and `--output` in the same command. [Japanese caldera crop bounds, source URLs and hashes](caldera-sources.json)

The Cordón Caulle and Tōya inventories include Copernicus GLO-90 for Andean sections, the Towada road cuts and individual Shimokita and Okushiri stations, and NOAA ETOPO for larger frames. Source tile URLs, hashes, crop bounds and output hashes are in the regional receipt. Run the shared rebuild with that receipt as both the manifest and output. [Regional receipt](toya-caulle-sources.json) · [Rebuild script](../../../../benchmarks/build_isopach_relief.py)

## Airfall surveys

The [survey receipt](surveys-sources.json) covers Fuji, Kikai, Taupō, Hudson, Mocho-Choshuenco, Vesuvius and Mount St. Helens. The four Mocho-Choshuenco surveys also use the [southern Andes crops](toya-caulle-sources.json). Separate receipts cover [El Chichón](mexico-sources.json) and [Askja](iceland-sources.json). Close views use Copernicus GLO-90 with ETOPO 2022 for wider areas and marine coverage. Each receipt lists source URLs, checksums, grid spacing and exact bounds. The same regional tiles serve the observation plates and modeled contours.

The [coastal survey receipt](coastal-sources.json) covers Calbuco, the Chaitén area and La Palma. Calbuco uses 1″ GLO-30 at spans up to 25 km where the lake crop covers the panel, then 3″ GLO-90 up to 65 km. For the two southern Andean cases wider views can use the existing Cordón Caulle regional tiles. La Palma uses 1″, 3″ and 15″ at observation map spans up to 25, 75 and 365 km. Two adjacent Copernicus tiles include land west of 18° W. The relief may predate the 2021 deltas. The [local water layers](../shorelines/README.md#regional-water-masks) apply only to the map imagery.

The [Ecuador receipt](ecuador-sources.json) covers El Reventador. Copernicus GLO-90 resolves the Andes and NOAA ETOPO 2022 supplies the regional view. See [field and relief sources](../../../../data/sources/reventador-2002/README.md) for attribution.

The [Alaska receipt](alaska-sources.json) covers Aniakchak. Four Copernicus GLO-90 tiles supply the caldera view. At this latitude the native grid has 4.5″ longitude and 3″ latitude spacing. The display resamples it onto a 3″ grid. NOAA ETOPO 2022 supplies the wider 15″ grid and the background under the fine crop. This modern relief locates preserved sections. It cannot recover the 1931 crater surface.

After downloading the named source rasters, rebuild from the repository root.

```sh
assets=src/empirical_isopach/assets/relief
for receipt in surveys mexico iceland coastal alaska ecuador
do
    python -m benchmarks.build_isopach_relief /path/to/geotiffs \
        --manifest "$assets/$receipt-sources.json" --output "$assets/$receipt-sources.json"
done
```

## St Vincent

[Provenance, licences, attribution and file hashes](st-vincent-sources.json) cover the 1″ island, 3″ survey and 15″ regional tiles. Copernicus elevation is a reference surface. The summit and fresh coastal deposits may have changed during the eruption. Preserve the source credits and conditions with all derived maps.
