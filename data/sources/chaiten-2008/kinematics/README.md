# Chumildén path diagnostics · source data

[Design registered before the additional hourly data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/kinematics/PLAN.md) · [General wind evidence](../era5/README.md) · [Localities](controls.csv) · [Terrain](terrain.npz) · [Geographic provenance](domain.json)

## Settlements and rotated controls

We extracted the public [GeoNames Chile export](https://download.geonames.org/export/dump/CL.zip), accessed 14 December 2026 UTC, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 12 selected populated-place points (feature class P, code PPLX) include Chumildén, all four named neighbors inside ±22.5° of the same bearing, and seven points outside that sector. Selection uses WGS84 distance 32.2–42.2 km from the vent. The latitude, longitude, name, identifier and feature code come from the export. Our additions are the initial azimuth, distance, use and seven synthetic rotations calculated in the [domain script](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/andes_chaiten_path_domain.py). The rotated locations use the Chumildén distance exactly. They are not observations. Nor does the presence of a name in GeoNames establish that an area was inhabited or sampled in 2008. The daily country export can change. The recorded archive digest identifies which edition was used.

## Terrain derivative and terms

The terrain guard was produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90. Distribution and onward redistribution of this terrain derivative are subject to [the GLO-90 licence, including Article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf). Retain the required notices. No endorsement is implied.

Nine geographic tiles from the [public AWS distribution](https://registry.opendata.aws/copernicus-dem/) touch the grid or its halo. Each EPSG:4326 raster uses point registration with 1,200 posts per degree. We check the GeoTIFF registration and combine the relevant posts without resampling. `upper_m` in [terrain.npz](terrain.npz) is a 300 × 300 array with origin 73.5° W and 42° S at its upper-left **edge**. Increasing the row moves south and increasing the column moves east. Each 0.005° cell contains the maximum elevation in metres of its seven by seven native posts including both edges, plus one layer of posts around the perimeter. Thus each maximum considers 81 posts. This intentionally overstates obstructions along some paths. An additional 50 m margin is applied in the calculation, outside this array. The surface model postdates the eruption. It cannot resolve every local change or distinguish canopy height from terrain.

## Hourly wind source

Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

Hersbach et al. (2023). ERA5 hourly data on [pressure levels](https://doi.org/10.24381/cds.bd0915c6) and [single levels](https://doi.org/10.24381/cds.adbb2d47) from 1940 to present. Copernicus Climate Change Service Climate Data Store, accessed 14 Dec 2026 UTC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We subset the public 37-level hourly [WeatherBench 2 archive](https://weatherbench2.readthedocs.io/en/latest/data-guide.html). [Full author list, sources and decoder](../era5/README.md).

The [hourly extractor](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/andes_chaiten_path_winds.py) retains the 85 UTC hours from 27 May 00 to 30 May 12. The six-hour coarse interpolation needs the last three hours beyond the final permitted track. [wind.npz](wind.npz) stores `utc_hours` (hours since 1 January 1959 00 UTC), `hpa` (pressure levels), `lon` and `lat` (degrees), `u` east and `v` north in m/s and `z` geopotential in m²/s². The pressure fields are unmodified single-precision numbers ordered as hour, level, latitude, longitude. Surface pressure `sp` in Pa omits the level axis. [wind.json](wind.json) and [ranges.csv.gz](ranges.csv.gz) identify upstream objects and requested inclusive byte ranges. A full-object decode of the wind's east component and surface pressure on 28 May 12 UTC checks the partial read algorithm. Every value shared with the [earlier ERA5 extract](../era5/README.md) must match, including the noon geopotentials.

## Reproduction

From the project root, run these two commands offline.

```sh
python -m benchmarks.andes_chaiten_path_domain --verify
python -m benchmarks.andes_chaiten_path_winds --verify
```

For a geographic source replay, provide the nine GeoTIFFs and the matching edition of the Chile place export from [domain.json](domain.json).

```sh
python -m benchmarks.andes_chaiten_path_domain --tiles "$tiles" --cl-zip "$places" --verify
```

For an external weather replay use a local cache, optionally the same one used in the [earlier ERA5 check](../era5/README.md). Only the download needs extra codecs. To do a wholly independent replay, use an empty cache. The hourly reader keeps a small receipt and an array per hour to permit interrupted downloads to resume. Temporary compressed blocks can be released after the data and access receipts for one hour have been saved. Changed upstream bytes or code require review before using a different edition.

```sh
work=$(mktemp -d)
uv pip install --no-deps --target "$work/codecs" lz4==4.4.5 numcodecs==0.16.5
PYTHONPATH="$work/codecs:$PWD" BLOSC_NTHREADS=1 python -m benchmarks.andes_chaiten_path_winds \
  --cache "$work/blocks" --retrieve --verify
```
