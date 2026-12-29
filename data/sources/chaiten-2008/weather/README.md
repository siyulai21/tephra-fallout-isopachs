# Weather and viewing evidence for western Chaitén

**These are diagnostics of transport and possible remobilization. No image or weather observation enters the thickness table.** See the [transport audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/README.md), [finer ERA5 fields](../era5/README.md), [path inputs](../kinematics/README.md) and [station evidence](../west/README.md).

[Original requests, files, sizes and SHA-256](originals.csv) · [Pressure and sigma winds](wind-grids.csv.gz) · [Hourly near-surface data](surface.csv.gz) · [Visual readings](scenes.csv) · [Candidate acquisition metadata](granules.csv).

The 112 original files were obtained 14 December 2026 UTC. These include 24 weather inputs, 76 satellite responses and 12 reference or control files. The request register uses the exact source URLs. All timestamps in the input tables are UTC. One reference day on each side of the main reporting window helps identify missing coverage and allocate complete local civil days.

## NOAA reanalyses

NCEP Reanalysis 1 and Twentieth Century Reanalysis V2 data provided by NOAA Physical Sciences Laboratory, Boulder, Colorado, USA, from [its website](https://psl.noaa.gov). We used the [NCEP/NCAR pressure](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.pressure.html) and [surface](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.surface.html) products and the [20CRv2 archive](https://psl.noaa.gov/thredds/catalog/Datasets/20thC_ReanV2/catalog.html). See [Kalnay et al. 1996](https://doi.org/10.1175/1520-0477%281996%29077%3C0437%3ATNYRP%3E2.0.CO%3B2) and [Compo et al. 2011](https://doi.org/10.1002/qj.776).

Support for the Twentieth Century Reanalysis Project dataset is provided by the U.S. Department of Energy, Office of Science Innovative and Novel Computational Impact on Theory and Experiment (DOE INCITE) program, and Office of Biological and Environmental Research (BER), by the National Oceanic and Atmospheric Administration Climate Program Office, and by the NOAA Physical Sciences Laboratory. [Project acknowledgments for V2](https://psl.noaa.gov/data/20thC_Rean/) also credit computing resources at Lawrence Berkeley and Oak Ridge National Laboratories.

* Fourteen NetCDF subsets span 1 May 00 UTC to 5 June 06 UTC 2008, every six hours. For each product we retain the grid node nearest the vent by axis and its four immediate cardinal neighbors. The centered labels refer to grid coordinates, without a subgrid adjustment to the vent or village. The two grids differ in resolution, height and topography. Neither resolves the coastline well.
* Pressure in hPa is stored in `level`. Height is geopotential height in m. The `sig995` rows use the model near-surface sigma level. They have no pressure-level height and cannot substitute for a 10 m anemometer. Eastward `u` and northward `v` are in m/s. `su` and `sv` are the available 20CRv2 component ensemble spreads on pressure levels. Missing spread fields stay blank. `surface_pa` is common to a grid column and time. Retain levels below terrain for inspection but mask levels with pressure at least the local surface pressure from the wind test.
* The extractor checks array order, coordinates, dimensions, units and the precision of the source fields. It converts east longitude to signed longitude and removes binary representation noise at integer Pa, integer m, 0.1 m/s for winds and 0.01 m/s for component spreads. The archived values are geographical and time extracts of the products.

## Near-surface measurements and soundings

[NOAA NCEI Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) fixed-width annual records for five stations and the [Integrated Global Radiosonde Archive](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive) station CIM00085799 Puerto Montt (73.0978°W, 41.4350°S, 87 m). See [Durre et al. 2018](https://doi.org/10.1175/JTECH-D-17-0223.1). Station list and format documentation are in the request register. The historical ISD [distribution notice](https://www.ncei.noaa.gov/pub/data/noaa/readme.txt) restricts redistribution of international records. **Obtain original observations directly from NCEI.** Keep the original data outside the project. Only summary counts and derived direction, speed-threshold and availability categories are provided here.

| ISD code | Station | Longitude °W | Latitude °S | Reports 1 May–5 June UTC |
|---|---|---:|---:|---:|
| 857990 | El Tepual Intl | 73.094 | 41.439 | 855 |
| 858300 | Chaitén | 72.700 | 42.917 | 11 |
| 858320 | Futaleufú | 71.817 | 43.200 | 23 |
| 858340 | Isla Huafo | 74.833 | 43.567 | 0 |
| 858360 | Alto Palena | 71.817 | 43.617 | 41 |

These are station-history locations. The 858300 observation file uses a different longitude, about 1.39 km west of the history entry. The 2008 WMO number also appears in the revised DMC airport catalogue. See the [station identity and report check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/rain/airport/README.md) before assigning the historical reports to a particular instrument.

The [2008 Ancud/Pupelde file](https://www.ncei.noaa.gov/pub/data/noaa/2008/858180-99999-2008.gz) returned HTTP 404. The Isla Huafo annual file returned no records during the window. Neither contributes a negative observation. The IGRA period archive is continually updated. We preserve a [digest of the actual 36-day block](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/wind/igra-period.sha256) in addition to the whole-file digest.

## Modeled local weather

**Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.**

[Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api), explicitly requesting `models=era5` and GMT. [Terms](https://open-meteo.com/en/terms) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Based on [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47), C3S Climate Data Store, Hersbach et al. (2023). See [complete attribution](../era5/README.md). Converted from four JSON responses to hourly tabular records with request and returned coordinates, without an endorsement by the providers.

These data run through 5 June 23 UTC. Airfield, vent, intermediate and village are request labels. The response includes a position and an elevation. In particular the vent and intermediate point use the same reported grid node with different elevations. Their winds are repeated information. Winds are speeds in m/s and meteorological directions from true north in degrees. Temperature is °C, precipitation and rain are mm, snowfall is cm and surface pressure is hPa. Gust values here are model diagnostics. The daily tables use the documented instantaneous field for ERA5 gusts and preceding-hour sums for precipitation. [Implementation](https://github.com/open-meteo/open-meteo/blob/66b7784e4ae3613a0a39db6c76b563e63e8f2c80/Sources/App/Era5/DownloadEra5Command.swift#L267-L273) selects ERA5 via the Climate Data Store [variable query](https://github.com/open-meteo/open-meteo/blob/66b7784e4ae3613a0a39db6c76b563e63e8f2c80/Sources/App/Era5/DownloadEra5Command.swift#L375-L380). Its [variable mapping](https://github.com/open-meteo/open-meteo/blob/66b7784e4ae3613a0a39db6c76b563e63e8f2c80/Sources/App/Era5/Era5Variables.swift#L70-L76) is `instantaneous_10m_wind_gust`.

## Satellite views

We acknowledge the use of imagery from [NASA EOSDIS Global Imagery Browse Services](https://www.earthdata.nasa.gov/engage/open-data-services-software/global-imagery-browse-services) and acquisition metadata from the [NASA Common Metadata Repository](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html), with MODIS Terra and Aqua data supplied by [LAADS DAAC](https://ladsweb.modaps.eosdis.nasa.gov/). The project stores readings and derived statistics. The WMS true-color renderings remain at GIBS. Obtain them via the registered requests. A daily rendering can blend several swaths.

* One WMS 1.1.1 display per platform per UTC date over 75–70°W, 44.2–41.2°S, EPSG:4326, 1344 × 1080 pixels. Readings are qualitative interpretations of shape and contrast. `sector` concerns visibility across the study area (clear, partial, blocked). `apparent` names a feature's extension from the vent area or an ambiguous, hidden or absent feature. These are neither calibrated reflectances nor ash labels.
* CMR granule metadata for MOD03 (C1379767668-LAADS), MOD02QKM (C1378579425-LAADS), MYD03 (C1379841358-LAADS), MYD02QKM (C1379759127-LAADS), version 6.1. The search box 72.83–72.63°W, 42.88–42.48°S spans both points. Daytime geolocation and radiance granules pair by platform, exact times and identical footprint vertices. The factual table uses CMR IDs and the four corner coordinates in original order. We did not process raw Level 1 radiances. See the [acquisition and parallax audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/modis/README.md) for viewing uncertainty.

## Reproduction

From the repository root with the tested dependencies installed. The offline check reads the public extracts, regenerates derived wind counts and viewing geometry and validates the transect inventory. It does not reobserve an image or recover raw station records.

```sh
.venv/bin/python -m benchmarks.andes_chaiten_weather --verify
.venv/bin/python -m benchmarks.andes_chaiten_transport --verify
.venv/bin/python -m benchmarks.andes_chaiten_modis --verify
.venv/bin/python -m benchmarks.andes_chaiten_transects --verify
.venv/bin/python -m pytest -q tests/test_andes_chaiten_weather.py
```

The optional source replay retrieves about 217 MB into a private directory. Follow the stated providers' access and use terms. The satellite transects require the registered PNG bytes. The controlled source extraction verifies quantities even if an archive has appended observations or changed metadata.

```sh
originals=$(mktemp -d)
.venv/bin/python -m benchmarks.andes_chaiten_fetch_weather "$originals" --groups wind satellite notes
.venv/bin/python -m benchmarks.andes_chaiten_weather --originals "$originals" --verify
.venv/bin/python -m benchmarks.andes_chaiten_modis --originals "$originals" --verify
.venv/bin/python -m benchmarks.andes_chaiten_transects --originals "$originals" --verify
```

The retrieval script preserves existing files, reports changed responses and accepts `--local` for an offline inspection. Use `--strict` with that script or the original-data weather and MODIS checks when working with an exact cache. The original collection passed strict inspection. A live repeat of the first NCEP request, for example, differed only in its NetCDF translation timestamp. A new digest requires review. Never certify changed observations by updating the source checksum alone.
