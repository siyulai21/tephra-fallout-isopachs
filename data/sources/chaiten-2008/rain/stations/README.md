# Where are daily gauge observations available?

The [station protocol](../../../../audits/chaiten-2008/west/transport/rain/STATIONS.md) extends the [DMC search](../dmc/README.md) to public archives. This inventory records which observations exist. It does not infer rainfall at Chumildén.

* [CR2 daily observations](https://doi.org/10.5281/zenodo.16989768) cover 886 series. The [local inventory](inventory.csv) retains all nine station codes within 80 km of the GeoNames settlement point, plus Valle Río Frío and Marín Balmaceda as controls from [Pierson et al. Table 1](https://doi.org/10.1007/s00445-013-0723-4). The `printed_gauge` field records the proposed correspondences. In the period 1 May–5 June 2008 the six other local series are entirely absent. Quemchi and Hornopirén have all 36 days. Castro 1 has 34. The nearest available series, Quemchi, is 69.0 km away. Each `−9999` is missing. No gap is treated as a dry day.
* The [storm-series archive](https://doi.org/10.5281/zenodo.14888350) lists 1,255 sites. Our [coverage check](storm-coverage.csv) retains all 13 within the same radius at 12, 24, 48 and 72 hours. No listed event overlaps this period, even allowing one extra day on either side. The archive contains selected storms. This absence carries no evidence for dry weather.
* Three Chaitén-area records, DGA 10683001 and 10683002 and DMC 420004, are relevant to [the airport discrepancy](../../../../audits/chaiten-2008/west/transport/rain/airport/README.md). A common place name cannot establish collector identity. The daily archive and gridded CR2MET are distinct products that can share input observations. No assumption of independent validation is justified by the download location.

[The receipt](availability.json) identifies each source file and its SHA-256, the plan hashes and the aggregate outputs. Retrieve the three files at the URLs listed there, under their given names in a private directory. Only selected header fields, geography and counts appear here. The [driver](../../../../../benchmarks/andes_chaiten_stations.py) checks the metadata layout, original dates, coordinates, durations and study interval. The offline check uses the stored summaries.

```bash
.venv/bin/python -m benchmarks.andes_chaiten_stations --verify
.venv/bin/python -m benchmarks.andes_chaiten_stations --verify --originals "$GAUGE_CACHE"
```

For the regional CPC and CR2MET inputs used by the station study see [the input list](../inputs.csv), [station positions](../gauges.csv) and [regional checksum record](../regional.json). NOAA CPC's gauge count is the reported number for a grid cell and date. It does not identify a particular observing site. The CR2MET precipitation product by Juan P. Boisier is [version 2.5](https://doi.org/10.5281/zenodo.7529682), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted a small set of station and local grid cells. Use `.venv/bin/python -m benchmarks.andes_chaiten_rain --verify` for the gridded summary, adding `--originals "$GRID_CACHE" --fetch` for a source replay from the published URLs.
