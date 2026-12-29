# ERA5 subset for the Chumildén check

**Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.**

Hersbach, H., Bell, B., Berrisford, P., Biavati, G., Horányi, A., Muñoz Sabater, J., Nicolas, J., Peubey, C., Radu, R., Rozum, I., Schepers, D., Simmons, A., Soci, C., Dee, D., Thépaut, J-N. (2023). Copernicus Climate Change Service (C3S) Climate Data Store. Accessed 14 Dec 2026 UTC.

* [ERA5 hourly data on pressure levels from 1940 to present](https://doi.org/10.24381/cds.bd0915c6). Eastward and northward wind and geopotential.
* [ERA5 hourly data on single levels from 1940 to present](https://doi.org/10.24381/cds.adbb2d47). Surface pressure used for the terrain mask.

Both products are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the hourly 37-level datasets publicly mirrored by [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html), described by [Rasp et al.](https://doi.org/10.1029/2023MS004019). This is a geographic and temporal subset, with variables selected, coordinate longitudes signed west, and arrays converted into a table. No endorsement is implied.

[Analysis and caveats](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/era5/README.md) · [Fixed design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/west/transport/era5/PLAN.md) · [Source table](era5.csv.gz) · [Artifact identity](archive.json) · [Remote objects and byte ranges](retrieval.csv)

## Content

Each of 67 UTC hours has 49 sites (42–43.5° S and 72–73.5° W in 0.25° steps) at 850, 700, 650 and 600 hPa. Each row contains UTC, pressure level hPa, latitude and longitude degrees, eastward `u` and northward `v` in m/s, geopotential `z` in m²/s² and the surface pressure `surface_pa` in Pa. Surface pressure repeats across levels. Geopotential is requested only at 12 UTC for 15 May and 26 May–4 June 2008. Other cells in this column are blank by design. The text preserves each original single-precision number through a decimal round trip.

The sampling grid and requested times are fixed before interpreting this archive. We added a co-located surface-pressure check to guard against subterranean winds. The pressure-level extract without this extra field gave the same values for every other column in all 13,132 rows. Ground resolution at the vent is limited even on this grid.

## Reproduction

[The reader](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/andes_chaiten_era5.py) validates the Zarr shape, dimensions, codecs and coordinate arrays against the expected UTC and pressure axes. It reads the specific C-Blosc v1 blocks needed for the subset via HTTP ranges and decodes the shuffled little-endian float32 byte lanes. The manifest records all requested objects or inclusive byte intervals, size and SHA-256. For 28 May 2008 12 UTC, direct full-array decoding through numcodecs agrees byte for byte at all 196 U-component values and 49 surface pressures. This controls the byte offsets, payload decoding and indexing. It cannot check biases in ERA5.

Run from the project root. Only fresh extraction requires the extra codecs. The public download is about 437 MB before HTTP overhead. A cached rerun takes no network access.

```sh
python -m benchmarks.andes_chaiten_era5 --verify
python -m benchmarks.andes_chaiten_era5_compare --verify

# Optional external replay. Use a disposable codec directory.
work=$(mktemp -d)
uv pip install --no-deps --target "$work/codecs" lz4==4.4.5 numcodecs==0.16.5
PYTHONPATH="$work/codecs:$PWD" BLOSC_NTHREADS=1 python -m benchmarks.andes_chaiten_era5 \
  --cache "$work/blocks" --retrieve --verify
```

An upstream repack or change in the mirrored archive can alter the range hashes. Review differences before updating the inventory. The offline analysis needs no cloud account, upstream archive or codec packages.
