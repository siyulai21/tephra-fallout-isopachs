# A finer pressure-wind check

This is an exploratory extension of the [transport plan](../PLAN.md). The analysis team has read the coarse-grid and station evidence and the MODIS true-color scenes for 15, 26–28 and 30–31 May and 1–3 June. In the nearest NCEP/NCAR Reanalysis 1 and 20CRv2 cells, all three shared levels (850, 700 and 600 hPa) passed the ±22.5° and 2 m/s screen in both products at 06 and 12 UTC on 28 May. The paired result disappears at ±10°. Before this extension we checked the WeatherBench2 archive's public ERA5 metadata, coordinates, compression and availability of range reads. **No wind values from this finer pressure product have yet been interpreted.**

## Questions

Can a finer grid resolve the disagreement at 850 hPa on 28 May? Do winds at 650 hPa, closer to the reported 3.5–4 km plume top, differ from those near 600 hPa? Do the signs of the directional changes persist between the vent and settlement? Is the comparison sensitive to neighboring grid points and angular tolerance? Do the visual search windows miss others at the fixed time of day?

## Design

* Use the ERA5 hourly 37-level 0.25° archive via the [public WeatherBench2 data guide](https://weatherbench2.readthedocs.io/en/latest/data-guide.html). Retrieve 12 UTC for **every day from 2 May to 4 June 2008**, inclusive. For local 15 May and the continuous period 26 May–4 June also retrieve 06 and 18 UTC on those dates and 00 UTC on the next date. UTC−04 applied throughout. These 67 times retain the same four daily samples as the coarse series for the focused days. Do not count the other days as having full daily coverage.
* Sample at 850, 700, 650 and 600 hPa. Preserve both vector components at all 49 nodes of the 7 × 7 grid centered on 42.75°S, 72.75°W. Inspect also geopotential heights at 12 UTC on the focused days if available. Validate the packing and indexing against published Zarr metadata and an independent decode of at least one entire archived wind chunk or an equivalent cross-check before relying on partial reads.
* Compare the nearest grid values with bilinear interpolation at vent, settlement and geodesic midpoint. Interpolate east and north components. Use the original 339.26° bearing and report the ±22.5° screen, ±45° sensitivity and results with and without the 2 m/s exclusion. Also check ±10° and the angular span of the census vertices already used as post hoc diagnostics. Count agreement over the three positions and the surrounding grid, with no independence assumption.
* Keep 850/700/600 hPa in the direct comparison. Replacing 600 hPa by 650 hPa is a separate diagnostic motivated by SERNAGEOMIN's description of the 28 May plume. Document unfavorable comparisons as fully as favorable ones.

A favorable vector is a regional transport opportunity. Wind at a fixed pressure is neither a trajectory nor a measurement of ash. A finer gridded reanalysis can still smooth steep terrain, misrepresent orographic winds and assimilate the same observations as other products. The new series shares a model with the ERA5 surface comparison. Avoid attributing a thickness or unique date to a visible feature or an aligned time.
