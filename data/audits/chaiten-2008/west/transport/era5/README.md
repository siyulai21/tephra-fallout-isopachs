# Chumildén · testing the wind direction at finer resolution

**The broad pattern on 28 May is credible, but the alignment over Chumildén is fragile.** At 06 UTC the nearest ERA5 cells agree with both coarse reanalyses in the ±22.5° direction screen from near 1.5 km to above 4 km. Interpolating the vectors at the actual vent moves the lowest wind outside this sector. At 12 UTC the two coarse products still pass, while ERA5 puts the low wind nearly due west and the middle and upper winds close to north. This disagreement matters for interpreting an ash report from a site northwest of the vent.

[Design fixed before reading this archive](PLAN.md) · [Source, attribution and replay](../../../../../sources/chaiten-2008/era5/README.md) · [Coarse comparison](../wind/paired-layers.csv) · [Sites and levels](sites.csv) · [Grid counts](grid.csv) · [All time slots](columns.csv) · [Totals](totals.csv) · [Spatial weights](weights.csv) · [Calculation record](comparison.json)

## The observations that prompted this check

[SERNAGEOMIN report 16, §1, 29 May](https://www.ign.gob.ar/descargas/cnuggi/chaiten.pdf#page=61) describes the **previous day**. The upper plume moved north to north-northeast with the column at 3.5–4.0 km above sea level. Lower orographic winds from the east spread ash westward, affecting the coast between Chaitén and Chumildén and Isla Talcán. Dense ash haze prevented overflights. This is strong contemporary evidence for layered transport in the region. It supplies no local thickness on 28 May. The date of the [2 mm layer reported on 2 June](../../README.md) remains open.

The [coarser analysis](../wind/paired-slots.csv) already identified 28 May 06 and 12 UTC before the [ERA5 plan](PLAN.md) was recorded. We deliberately challenged the apparent agreement with a much closer grid. The ERA5 grid spacing here is approximately 20 km east–west and 28 km north–south. The nearest vent cell is 12.4 km away and also serves as the nearest midpoint cell. Chumildén's nearest cell is 5.6 km away. All nine site/level tests per method are dependent.

## Detailed comparison

Directions point **toward** the destination, clockwise from north. UTC 06 and 12 correspond to 02 and 08 local time. The goal bearing is 339.26°, so the ±22.5° screen crosses north, from 316.76° through 0° to 1.76°. The direction columns below are in degrees. Speeds are in m/s. The last column counts ERA5 cells within this sector at ≥2 m/s among all 49 surrounding nodes.

| UTC 28 May | hPa | NCEP1 | 20CRv2 | ERA5 nearest vent | ERA5 interpolated vent | Speed at vent, interpolated | ERA5 interpolated midpoint | ERA5 interpolated village | Grid match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 06 | 850 | 343.6 | 0.0 | 325.9 | 306.1 | 2.5 | 327.8 | 340.8 | 26 |
| 06 | 700 | 344.2 | 0.5 | 346.8 | 347.1 | 9.5 | 346.5 | 346.2 | 49 |
| 06 | 650 | — | — | 349.0 | 349.2 | 11.6 | 348.9 | 348.8 | 49 |
| 06 | 600 | 352.5 | 351.1 | 352.6 | 352.5 | 12.7 | 352.7 | 352.7 | 49 |
| 12 | 850 | 324.6 | 0.0 | 254.9 | 250.9 | 2.9 | 255.4 | 258.9 | 2 |
| 12 | 700 | 348.6 | 356.6 | 354.6 | 355.3 | 8.8 | 354.7 | 354.2 | 49 |
| 12 | 650 | — | — | 0.1 | 0.9 | 10.2 | 0.2 | 359.5 | 44 |
| 12 | 600 | 352.2 | 350.4 | 2.0 | 2.4 | 10.5 | 1.8 | 1.0 | 28 |

Heights of the four levels at the interpolated vent at 12 UTC were 1.53, 3.05, 3.62 and 4.23 km in geopotential metres divided by 1,000. The 650 hPa layer better represents the reported plume top than 600 hPa on this occasion. At 12 UTC that change brings the upper wind just inside the sector at all three interpolated locations. The 850 hPa disagreement remains. All three ERA5 levels together pass at 26 of 49 cells at 06 UTC and two of 49 at 12 UTC, using either upper level and the speed floor.

## Agreement over the selected times

This test requires all three positions and all three specified layers to pass simultaneously. Where included, the two coarse products must also pass at their own nearest cells at the same UTC time and the three shared levels. The denominators are **59 times through the calendar day of the visit**, including 32 uniformly sampled 12 UTC times and 27 additional samples on nine focus days. Timing within the visit day is unresolved. Entries give passing times, first without and then with the ≥2 m/s restriction.

| Required locations and levels | ±22.5° | ±45° | ±10° | Angular span of locality |
|---|---:|---:|---:|---:|
| ERA5 nearest, 850/700/600 | 1 / 1 | 5 / 5 | 0 / 0 | 0 / 0 |
| ERA5 interpolated, 850/700/600 | 0 / 0 | 5 / 4 | 0 / 0 | 0 / 0 |
| ERA5 nearest plus both coarse products | 1 / 1 | 3 / 3 | 0 / 0 | 0 / 0 |
| ERA5 interpolated plus both coarse products | 0 / 0 | 3 / 2 | 0 / 0 | 0 / 0 |
| ERA5 nearest, 850/700/650 | 1 / 1 | 7 / 7 | 0 / 0 | 0 / 0 |
| ERA5 interpolated, 850/700/650 | 0 / 0 | 6 / 5 | 0 / 0 | 0 / 0 |

All qualifying narrow times are 28 May 06 UTC. No full-position narrow match appears among any of the 34 regularly sampled 12 UTC times including the two days after the visit. At ±45° and ≥2 m/s with 850/700/600 hPa, all three ERA5 and both coarse columns pass at 28 May 00 and 06 UTC for either ERA5 sampler, with an extra nearest-only match at 29 May 00. The two 00 UTC samples correspond to the previous local evening. No three-level ERA5 column in the grid passes even the broad speed-filtered criterion during the eight samples after 2 June.

These counts describe specified screens on an unevenly sampled grid. They cannot estimate event frequency. A vertically sheared path can carry material into a sector without meeting this strict simultaneous-direction test. An aligned column can also carry no ash whatsoever. Neither spatial interpolation nor selecting the reported upper height resolves the wind near a steep caldera, the time of ashfall or subsequent redistribution.

## Reproduction and field meanings

[Source checks](../../../../../sources/chaiten-2008/era5/README.md) establish exactly which archive cells were used. Run `python -m benchmarks.andes_chaiten_era5_compare --verify` for the offline [comparison](../../../../../../benchmarks/andes_chaiten_era5_compare.py) and `python -m pytest -q tests/test_andes_chaiten_era5.py` for independent controls. The additional surface pressure mask was specified before viewing the values, after the wind-only retrieval. None of the retained 850–600 hPa cells fell below the regional model surface. The real terrain can differ sharply.

* `sites.csv` contains three positions by two methods. The midpoint bisects the WGS84 geodesic. Nearest is nearest in grid coordinates. Bilinear interpolation acts on eastward and northward components, using the same weights for geopotential. Height equals geopotential divided by 9.80665 m/s². Here `surface_pa` is the **minimum** pressure among contributing cells. Any below-ground contributor suppresses direction and speed. Calm winds have no direction.
* `grid.csv` counts all 49 cells by time and pressure. Read the individual raw vectors in the [source](../../../../../sources/chaiten-2008/era5/era5.csv.gz). `columns.csv` counts simultaneous three-level passes for each sampling method. Each time has three positions, 49 grid cells or one combined ERA5/coarse requirement according to `method`. `totals.csv` counts times where all of those members pass. `extra` groups the additional focus samples, never the once-daily 12 UTC observations.
* `narrow`, `broad` and `within10` mean ±22.5°, ±45° and ±10°. The last of these and `entity` and `locality` were motivated by the earlier coarse results. The latter two use the angular extrema of modern census polygon vertices, ignoring distance. They do not imply a sampled village boundary in 2008. The suffix `_ge2` requires a speed of at least 2 m/s at every included level.

Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
