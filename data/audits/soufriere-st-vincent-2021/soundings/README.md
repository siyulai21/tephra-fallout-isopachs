# Which directions can the regional atmosphere support?

[Time and phase checks](../timing/README.md) · [Barbados evidence](../BARBADOS.md) · [Station and site bearings](directions.csv) · [Source profiles](profiles.csv) · [Winds](wind-vectors.csv) · [Code](../../../../benchmarks/st_vincent_soundings.py)

**On 10 April all three reporting stations measured winds towards the west at about 0.8 km above sea level and towards the east at about 14.2 km.** That contrast makes concurrent west-side fallout on St Vincent and eastward dispersal towards Barbados plausible. The soundings supply no ash measurements. The nearest was launched about 185 km from the volcano. We cannot determine the source pulse, fallout thickness or path of the ash from these winds.

This is an exploratory check added after the U1 and U2 fitting decisions. It uses radiosondes observed in the region and does not alter any observation, origin, method or likelihood.

![Wind directions and eastward speeds in 61 profiles during April 2021](winds.svg)

## Timing and regional differences

Each date has nominal 00 and 12 UTC columns. Launches precede these times by up to 71 minutes in this subset. The balloon ascends and drifts while taking measurements. For the 10 April 12 UTC sounding at Le Raizet the nominal time is 35 minutes after launch. The 150 hPa measurement came at 12:14:54 UTC, from the reported elapsed time of 49 min 54 s. At Barbados and Trinidad the level times are missing. Do not date all measurements at their nominal hour or interpret a single level as the wind above St Vincent.

| Station and vent distance | Launch, 10 April UTC | 925 hPa wind **towards** and speed | 150 hPa wind **towards** and speed | Median eastward component, 400–100 hPa |
|---|---:|---:|---:|---:|
| Grantley Adams, Barbados, 185 km | 11:04 | 235° at 6.7 m/s | 110° at 23.1 m/s | 15.7 m/s |
| Le Raizet, Guadeloupe, 326 km | 11:25 | 228° at 6.0 m/s | 114° at 26.5 m/s | 24.2 m/s |
| Piarco, Trinidad, 304 km | 11:28 | 270° at 7.2 m/s | 115° at 22.6 m/s | 3.8 m/s |

The dates bracket a sequence of pulses. The first assigned U2 spike was at 09:35 UTC that day. The agreement at these two levels is an incomplete summary. At Piarco on the same nominal sounding, half of the six standard levels from 400 to 100 hPa have westward components. The other two stations have eastward components at all six. At 700 hPa flow is towards 100° at Barbados, 77° at Guadeloupe and 295° at Trinidad. Variability at intermediate heights is substantial even within a few hours on one day.

Across the 61 profiles, the 925 hPa wind has a westward component in 60, the 150 hPa wind an eastward component in 59. Both conditions hold in 58. All three exceptions are at Le Raizet, with a weakly eastward component at 925 hPa on 14 April and weakly westward components at 150 hPa on 21 and 22 April. The same broad directional tendency is present under aggregation. The [pressure-group check](pressure-groups.csv) has a westward component in 121 of 122 standard readings at 1000 and 925 hPa. At 400, 300, 250, 200, 150 and 100 hPa 323 of 366 are eastward, 42 westward and one has zero eastward component to numerical precision. The 850, 700 and 500 hPa subset has 46 eastward and 136 westward readings out of 183. These counts include quiet intervals, with repeat launches at the same three stations. They are descriptive. They do not represent independent trials, the area under each wind regime or the time spent by tephra at each height.

[Taylor et al.](https://doi.org/10.5194/acp-23-15209-2023) Fig. 4 and §3 give an ERA5 profile with westward winds at low levels, a shift to the east and another shift back west in the stratosphere. The soundings provide a local check on vertical shear across the wider region. They are not fully independent validation of the reanalysis, since observations of this type may be assimilated into it. A single direction at one altitude is particularly weak evidence for assigning a far-field catch to one eruption unit.

## Arrival clocks as a scale check

[All arithmetic comparisons](displacement-clocks.csv) · [Source observations](../airport-weather.csv) · [Collection intervals](../timing/collection-overlap.csv) · [Spike times](../timing/cole-table6.csv)

For each earlier Cole spike time, divide the surface displacement by the time to an observation clock. This gives the mean along-route progress required **if** the ash began at the adopted origin at that time and reached that location by that clock. It ignores vertical motion, plume dynamics, particle fall speeds, changing heights, differing wind fields, path curvature and the distinction between an observation and first arrival. All earlier events are retained, with the opening of 2,3,4 used for the sustained phase. This exercise supplies neither an admissibility threshold nor physical trajectories.

- **Grantley Adams.** The first recovered airport `VA` weather code in the search window is 12:26 UTC on 10 April. Use the IGRA station location as a proxy for this airport. Its 185.472 km distance differs from the two reported dry catches (169.805 and 175.458 km). Progress by 12:26 from the 07:24, 09:35, 10:47 and 12:02 spikes would require 10.2, 18.1, 31.2 and 128.8 m/s, respectively. At the 12 UTC pressure levels the greatest projection towards the airport is 22.7 m/s in Barbados, 25.6 in Guadeloupe and 21.7 in Trinidad. The final two speeds exceed those observations. There is no physical speed cap implied by the three soundings. The weather code alone cannot distinguish an earlier pulse from the first U2 material.
- **Ratho Mill.** The initial dry catch SV_13 closed at 09:40 UTC if ECT is the local clock. Reaching it from the 09:35 spike at a ground distance of 22.538 km would require about 75 m/s southward in five minutes. Earlier fallout is more plausible under ordinary regional wind transport. We cannot exclude a contribution purely by timing. Later collection intervals overlap several U2 pulses.
- **Worthing.** The 12 April BB_02 interval starts at 10:00 UTC and ends at 15:00 UTC under the local-clock interpretation. For a 07:59 spike those endpoints correspond to 24.2 and 6.9 m/s. Only Piarco has profiles on 12 April. The table also preserves the reading with the unlabelled clock interpreted as UTC. Neither clock establishes that this sample represents the total of U2 or the entire deposit.

## Data coverage and source

Durre, Imke, Xungang Yin, Russell S. Vose, Scott Applequist, Jeff Arnfield, Bryant Korzeniewski and Bruce Hundermark (2016). [Integrated Global Radiosonde Archive (IGRA), Version 2](https://doi.org/10.7289/V5X63K0Q). NOAA National Centers for Environmental Information. Subset of IGRA 2.2 for the stations below, 8–23 April 2021 inclusive by nominal UTC day, accessed **14 December 2026 UTC**. See [metadata and use constraints](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc:C00975/html). NOAA and NCEI provide the observations without warranties of accuracy or completeness. The transcription, clock choices and interpretation here are our responsibility.

The [station list](https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt) was screened for 9° < latitude < 17°, 64° W to 58° W exclusive, and a station history spanning 2021. The list snapshot has SHA-256 `5f1545af3777836609732f2eadda6ae9f92a20e5d1514c06c97f6465ca12cdcd`. One entry has years and counts alone with no station ID or position. Nine identifiable stations plot in the rectangle, six with records ending before 2021. The three selected stations match their event-period header positions. Mobile platforms without fixed coordinates and stations outside the rectangle were outside this check. The archive omits April 12 profiles at Grantley Adams and April 11 and 12 at Le Raizet. A gap does not imply that no balloon flew.

| Source archive | Profiles | Reported levels | Standard levels | Event window SHA-256 |
|---|---:|---:|---:|---|
| [BBM00078954](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/BBM00078954-data.txt.zip) | 15 | 1,917 | 223 | `bcf557599063ad1dbcc5f9a407e7b5c833c894426f226b008c3771b6aef4052c` |
| [GPM00078897](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/GPM00078897-data.txt.zip) | 14 | 990 | 209 | `e9fa776e066cd94e4e108f33b9966e7cb3ce563aac3bfd19581b8a3c31baa9a2` |
| [TDM00078970](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/TDM00078970-data.txt.zip) | 32 | 4,060 | 473 | `712f50f8a76b620adab01fa145be61c351537f3aa054ed77d96bb5b52353b61b` |

The [station layout](https://www.ncei.noaa.gov/pub/data/igra/igra2-list-format.txt) and [report layout](https://www.ncei.noaa.gov/pub/data/igra/data/igra2-data-format.txt) describe the fixed-width records. The [profiles](profiles.csv) give release and nominal clocks, pressure and non-pressure source codes, counts of all level types, and station coordinates. The [standard-level extract](standard-levels.csv) includes all `LVLTYP1=1` records, with the original one-based level index in each report, minor type, elapsed clock, pressure in Pa, pressure and height flags, geopotential height in metres, wind direction **from** in degrees clockwise from north and speed in tenths of m/s. Pressure-level data come from `ncdc-gts`. Restricting the comparison to the same standard levels avoids counting every high-resolution ascent record as another independent observation.

- Infer launch day as the latest occurrence of `RELTIME` at or before the nominal hour. Verify the difference is at most two hours for this subset. The 16 Piarco midnight launches use the preceding date, including the 7 April release for the 8 April 00 UTC sounding. Only Guadeloupe supplies elapsed level clocks. Interpret `ETIME` as minutes and two-digit seconds. The flags `-9999` and `-8888` stand for missing and removed by quality checks. Leave them empty in the computed fields. Five heights are missing, and one high-altitude record lacks wind. All 671 records at the eleven levels in the graphic have wind.
- For speed `s` and reported direction `θ`, compute east and north components `(−s sin θ, −s cos θ)`. Convert to a downwind direction by adding 180° modulo 360°. A calm has no plotted direction. Wind shading is by eastward speed, with inclusive lower edges at −20, −10, −2, 2, 10 and 20 m/s. In the pressure groups, both components are summarised separately by the ordinary median, without weighting. No vertical interpolation or use of an assumed standard atmosphere.
- Use ellipsoidal WGS84 geodesics from the [adopted origin](../ORIGIN.md) to each station and four distinct [Horwell sample points](../../../sources/soufriere-st-vincent-2021/horwell-table1.csv). Project each vector on the initial site bearing rounded to 0.001° for the Barbados airport proxy, SV_12 (Richmond Vale Academy), SV_13 (Ratho Mill) and both dry catches in Barbados. All SV_13–15 clocks correspond to the same Ratho Mill site. Distances used for the timing calculations are rounded to 0.001 km. Reported digits support reproducibility and do not assess location accuracy.

## Reproduction

The first two commands use the public extracts only. The third verifies the live source against the event-window hashes and the full extract from those records, downloading about 102 MB when the cache is empty. Whole station archives change with new observations. A change in the file hash prompts a separate check of the selected windows. The original full-archive digests are pinned in the [reader](../../../../benchmarks/st_vincent_soundings.py). Each event digest covers all original headers and levels in order, preserving spaces and using one LF per line. Changed event records, coordinates or station selection require review. Add `--write` to regenerate derived products.

```sh
python -m benchmarks.st_vincent_soundings
python -m pytest -q tests/test_st_vincent_soundings.py
python -m benchmarks.st_vincent_soundings --cache /tmp/st-vincent-2021 --fetch
```

As a cross-check, a separate line-based extraction from `unzip -p` selected the same window in all three archives, with all 905 dates, indices, heights, pressure values, elapsed fields, wind speeds and wind directions agreeing. The offline tests re-evaluate projections by the cosine of the relative bearing and check the date rollover, missing profiles and clock calculations.
