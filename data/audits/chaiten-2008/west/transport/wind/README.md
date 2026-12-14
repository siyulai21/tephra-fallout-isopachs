# Wind direction and the Chumildén observation

**28 May stands out in the lower troposphere.** In two coarse reanalyses, all three examined layers point into the broad sector containing Chumildén at six common six-hourly times. Only two times, 06 and 12 UTC on 28 May, survive a ±22.5° directional test in every layer. No individual layer-time pair agrees in a ±10° test. Weather reports from Puerto Montt also support transport to the north, although they are far from Chumildén and disagree on several dates. This is evidence for an opportunity for transport. The amount and timing of deposition at the settlement remain unresolved.

[Study plan](../PLAN.md) · [Observation sources, rights and replay](../../../../../sources/chaiten-2008/weather/README.md) · [Summary, geography and hashes](transport.json) · [Finer ERA5 check](../era5/README.md) · [Kinematic checks](../kinematics/README.md)

## How to read the counts

From the adopted vent the settlement proxy lies 37.20 km away at azimuth 339.26°. All bearings below indicate where air moves. For reported *from* directions the analysis adds 180° and wraps through north. For eastward and northward wind components it uses `atan2(east, north)`. The [fixed screen](../PLAN.md) is ±22.5°, with a ±45° comparison, with and without dropping speeds below 2 m/s. At 2 m/s, a straight 37.20 km trip takes more than five hours. These speeds are a scale check and say nothing about ash lifting or settling thresholds. Calm, variable, unreported and unsupported winds are distinguished from reported vectors outside the sector.

The counting window is **2 May–2 June 2008 by civil date**, including the entire visit day. It spans 32 days, 128 six-hour slots and 768 hourly labels. Every local day uses the historical `America/Santiago` offset UTC−4, checked for each input date. A day begins at 04 UTC, so the first local-day reanalysis sample is at 06 UTC. The 00 UTC sample on 28 May belongs to 27 May locally. The first day does not cover the preceding local evening or resolve eruption onset. The [raw weather inputs](../../../../../sources/chaiten-2008/weather/README.md) include 1 May. The supplemental 3–4 June interval checks conditions after the reported visit. Station surface tables are grouped directly in UTC. Serial observations, adjacent levels and nearby reanalyses are highly dependent.

## Pressure and sigma levels

The closest grid positions to the vent are 39.2 km away for NCEP Reanalysis 1 and 107.1 km away for Twentieth Century Reanalysis V2 (20CRv2). Their distances to Chumildén are 25.7 and 88.6 km respectively. A model pressure level contributes only if its pressure is strictly below model surface pressure. Invalid heights can still exist above smoothed terrain. Neither product supports 1000 hPa throughout at the nearest node. The separate `sig995` level follows modeled surface pressure and does not represent a 10 m wind measurement.

The following layer grouping is exploratory. It highlights 850, 700 and 600 hPa because they bracket the heights of interest for the late-May report. It does not exhaust the tested levels. At the two shared narrow times, the layers correspond roughly to 1.5, 3.0 and 4.2 km above sea level. [All levels and neighboring cells](pressure-total.csv) and [all dates](pressure-days.csv) are retained. Each entry below gives the narrow and broad counts at speeds ≥2 m/s out of 128 slots, with complete pressure support at these six levels.

| Level (hPa) | NCEP1 narrow / broad | 20CRv2 narrow / broad |
|---:|---:|---:|
| 850 | 10 / 20 | 2 / 7 |
| 700 | 6 / 14 | 6 / 8 |
| 600 | 6 / 13 | 4 / 13 |
| 500 | 4 / 10 | 3 / 11 |
| 300 | 4 / 9 | 2 / 10 |
| 200 | 3 / 7 | 0 / 5 |

* [Same time and pressure in both products](paired-layers.csv) gives 10 narrow and 27 broad matches among 384 layer-times at 850, 700 and 600 hPa. [Requiring every layer](paired-slots.csv) leaves two narrow times. The six broad times are 00, 06, 12 and 18 UTC on 28 May, 00 UTC on 29 May and 06 UTC on 30 May. No 850–600 hPa vector passes the broad speed and direction test at the nearest node of either product during 3–4 June.
* As further exploratory checks, no layer-time pair meets a ±10° screen, or even the full angular span of the modern mapped entity (−2.13° to +3.46°) or parent locality (−2.13° to +6.70°). At 12 UTC on 28 May the two 850 hPa estimates differ by 35.4° despite both passing the narrow threshold. Yet even exact directional agreement at the vent would omit changes along a moving path.
* Stress the 20CRv2 components by allowing ±one published component spread around the mean. Require the full rectangle to lie in the angular wedge and its minimum speed to be ≥2 m/s. Only three of the ten paired narrow matches survive. This comparison uses neither a distributional assumption nor a joint uncertainty probability. For the four immediate neighboring grid nodes the 384-position narrow totals vary from 13 to 28 in NCEP1 and 4 to 19 in 20CRv2, compared with 22 and 12 at the respective nearest nodes.

## Local date contrasts

The second column counts common pressure directions among 12 layer-times per day for the three selected levels. The last columns count qualifying hours among 24 in a separate ERA5 surface check, using the 10 and 100 m winds requested through Open-Meteo. They refer to those returned ERA5 cells only. The preset dates include contrary cases. Each entry uses the ≥2 m/s screen.

| Local day | Shared pressure narrow / broad | Vent narrow 10 / 100 m | Village narrow 10 / 100 m |
|---|---:|---:|---:|
| 15 May | 0 / 0 | 3 / 15 | 15 / 20 |
| 26 May | 0 / 0 | 3 / 5 | 6 / 6 |
| 27 May | 0 / 4 | 6 / 14 | 16 / 15 |
| 28 May | 8 / 12 | 0 / 0 | 4 / 3 |
| 29 May | 0 / 4 | 0 / 0 | 2 / 3 |
| 30 May | 2 / 6 | 0 / 0 | 3 / 3 |
| 31 May | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 June | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 June | 0 / 0 | 0 / 0 | 0 / 0 |

Over the full period, the [near-surface counts](surface-wind.csv) at the village are 97 and 92 before applying the 2 m/s minimum, 65 and 72 after. The vent has 79 and 71 before, 22 and 55 after. The midpoint request uses the same returned wind grid point as the vent. The old airfield request has 56 and 55 before, 0 and 35 after. The choice of speed threshold matters greatly, particularly close to the surface.

The absence of modeled flow **toward** the village from the vent during 2 June does not contradict gusts **from** the north over the settlement. For example, the village cell has 10 m winds from 15–20° with instantaneous modeled gusts 10.5–11.0 m/s at 14–17 local, before the first modeled rain that day. The observed visit time is unknown. The [daily table](rain-gust.csv) keeps both instantaneous gusts and a diagnostic reassignment as if gust labels ended the preceding hour. This changes 27 of 136 daily maxima and gives 14.3 versus 14.9 m/s at the village on 2 June. Do not transfer modeled near-surface gusts to a forest floor or roof.

## Independent archives

The [IGRA sounding screen](igra-screen.csv) uses Puerto Montt, approximately 160 km north-northwest of the vent. At nominal 12 UTC on 26 May, 925, 850 and 700 hPa pass the narrow speed and direction checks. On 27 May these levels and 500, 400 and 300 hPa all pass. The release time is unspecified for that sounding. On 28 May, 925, 700 and 500 hPa pass but 850 hPa fails. The [600 hPa sample](soundings.csv) is unavailable on all 32 days, including 31 absent levels and one missing wind. No three-layer match to the reanalysis comparison can be claimed. Observations may have influenced the gridded products.

In the [ISD data](isd-days.csv), El Tepual (857990) is the only station in the five-site check with explicit `VA` tokens. During 28–31 May UTC, **12** reports have `VA` before the Q pressure group and **29** only in trailing text. The latter can include remarks or forecasts and receive no observation credit. Five pre-pressure occurrences also have a directed wind ≥2 m/s within the narrow screen. El Tepual lies about 159 km from the vent. Reports there can indicate regional ash without indicating settlement deposition. For Chaitén itself, only 11 reports exist during the entire weather window, all by 5 May. See the [airport identity check](../rain/airport/README.md). No site in this check provides near-surface measurements at Chumildén.

All weather summaries are diagnostics of availability and direction. See the [source instructions](../../../../../sources/chaiten-2008/weather/README.md) for optional private station replay and the [transport synthesis](../README.md) for the ash and redistribution evidence.
