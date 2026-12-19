# How to check the 30 April evidence

[Decision](README.md) · [Field plan](PLAN.md) · [Weather file editions](weather_sources.json) · [Derived results](weather.json) · [Numerical replay](CEILING.md#replay)

## Field provenance

**Contains data supplied by UKRI.** Check [BGS accession 114389, files and licence](../sources/README.md). In `Van Eaton et al. Table S3` inspect A21:E23 against the headings and the [historical crosswalk](../ledger/REPLAY.md). B and C are latitude and longitude, D is in cm and E contains text dates. Preserve the sign and distinguish `Cz.19` from the untrimmed spelling with a final space. The companion workbook supplies no matching observation by both identifier and position for these three. Nothing inspected establishes the meaning of `n.a.`, a detection rule or whether the date is the time of an actual measurement.

The search on 17 December 2026 used literal and spaced identifiers with Calbuco, Van Eaton, Fontijn, Giacosa, González, SEGEMAR, BGS, CONICET, Comahue, Neuquén, Río Negro, Bariloche and Alicurá. English and Spanish searches included field sheets, survey, ash thickness, cenizas, campaña and espesores. [Van Eaton et al., affiliations and acknowledgments](https://doi.org/10.1002/2016GL068076) connect Raúl E. Giacosa and Jerónimo González to SEGEMAR Comahue. Their affiliation does not identify a field operator. Do not import the 24–26 April dates or the Bariloche example CB30 from [Romero et al., §§3.1, 4.1 and Fig. 2H](https://ri.conicet.gov.ar/server/api/core/bitstreams/09691273-2ab5-4051-9f4f-af40194a9406/content) without a station crosswalk. Their 0.1 mm is a nominal value assigned to traces, numerically the same as the two upper limits here. The [earlier audit](../../../../../data/audits/calbuco-2015/README.md#what-a-tenth-of-a-millimetre-means) explains why shared digits cannot establish a common rule. S3 explicitly gives strict upper limits.

No direct match emerged. Direct access to the [SEGEMAR repository](https://repositorio.segemar.gob.ar/) timed out during the provenance reading and the publisher denied the supporting text S1. The [public BGS files](../sources/manifest.json) were readable. Reopen on a new source sheet, a dated image that identifies the station and surface, access to the relevant supporting record or an explicit crosswalk. Verify the event, identifier, coordinate datum and uniqueness before interpreting a match.

## Stations and times

Use the [five source files](weather_sources.json) as of 17 December 2026. The reader takes the closest geodesic distance to each S3 coordinate from the entries in the NOAA history with both coordinates and record dates spanning 30 April. WGS84 is a working assumption. Bearings are initial azimuths clockwise from north at the historical vent (41.330° S, 72.618° W). The span in the history file does not guarantee a single observation. The 2015 Campos file has 18 records, all outside the window. Only SAZS appears in the selected Iowa interval. The regional El Bolsón comparison and the full calendar year are exploratory extensions to the [original plan](PLAN.md).

Bariloche (SAZS, 877650), Campos (SAZY, 877610) and El Bolsón (878000) use UTC timestamps in the Integrated Surface Database (ISD). Check 21 April 03:00 to 2 May 03:00 UTC, excluding the endpoint. This is the whole of 21 April through 1 May local. [Chile decree 106, art. 1](https://www.bcn.cl/leychile/navegar?idNorma=1075157) and the [IANA time zones](https://data.iana.org/time-zones/tzdb/southamerica) support UTC−3 on both sides of the border. Check Salta (including Neuquén and Río Negro), Buenos Aires and Santiago. Split 30 April at 16:08 UTC. The stray digit after GMT in the provincial relay is inconsistent with the local and published UTC times. Publication time and eruption onset differ.

## Decode the retained reports

The [reader](../../../../../benchmarks/calbuco_timing.py) targets these exact editions. It checks the station key, record length, report type and timestamps. Keep coincident aviation and synoptic reports separate. At Bariloche there are 245 regular aviation reports (METAR), eight special reports (SPECI) and 87 synoptic reports (SYNOP) in 252 of 264 local hour bins. Eighty shared timestamps leave 260 distinct times. One SYNOP is a BUFR placeholder.

* [NOAA ISD format, 12 January 2018](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf), pp. 5–6, 13–14, 105 and 127–128. Read just the declared length of the first MET or SYN remark. At Bariloche, count exact aviation tokens after the clock and before pressure. [Wiertz, June 2015, pp. 1 and 5](https://apada.org.ar/wp-content/uploads/2019/08/HERRAMIENTAS-PARA-EL-DESPACHO-cenizas-volcanicas.pdf#page=1) distinguishes VA at the airport, VCVA nearby and BLVA lifted by wind. Keep DRVA and DZVA as literal combinations. Concentration remarks cannot supply depth. Three REVA tokens follow pressure. Two run into surface concentration wording, so the count cannot establish three distinct recent events. The general manual weather code 04 can include smoke. The first MW field held 04 in 175 aviation reports, compared with 119 standalone VA reports. All ten BLVA reports lacked that flag.
* [WMO No. 306, I.1, 2013](https://www.eoas.ubc.ca/courses/atsc303/Instruments/wmo_guides/wmo_306-vI1_en-2013.pdf#page=387), FM 12 §12.2.6.4.1 and tables 3778, 4687, 0521 and 0700 (PDF pp. 357–358, 387, 290, 294). In SYNOP section 3 only, after 333 and before 444 or 555, distinguish 96104 (volcanic ash aloft) and 96120 (deposition). Interpret 99357 as a volcanic cloud northwest of the observer. The chart denominator includes **all** reports by UTC month. For Bariloche, 2,585 of 2,859 reports have an explicit section 3. Six further instances of 96120 lack that marker and were excluded. Including them would leave the persistence finding intact. The section counts are 1,608 deposition and 83 aloft, with none aloft from June onward. El Bolsón has 2,151 reports, 1,788 with section 3 and 32 coding ash aloft.
* On 27–29 April 12 aviation reports contain drizzle codes. Check condition 2 and quality 1 in ISD precipitation fields, and WMO table 3590 for trace. The six 6-hour and two 24-hour fields in seven reports have zero numeric part but indicate traces. Periods overlap. An extra pair of trace groups on 28 April (Bariloche file, decompressed line 3114) has no matching processed field and a repeated temperature group. Leave it unresolved. Do not sum these reports or infer rain at a field site.
* Compare Iowa Environmental Mesonet (IEM) to ISD by exact UTC timestamp. Accept one IEM clock without a terminal Z only where its digits agree with the UTC column. Over 11 days 231 times match, 22 occur only in ISD and 12 only in IEM. The token lists differ at three common times, in wind on 21 April and in vicinity weather and an ash designation on 29 April. Only one disagreement changes the ash classification. No common time on 30 April differs. Dashes mark the four missing IEM reports. An open circle indicates a report without an explicit ash code.

## Independent readings

The field and chronology readers worked separately from `42ebb04f81be26b7c279e78c25a317ccce2affdc` before comparison, with a neutral [reading guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) and no prediction scores. The airport reader knew the [field plan](PLAN.md) at `7e251c37157104fc92e40e17dd4c02331a406eec` and recalled the onset provisionally. The director knew the earlier prediction failures. The following fingerprints identify the first answers if the temporary records survive. They are unnecessary for replay.

| Question and exposure | First finding and check | First answer SHA-256 |
|---|---|---|
| Can rows 21–23 be linked to original logs? Identifiers and those cells only, plus public sources. | Signs and days agreed, no firm operator or time. Reader qualified units pending headings. Director checked cm, workbook hashes, dates and crosswalk. | `5993dc5cb3c0d4cb415abdd9309e851f6642f5ffa8fb1d1ee4920a6721c27b15` |
| When did ash reach the Argentine sector? Public chronology, 39–42° S and 70–72° W. | Found a southern fall report and possible contrary deposition evidence at Bariloche. Director checked the bulletins, satellite panels, code tables and much longer duration of the deposition signal. | `37785a917cd53b8003e7b1c38623a0b9b0a9f891055c299ac0a1d5354c4680b1` |
| What changed at the airports? The planned ISD files without IEM results. | Ash before onset, vicinity reports spanning the split and intervening drizzle. The separate reduction confirmed these counts, the unmatched trace and the coverage gaps. | `7d6c807ff8d2ad72fefbd76bb9bef22130d612cd1a0e75fca7b010b7e6c49b26` |

A [fourth reader](CEILING.md#two-calculations) evaluated the joint upper limits without the new ratio estimate. These checks share source material. They provide no independent field validation.

Each reader recorded a design and stopped after saving a first answer in separate temporary storage on 17 December 2026 UTC. For field provenance require a unique corroborated site match, allowing only rounding at shared precision. For chronology flag differences over one minute between precise times. For the airport check retain conflicts between original and processed codes. Numerical tolerances are in [the second plan](ADDITION.md). The director compared answers only after each return.

| Reading | Time, CPU seconds, temporary storage limits | Design SHA-256 |
|---|---|---|
| Provenance | 9 min, 30 s, 100 MB | `d7acec001cca1a683126142d5f83f01ca91c752eb972e3fdf55af59ddf7c06ea` |
| Chronology | 9 min, 30 s, 100 MB | `905509cd635bfd7834e4a90760ee6c5f404b49cc01473e429e7efdec3e6d617e` |
| Airport | 6 min, 30 s, 30 MB | `e830aa4eb817e46ce50fb43055053b8b40f3fc491e0c6c74686f703fc42f3ec4` |
| Numerical | 7 min, 150 s, 15 MB, one thread and 3 GB RAM | `76115764f88a73451cd04ae9b182ee460a5087133b82fc4fc5baf253179fe67b` |

## Verify without transferring the originals

Use only authorized copies. [NCEI's notice](https://www.ncei.noaa.gov/pub/data/noaa/readme.txt) restricts redistribution of non-US station data. The study publishes derived statistics and a reader. The chart's hourly panel uses only the [public-domain IEM archive](https://mesonet.agron.iastate.edu/disclaimer.php). The monthly panel uses aggregate ISD fractions. Keep station files, workbooks and publications outside Git.

From the full checkout use the [tested environment](../../../../../requirements-tested.txt). For a fresh reduction set `WEATHER` to an external directory holding the five files under the exact names in the [manifest](weather_sources.json), including the IEM CSV with both requested stations. Set `WORKBOOKS` to the [two unmodified workbooks](../sources/README.md#verify-authorized-local-copies). Reuse verified copies. Archives can update, and repeat downloads may be rate limited. If bytes differ, investigate a separate edition. None of these commands contacts an archive.

~~~sh
python -m benchmarks.calbuco_timing
python -m pytest -q tests/test_calbuco_timing.py
ref=comparisons/wrapped-angular-covariance/calibration/calbuco-2015/timing
python -IS benchmarks/calbuco_timing_figure.py | cmp - "$ref/reports.svg"
python -m benchmarks.wrapped_angular.calibration_calbuco_study --verify --workbooks "$WORKBOOKS"
python -m benchmarks.calbuco_timing --originals "$WEATHER" --workbooks "$WORKBOOKS"
~~~

The first three commands check the saved summary and [figure](../../../../../benchmarks/calbuco_timing_figure.py) with [synthetic tests](../../../../../tests/test_calbuco_timing.py). Only the final two use original sources. The last compares the full reduction. To save a new calculation separately append `--write-new` and an unused output filename instead.
