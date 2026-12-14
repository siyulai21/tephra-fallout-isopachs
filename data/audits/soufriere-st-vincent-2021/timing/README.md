# Which clock marks the boundary between fallout units?

[Field chronology](../CHRONOLOGY.md) · [Survey decisions](../PROTOCOL.md) · [Event comparison](event-comparison.csv) · [Dry collections](collection-overlap.csv) · [Bulk and DRE check](volume-check.csv) · [Code](../../../../benchmarks/st_vincent_timing.py)

**Six seismic spikes have close satellite counterparts during the proposed U2 interval.** This supports a period of repeated ash emission, but does not resolve seven individual beds into six explosions. At the U2–U3 boundary the printed seismic record starts to rise near 18:30 UTC, roughly 20 minutes before a broad crest. Neither time identifies the last U2 grains at a given station. Keep the assigned physical layers as the field targets.

This supporting audit was added after registering the U1 and U2 fitting decisions. It changes no measurement, weight or phase label. All times below are UTC on 10 April 2021 unless a date or local clock is given.

![Seismic spike, visible plume and dry-collection times on 10 April, with two readings of the broad signal near 18:30](comparison.svg)

## From the printed clocks to the comparison

| Source | What the clock means | Treatment |
|---|---|---|
| [Cole et al.](https://doi.org/10.1144/SP539-2022-292), accepted manuscript, Table 6, PDF pp. 35–36 | Time of the spike in real-time seismic amplitude measurement (RSAM), spike duration, plume emergence, interpreted unit | [Transcription](cole-table6.csv) preserves the punctuated clocks and uncertainty marks. Day numbers are integers. The grouped event 2,3,4 has an end clock on 10 April. Spacing and date suffixes are normalised. Blank times and unassigned units remain distinct. The citation attributes spikes and satellite timing to Sparks et al. |
| [Sparks et al.](https://doi.org/10.1144/SP539-2022-286), [S2 workbook v2](https://doi.org/10.6084/m9.figshare.22548888.v2), columns A–D | RSAM pulse onset, total duration and spike baseline duration | [All 40 pulses](sparks-s2.csv). Match Cole's printed ID, taking the opening 2 for 2,3,4. Keep both the Excel serial and parsed UTC when a numeric date is used. Nine serial dates have nonzero seconds, hidden by the displayed precision. Preserve the mixed text cells and `NA` total durations. |
| [Taylor et al.](https://doi.org/10.5194/acp-23-15209-2023), [Table 4](https://acp.copernicus.org/articles/23/15209/2023/acp-23-15209-2023-t04.xlsx), columns A–D | First appearance and end of plume visibility on the GOES-16 Advanced Baseline Imager (ABI). End may be an interval. These times include effects of rise, advection and dispersal. | [All 35 windows](taylor-t4.csv). Carry phase within each merged block. Combine D16 and D17 for the midnight crossing in event 14. Interpret the short year in D32 as 2021. Taylor phases 1–4 are defined by remote sensing and differ from the field units and Sparks's intensity stages. |
| [Horwell et al.](https://doi.org/10.1144/SP539-2023-46), Table 1 | Time windows for dry fallout samples | Compare local and UTC clocks explicitly. No thickness is recoverable from the length of an interval or from a grain-size distribution. |

The matching step takes the nearest Taylor start to each Cole plume clock, falling back to the spike for events 5 and 32 with no plume clock. Report both the nearest and next nearest, with signed minute differences. This is a description of proximity, with no forced bijection or rejection threshold. Cole and Taylor both use the GOES-16 instrument. Taylor §2.2 uses one-minute mesoscale data from 10 April 09:00 to 16 April 06:00 and ten-minute images at other times for the plume chronology. The analysis of height uses ten-minute data. A one-minute sampling interval does not imply one-minute accuracy in plume timing. Meteorological cloud, optically thick ash, weak emissions, dispersal of an earlier plume and interpretation of a visible gap all matter.

### Early fallout

The number labels need a crosswalk. The 9 April sustained interval is treated as one visible event by Taylor (no. 2, 19:14 to about 04:44–04:54 on 10 April). Sparks Table 2 and S2 separate eleven potential pulses between 18:59 and 03:41. The former's caption prints 19:59, conflicting with its first row, Table 1, S2 and the discussion. Cole retains legacy IDs 2,3,4 and prints 19:00 to 04:30 for the satellite activity. Those differences can coexist with a connected plume. Spike durations in S2 use different values from some durations in Sparks Table 2. We compare the baseline column with Cole only where a duration exists.

| Cole event | Cole and Sparks spike | Spike duration, min | Cole plume | Taylor event | ABI start | Minutes after spike |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 09:35 | 23 | 09:50 | 6 | 09:44 | 9 |
| 8 | 10:47 | 8 | 11:00 | 7 | 10:54 | 7 |
| 9 | 12:02 | 12 | 12:10 | 8 | 12:09 | 7 |
| 10 | 12:54 | 13 | 13:00 | 9 | 13:01 | 7 |
| 11 | 14:27 | 14 | 14:40 | 10 | 14:35 | 8 |
| 12 | 16:20 | 23 | 16:30 | 11 | 16:24 | 4 |

All six nearest starts are within six minutes of Cole's plume time. The next candidate is at least 51 minutes away. This correspondence is less clean outside U2. Taylor events 3, 23, 26, 29 and 32 never appear as nearest matches. For Cole events 22 and 23 on 11 April the selected satellite start precedes the labelled spike. For 23 even Cole's own 20:20 plume time precedes the 20:22 spike. Such intervals cannot be interpreted as physical travel times.

Cole's Table 6 and Figure 11 separate U3, U4 and later units with varying degrees of confidence. The text also describes three U3-associated explosions including one related to the U4 ash. In Table 6 events 13 and 14 are U3 and 15 is U4. Event 19 is uncertain, as are 24–29. The final three explosions lack an assigned layer. This matters for direct total-depth comparisons. The volume of all emitted material cannot be inferred by simply equating each uncertain layer to a detected event.

### Disputed boundaries in the seismic evidence

Sparks S2 and Table 1 report the same clock for each of the following three disagreements with Cole. All other matched opening spike times agree. All 29 printed single-event spike durations in Cole Table 6 agree with the corresponding S2 spike baseline durations.

| Event | Cole | Sparks | First ABI detection | Reading |
|---|---:|---:|---:|---|
| 1 · 9 April | 12:41 | 12:36 | 12:54 | Five-minute discrepancy compatible with different onset criteria and the printed resolution. Joseph et al. also use 12:41 in prose. |
| 13 · 10 April | 18:30 | 18:50 | 18:48 | A broad, atypical seismic signal, possible onset of PDCs. Keep 18:30 as Cole's boundary convention. Both candidate clocks follow the six assigned U2 spikes. |
| 22 · 11 April | 18:11 | 18:20 | 18:10 | Signal superposed on earlier activity. The visible change and timing cannot identify a single exact onset. |

Sparks Table 1 lists the same time for onset and its cloud-height observation for both events 13 and 22. Its “cloud time” is a measurement time for estimating height. A coincident value in that column does not independently establish when the new plume first appeared. Cole's `16:30 local time (18:30 UTC)` pairing conflicts with the UTC−4 conversion. Figure 11 plots 14:30 with 18:30 UTC, consistent with the correct conversion.

[Native Cole Figure 11](cole-figure11.jpeg) · [Native Joseph Figure 4](joseph-figure4.jpeg) · [Digitised RSAM ink profiles](rsam-columns.csv)

A separate visual read uses [Joseph et al.](https://doi.org/10.1038/s41467-022-31901-4), Fig. 4a. Both publications likely show the same station signal. Joseph labels its trace SVV. Cole identifies Sparks as the source for its spike determinations, and Sparks explicitly describes station SVV. Cole's Fig. 11 caption does not name a station. Joseph §Data availability states that the raw measurements are available on request. Our comparison uses printed traces only.

- Use native JPEG pixel centres indexed from zero, positive x to the right. Read Cole's upper detailed panel. The dates are centred over day bins. Assign 00:00 on 9 April to the left frame at x=163, noon to x=292.5, 10 April midnight to x=422 and so forth, using the nine half-day ticks through 13 April midnight. Confirm the interpretation by the position of the first isolated peak near noon on 9 April and the timing of the main sequence. Joseph's four ISO date ticks directly span 8–11 April midnight. Least-squares straight lines against all those marks give about 5.55 and 4.97 minutes per pixel, respectively. The two axis conventions are separate.
- For each spike inside these ranges, take the columns spanning both candidate clocks rounded to the nearest pixel and six extra pixels either side. In each, record the height above a fixed image row of the first dark pixel in the RSAM track, reading downwards through y=440–594 in Cole and 201–332 in Joseph. The reference rows are y=595 and 333. Use Pillow greyscale intensity below 90 and repeat below 60 and 120. The plot scales each series by its local maximum. These are ink profiles, with no amplitude calibration. Horizontal offsets carry decimals only to permit checking the arithmetic.
- For event 13 the onset candidates fall near x=622.2 and 625.8 in Cole. At threshold 90 ink rises from 7 pixels at 621 to 14 at 622 and 29 at 625–627. Joseph shows a rise from 8 pixels at 887 to 12 at 888 and 23 at 891–892. The earlier rise and later maximum persist under both threshold alternatives. This fits a gradual onset followed by a broad peak. Line thickness, anti-aliasing, width of the original time bins, plotting reductions and the chosen definition of onset prevent a precise time pick. The distinction between onset and peak is one possible explanation. How the printed values diverged is unknown.

## What the collections can tell us

[Source descriptions](../../../sources/soufriere-st-vincent-2021/horwell-table1.csv) · [Collection overlap](collection-overlap.csv) · [Barbados evidence](../BARBADOS.md)

Take ECT at Ratho Mill to mean the local Eastern Caribbean clock (UTC−4), given the St Vincent site, clock conversion in the field literature and date. Retain the literal acronym. The sampling windows are left-closed, right-open for counting. The first catch has no lower clock. Count starts separately from a possible overlap extending through the latest printed visibility time.

- SV_13 closed at 09:40, just five minutes after the first U2 spike and four minutes before the first associated ABI detection. Most of its time coverage precedes U2. This does not exclude every physically possible early U2 grain.
- SV_14 spans 09:40–16:00. ABI 6–10 begin in the window and the preceding 5 may remain visible initially. SV_15 spans 16:00–18:00 and includes the onset of 11. The last interval ends before both proposed seismic clocks for the first U3 explosion. Their separate fractions cannot establish the complete depth of U2.
- BB_01 has no clock. The BB_02 clock is unlabelled. Under the local-clock interpretation BB_02 spans 12 April 10:00–15:00 UTC, beginning during the uncertain end of ABI 25. Reading the numbers as UTC instead would include its 08:06 start. Either way earlier material may arrive during collection. Neither record supports assigning the catch uniquely to U2.

[Compare regional radiosondes and displacement times](../soundings/README.md) for an arithmetic scale check on the Ratho Mill, Grantley Adams and Worthing clocks. The station observations support vertical wind shear and also show important inter-island differences.

## Check the published bulk to dense-rock conversion

[Two Table 4 transcriptions](table4-volumes.csv) · [Arithmetic check](volume-check.csv)

Sparks Table 4 compares erupted magma estimates with the maps in Cole et al. The article explicitly uses a factor of 0.6 for converting the mapped bulk volume into dense-rock equivalent (DRE). Applying that fixed multiplier to the 5th, 50th and 95th percentiles and mean of each unit in Cole Table 4 should reproduce the isopach column statistics if the underlying version and definitions agree. We compare only the isopach-derived values across sources. The separate seismic model column need not match.

Fourteen of sixteen entries agree within rounding of the printed values. For each cell the tolerance is half a unit of the least printed digit at each end, with the bulk tolerance multiplied by 0.6. The factor itself is held fixed as stated. Two discrepancies remain in the consulted manuscripts. All volumes are millions of cubic metres.

| Entry | Cole bulk | Expected DRE at 0.6 | Sparks isopach DRE |
|---|---:|---:|---:|
| U1 median | 14.5 | 8.70 | 14.5 |
| U3 95th percentile | 15.1 | 9.06 | 4.7 |

The U1 isopach DRE median repeats the bulk median. The U3 isopach DRE upper percentile repeats its rounded DRE mean. The mechanism is unknown. Retain the literal values. Sparks also prints the U1 end as 9 April 07:24 before the initial explosion. The clock matches the last U1 spike on 10 April. The U2 end is printed as 10 April 18:30, consistent with the Cole transition even though Sparks Table 1 assigns the following spike to 18:50. For field comparisons, use the original bulk isopach statistics for the same unit and name the edition. Both sets of mapped volumes share the field survey lineage. Neither validates new reconstructed volumes independently. The 0.6 factor is an arithmetic check on the cited publication, with no general conversion applied to these field data.

## Source editions and checks

Adapted from Cole et al. © The Authors 2023 (Table 6 and unit rows of Table 4), Sparks et al. © The Authors 2023 (Table 4 and S2), I. A. Taylor, R. G. Grainger, A. T. Prata, S. R. Proud, T. A. Mather and D. M. Pyle © 2023 (Table 4), Horwell et al. © The Authors 2023 (Table 1) and E. P. Joseph et al. © The Authors 2022 (Fig. 4). The cited article editions and the Sparks supplement specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures 11 and 4 use the unchanged JPEG streams of PDF objects 347 and 135. There are no separate third-party credit lines on the seismic figures. The comparison chart, date interpretations, location of ticks, digitised columns and calculations are added here. The [source register](../../../sources/soufriere-st-vincent-2021/README.md) credits the other article contributors.

Use the cited accepted manuscripts for exact reproduction. They precede final copy-editing. The comparisons describe the identified editions only. A typeset edition may differ. See the [upstream register](../../../sources/soufriere-st-vincent-2021/upstream.csv) for `seq21-uea.pdf`, `joseph2022.pdf`, `dust21-3.pdf` and `g2019.pdf` (Taylor et al.). The additional pinned sources follow.

| Public original | SHA-256 |
|---|---|
| [Sparks accepted manuscript](https://ueaeprints.uea.ac.uk/id/eprint/91984/1/SP539_2022_286.pdf) | `e4eb01c4000b53919065386096ee26353ca7ede02e3ab346b75610f55b14d4d8` |
| [Sparks S2 v2 workbook](https://ndownloader.figshare.com/files/40014915) | `b492d8b8f2449f906b7b9e824783341c314b20147d2759b237bd24d992813ff1` |
| [Taylor Table 4 workbook](https://acp.copernicus.org/articles/23/15209/2023/acp-23-15209-2023-t04.xlsx) | `39e476e4514cf7c4c739808dbe73762e9ae14929ead4c5c8dc909947915be58d` |

From the project root in the tested environment run the first two commands offline. The third also recovers both workbook extracts and original image bytes, checking each source hash. It requires `xlrd==2.0.2` from the test dependencies. Add `--write` to regenerate the derived files. The two manually keyed files `cole-table6.csv` and `table4-volumes.csv` remain fixed. Check those against the original PDFs, including Cole's overnight interval. The spike, plume and duration rows were also compared with a separate text extraction using the PDF word positions. No source clock is inferred from a fit.

```sh
python -m benchmarks.st_vincent_timing
python -m pytest -q tests/test_st_vincent_timing.py
python -m benchmarks.st_vincent_timing --cache /tmp/st-vincent-2021 --fetch
```
