# Crater Peak, Mount Spurr, Alaska, 1992

[Site decisions](REVIEW.md) · [Photographs and archive positions](archives/README.md) · [Reconstruction of Figure 9](june/figure9/README.md) · [Forecast plan](FORECAST-PLAN.md)

## All-phase reconstruction

The [1992 catalogue entry](../../../eruptions/spurr-1992/README.md) combines the three explosions at Crater Peak. It estimates the sum of their primary airfall at a location. **No site has a verified three-date total.** The [phase table](../../inputs/spurr-1992-phases.csv) retains the date-specific evidence. The [reported table](../../inputs/spurr-1992-sequence-reported.csv) gives 65 lower bounds at 65 locations. The [fitting table](../../inputs/spurr-1992-sequence-fitting.csv) uses each threshold once as a point. The resulting surface can fall below a site minimum. Its integral is neither a guaranteed lower bound nor a complete inventory of the erupted material.

| Airfall, Alaska local dates | What a section can record | Positive records | Ceilings for this date only |
|---|---|---:|---:|
| 27 June | Northward fall, including two station logs | 10 | 2 |
| 18 August | East to southeast, A′ where present, A and B | 24 | 1 |
| 16–17 September | Northeast to east, A′ where present, A and B | 30 | 5 |
| Undivided 1992 pit | Preserved lapilli at CP5, uncertain episode membership | 1 | 0 |

### Measured glacier sections

[Gardner et al. (1998), pp. 540–543](https://doi.org/10.1007/s004450050208) identify three measured primary sections on Fig. 4 and print their contacts on Fig. 5. [The section review](archives/README.md#measured-sections-on-31-december-2026) retains August A (15 cm) and September S (17–19 cm) at their mapped positions. June J agrees with CP92-J-02 and contributes no additional observation. These are date-specific logs. Other fallout at the same point remains unresolved. The September limits cover a conflict over basal sand. Both locations depend on the published scale and crater, with uncertainty of order kilometres.

### Cooperative observers at four stations

The [station ledger](coop.csv) identifies 135 one-page forms by URL and SHA-256. I screened event dates and nearby remarks on 38 June, 57 August and 40 September forms. The [Alaska COOP inventory](https://www.ncei.noaa.gov/access/services/search/v2/publications/cooperative-weather-observations-publication?startDate=1992-06-01&endDate=1992-06-30&State=AK&limit=100) returned 117, 115 and 116 distinct documents across the respective monthly searches after pooling pages and removing duplicate IDs. Coverage is selective. The June search covered indexed stations at 61–66° N, 147–156° W, August at 57.5–61.8° N, 132–153° W and September at 61–63.8° N, 138–153° W. August and September included missing positions indexed at the origin. A screened sheet without a clear reading cannot establish absence. The 22 qualitative flags include airborne ash, unmeasured fallout and unresolved notes. No August entry gave a usable additional depth.

I rechecked the four numerical B-91 sheets at enlarged scale. Use the Historical Observing Metadata Repository (HOMR) coordinate pair covering the observation date, reported to minutes. The index can reflect a later location. A station is a proxy for the observation surface. Ledger distances to the nearest [earlier section](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7dee9394bd2fa32bc10fa655fa6167721f021598/data/inputs/spurr-1992-phases.csv) use a 6371 km sphere. Convert inches at 2.54 cm per inch. Extra decimal places preserve conversion only. Treat the entries as estimates of the dated fall from the local eruption chronology. Weather, uneven surfaces and ash redistribution could bias individual reports.

| Station and local date | Reading and disposition |
|---|---|
| [Hayes River](https://www.ncei.noaa.gov/nerms/api/document/1C27CE382C544E408496280D21E0439B/download), 27 June | **⅛ inch** (0.3175 cm). The [station history](https://www.ncei.noaa.gov/access/homr/services/station/search?qid=COOP:503573&date=all) places the station on the north side of Finger Lake, 424 m from the earlier proxy. Date and rounded 3 mm depth agree with the lake account despite the approximate vent distance. Common observer unproven. Use one reading at CP92-J-FL. September at this station reports a dusting. A later quarter inch describes lake ice. |
| [Manley Hot Springs](https://www.ncei.noaa.gov/nerms/api/document/482B8C3E48E041F28BF304199D635F6D/download), 27 June | **1/32 inch** (0.079375 cm), 1400–1700. The station is 767 m from the earlier proxy, about 423 km from the vent. Use the dated local depth at CP92-J-MHS in place of the shared Denali and Manley 1–2 mm estimate. Retain the historical survey for comparison. No separate Denali point follows. |
| [Willow](https://www.ncei.noaa.gov/nerms/api/document/1991B8B5FAC34B1F83B74E188097DF6C/download), 17 September | **¼ inch** (0.635 cm). The sheet says Willow. HOMR links Willow Airport and Willow West. Use this independent observer report as a separate locality. The nearest earlier section, S18 at 1.13 km, has 2.5 mm on lumber. The station surface is unknown. No additional point from a town average. |
| [Tahneta Pass](https://www.ncei.noaa.gov/nerms/api/document/84F3FD95DE38448888E8DFB85D84BCDD/download), 17 September | **⅛ or ¼ inch** (0.3175–0.635 cm). This interval represents two plausible readings of an overwritten denominator. The [September monthly bulletin](https://www.ncei.noaa.gov/nerms/api/document/A48D56B9E84E41878035EC6E6FA6CDD1/download) has no corresponding observer narrative. Snow and melting complicate interpretation. S41, 2.87 km away, reports 1.5 mm. Test omitting the station if the fraction or surface is in doubt. |

### How the totals were assembled

- One phase code denotes the **whole dated fallout**. Neal et al. ([Bulletin 2139](https://doi.org/10.3133/b2139), pp. 68–75, Figs. 2–5) describe the early discontinuous sand A′ and the overlying units. The survey depths span the deposit seen for that date. Adding the sublayers, the photographed sections or a late fine cap to those depths would risk duplication. There is no independent bed measurement for a separate late phreatic fall here. Exclude ballistic concentrations, pyroclastic currents, snowflows, reworked material and flow thicknesses.
- A complete reading for one date supplies a **minimum for the year**. An interval contributes its smaller endpoint, with both endpoints retained in the phase table. At A13 three depth ranges give a local envelope of 2–8 mm, including a gap between 5 and 6 mm. They measure one fall. The 4–8 mm alternative uses only the two rock samples. At Hope only the car hood has a depth. No readings have been reconstructed from loading or contours.
- Sum disjoint beds only at a demonstrably shared physical section. There is no such multi-date pair here. In particular A11 (38 mm) lies [54 m from S3](neighbours.csv) (50–110 mm), within plausible mapping error. Separate visits, field numbers and surfaces cannot establish one exposure. Plate [02](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e089e855ebfebc36828be804f9df4eeaeec69ff4/eruptions/spurr-1992/observations/detail-02.png) resolves the printed locations. A25 is a trace near S13. No ash at one site on one date does not provide a zero for another date.
- [Wallace (2003)](https://avo.alaska.edu/explore/reference/3405), Table 1, §2.2.4, Fig. 9 and Appendix A V, locates 5 cm of in-place 1992 fall at Pit 2 unit a. AT-210 and AT-251 sample it once. Exclude the 1953 layer below the organic break. Use the [MP 164 position](archives/mp164-wallace.csv) at 01KW-CP5, 2.4 m from the inferred NAD83 GPS fix. The stated range, elevation, vegetation and preservation remain uncertain. The [annual bed](archives/README.md#an-annual-bed-at-pit-cp5) qualifies for the sequence only. Its assignment remains unknown and its thickness is a minimum. It is proximal, so the distal category does not apply.
- The [archive](archive-sites.json) contains 51 excluded or unquantified stations plus eight dates with ceilings only. Six inequalities are explicit. The two late June spans are conditional ceilings after snow percolation. None caps cumulative fallout. Preserve the [paired-mass exclusions at A22, S6 and S49](REVIEW.md#rules-applied-before-modeling), the disturbed A8 and the suspect porch A27. Neither absence nor an unmeasured trace has a calibrated detection limit.

### Earlier source cross-check on 22 December 2026

A separate extraction of [USGS OFR 01-370](https://doi.org/10.3133/ofr01370), Tables 1–6 pp. 24–31, agreed on all 156 thickness cells, including blanks and continuation rows, and all 117 tabulated coordinate pairs. Retain the [mapped Crater Peak vent](vent.json), NOAA Alaska datum shift and June 2/3 coordinate reassignment supported by the registered station symbols, measured-area ranges and published distance plot. The [AVO crater sample](https://avo.alaska.edu/geochem/station/204) is an independent location check. The summit is a different feature. All source positions are less precise than the transformed decimals.

The [survey search](SEARCH.md) and [archive review](archives/README.md) carry the initial locality lists. Follow-up searches covered AVO, DGGS, USGS, GVP and receiving areas using “Crater Peak 1992 ashfall thickness”, “Spurr 1992 Willow Palmer”, “01KW-CP5 AT-210”, “Spurr 1992 Cook Inlet Prince William Sound tephra”, “Wrangell Spurr ice core 1992” and “Spurr 1992 cendres Yukon Carmacks”. Anchorage and Matanuska–Susitna accounts overlap the surveys or lack a distinct surface. The August 16 cm and September 17 cm photographs still lack a unique station tie. A sample register or field notebook linking those sections would justify reopening them. No additional independently located primary bed emerged from lake, Gulf of Alaska or Canadian records. The [Wrangell ice core](https://doi.org/10.1029/2006JD008121) gives mass and a water-equivalent snow interval. The Carmacks report establishes occurrence. Neither supplies a local ash thickness.

The [replay](../../../benchmarks/spurr_1992.py) rebuilds the three frozen surveys, applies the four station decisions, joins the pit and two [measured profiles](archives/gardner-sections.csv) and projects the dated constraints. The [receipt](provenance.json) binds the episode files and archive, companion table, source ledgers and sequence hashes. Use `python -m benchmarks.verify_sources --case spurr-1992` to check the field records. Use `python -m scripts.build_catalogue --verify` to check the [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#spurr-1992).

## Earlier 61-site volume and held-out minima

The [transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/spurr-1992/results/angular-reach+transport-trend/README.md) uses 61 points at their minima. All eight [test splits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/spurr-1992/results/angular-reach+transport-trend/partitions.json) match the smooth-narrow comparison. Both fits passed numerical checks. Withheld observations test the probability of reaching or exceeding a threshold. A prediction can meet this test while being much too thick. **Measured-bed error and coverage cannot be evaluated.**

| Model | Earth integral of median, km³ | Integrals of pointwise quartiles, km³ | Geographic loss | Quadrant loss | Distal loss |
|---|---:|---:|---:|---:|---:|
| Transport trend | 0.7360 | 0.3626, 1.7062 | 1.661 | 1.022 | 2.204 |
| Smooth narrow | 0.8916 | 0.4516, 2.0188 | 1.643 | 1.021 | 2.176 |

Loss averages the negative log probability over each populated fold and weights folds equally. Four geographic folds and three populated quadrants each cover all 61 records. The remaining quadrant is empty. The distal test holds out 16. The weakest geographic block has loss 3.172 with transport trend. The comparison uses the same data and provides no independent validation. There are no joint volume intervals. At revision `a71ab54b599844c1388d1bc14d871aee49bb6807`, reproduce the comparison with `tephra-isopachs fit spurr-1992 --model angular-reach+smooth-narrow --output results/spurr-comparison` in a fresh location.

**Geological review.** Both maps resolve one loop at each of six displayed levels and three thinner diagnostic levels, with no ≥20° inward or ≥90° outward bends at 2% chord spacing. Yet the easterly August and September deposits blend into the northern lobe. On the primary map J1 lies inside 32 cm but its predicted 37.0 cm falls below 60 cm. August stations 9 and 10 give at least 16 cm where the model gives 7.4 and 5.7 cm. The 4 and 8 cm loops stretch toward 337.5° and miss four of 16 and five of nine qualifying minima. Both models place the 1 cm tip 47.4 km away at 339°, in an unsampled direction. Just 24/61 stations lie inside this loop. Local terrain comparisons should use the [archived observation atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e089e855ebfebc36828be804f9df4eeaeec69ff4/eruptions/spurr-1992/observations/README.md). Standard model maps use the coarse 120″ global DEM here.

Integrating the signed median grid with `benchmarks.wrapped_angular.survey_extent.case_result` gives 76.0% outside the station convex hull, 40.4% beyond the farthest site and 91.5% below 1 cm. Those shares overlap. For smooth narrow they are 79.6%, 49.2% and 93.0%. The [published sum](REVIEW.md#what-the-published-volumes-measure) of 0.152 km³ shares observations and relies partly on loading conversions. The primary estimate is 4.84 times that sum. Sparse angular coverage, widely separated dates and unconstrained tails preclude interpreting it as a measured annual volume.

Only the site-bracket screen supports [thickness–area extrapolations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/spurr-1992/results/angular-reach+transport-trend/volume-methods/volume-methods.csv). The exponential gives 0.711 km³. The power law and Weibull both give 8.719 km³ on the finite Earth. The power-law integral diverges on an infinite plane and the Weibull scale is unidentified. Their equality reflects a limiting shape, with 8.417 km³ from extrapolation. Do not average these values.

## Which observations change the reconstruction?

These exploratory refits use the [earlier 61-site sequence](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7dee9394bd2fa32bc10fa655fa6167721f021598/data/inputs/spurr-1992-sequence-reported.csv). They keep the transport trend and vary one evidence decision at a time. Use the [episode alternatives](#offline-replay) or drop the named IDs from the sequence. Convert each replacement survey to annual minima as above. Keep the undivided pit even when omitting a whole dated survey. The vent check uses 61.26556° N, 152.24115° W. Treating snow spans or suspect paired readings as literal depths tests the exclusions. Those depths stay out of the published fit.

For comparison, each row uses the same accelerated fitting procedure and a coarser integration grid of 193 radial nodes and 60 bearings. Apply `within_cells` to the median returned by `sample_field` and evaluate thickness directly at the vent. All fits passed the numerical check. On this grid the baseline differs from the published integral by 0.17%.

| Change | Sites | Median km³ | Area ≥1 cm, km² | ≥4 cm | ≥16 cm | Vent cm |
|---|---:|---:|---:|---:|---:|---:|
| All accepted minima | 61 | 0.735 | 2232 | 332 | 37.7 | 38.9 |
| Omit pit CP5 | 60 | 0.738 | 2308 | 352 | 40.2 | 39.3 |
| Omit J1 | 60 | 0.753 | 2321 | 337 | 16.9 | 19.5 |
| Join J2 and J3 by printed numbers | 61 | 0.742 | 2081 | 288 | 33.1 | 37.7 |
| Omit J2 and J3 | 59 | 0.750 | 1730 | 241 | 30.8 | 38.3 |
| Omit Finger Lake | 60 | 0.751 | 2346 | 330 | 37.4 | 38.8 |
| Omit Manley Hot Springs | 60 | 0.479 | 2163 | 343 | 37.3 | 38.8 |
| Omit both June place reports | 59 | 0.485 | 2220 | 344 | 37.4 | 38.7 |
| A13 rock readings only | 61 | 0.725 | 2217 | 331 | 36.6 | 39.2 |
| Omit A13 | 60 | 0.706 | 2333 | 357 | 37.0 | 41.5 |
| Omit A17 | 60 | 0.722 | 2412 | 355 | 37.0 | 39.0 |
| Omit S1 | 60 | 0.727 | 2218 | 354 | 46.6 | 45.9 |
| Omit S51 | 60 | 0.786 | 2347 | 318 | 31.0 | 35.2 |
| Omit A3 and A4 | 59 | 0.735 | 2346 | 364 | 42.6 | 39.8 |
| Omit A11 | 60 | 0.736 | 2261 | 339 | 38.6 | 39.0 |
| Omit S3 | 60 | 0.735 | 2262 | 336 | 38.0 | 39.1 |
| S3 at map symbol | 61 | 0.735 | 2223 | 322 | 35.1 | 38.3 |
| S51 at map symbol | 61 | 0.744 | 2289 | 339 | 38.6 | 38.9 |
| A47 at map symbol | 61 | 0.735 | 2232 | 332 | 37.7 | 38.9 |
| Omit 12 eastern sites¹ | 49 | 0.586 | 2436 | 282 | 31.9 | 35.4 |
| Vent at AVO station 204 | 61 | 0.735 | 2224 | 326 | 36.3 | 38.2 |
| Include J9 and J10 snow spans | 63 | 0.802 | 2314 | 317 | 36.3 | 38.4 |
| Include A8 snow span | 62 | 0.722 | 2224 | 300 | 30.5 | 38.5 |
| Include A22 wellhead | 62 | 0.738 | 2206 | 333 | 37.7 | 38.7 |
| Include S6 snow depth | 62 | 0.654 | 2567 | 397 | 50.4 | 56.3 |
| Include S49 metal depth | 62 | 0.682 | 2176 | 318 | 36.3 | 38.0 |
| Omit June survey | 51 | 0.233 | 478 | 118 | 11.3 | 30.8 |
| Omit August survey | 38 | 0.830 | 2954 | 408 | 46.6 | 42.4 |
| Omit September survey | 34 | 0.628 | 3658 | 327 | 25.3 | 33.7 |

¹ S32, S33, S35–38, S40–44 and S46. Without them the predicted median 250 km east and 80 km north falls from 0.170 to 0.080 cm. The 1 cm area actually increases. Deleting J1 halves vent thickness with little change to total volume. Keeping either member of the close A11 and S3 pair by itself changes volume by less than 0.2%.

The June place report at Manley Hot Springs has exceptional leverage. Omitting the shared 1–2 mm account cuts the integral by 35% but reduces the 1 cm area by only 3%. An episode-only ceiling there would also leave no annual threshold. The new station entry supersedes the shared range in the current phase table. That change and the two September additions prevent applying this sensitivity estimate directly to the current sequence.

For the full-resolution omission check, remove `CP92-J-MHS` from the reported sequence, move the remaining June rows to the end as in the replacement survey and run the standard fit on that CSV. The 60-site median integrates to **0.4798 km³**. The 1 cm line encloses 24 sites. Geographic, quadrant and distal exceedance losses are 1.859, 0.963 and 2.196. Rebuilding the splits changes their membership, including just 15 distal sites, so score differences cannot isolate the effect of including Manley. The survey omissions above also change the spatial support. Their volumes cannot be subtracted to recover the yield of an individual explosion. No sensitivity fit replaced the primary result.

## Separate episode surveys


The counts below describe the frozen episode files before [station corrections and additions](#cooperative-observers-at-four-stations). Three eruptions left different deposits on different dates. The northward June survey, eastward August survey and northeastward September survey have separate inputs, site decisions and coverage checks. Each targets the total primary airborne fallout of that episode. Locations derive from the mapped vent in the Crater Peak crater, about 3.66 km from Mount Spurr's summit.

**The three episode surveys contain 68 site constraints before aggregation.** The [156 sample lines](../../sources/spurr-1992/samples.csv) in McGimsey, Neal and Riley (2001), [USGS OFR 01-370](https://doi.org/10.3133/ofr01370), represent 117 numbered stations. Sixty-six stations supply usable depths or limits. Two additional contemporary accounts extend the June survey. The [field review](REVIEW.md) sets out the reasons for each class of decision. In particular, it distinguishes repeated samples from stations, ash beds from snow horizons, and measured depths from published loadings.

| Event, local date | Stations in OFR | Additional accepted places | Accepted | Points | Intervals | Upper limits | Radius span, km |
|---|---:|---:|---:|---:|---:|---:|---:|
| 27 June | 10 | 2 | 12 | 7 | 3 | 2 | 0.66–424.10 |
| 18 August | 51 | 0 | 24 | 14 | 9 | 1 | 3.93–171.65 |
| 16–17 September | 56 | 0 | 32 | 16 | 11 | 5 | 3.34–345.12 |

The two June limits express an interpretation of delayed observations in recrystallized snow. The six later limits are explicit inequalities in the source tables. The June point count includes a rounded named-place report. The event type describes the form of the evidence used in fitting. It does not certify precision or independence.

## Evidence by eruption

| Eruption | Inputs, cm | Site review | Integrity | Supplementary checks |
|---|---|---|---|---|
| June | [Reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-june-mcgimsey-2001-reported.csv) · [Fitting](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-june-mcgimsey-2001-fitting.csv) | [Localities](june/localities.csv) · [Archive](june/archive-sites.json) | [Provenance](june/provenance.json) | [Coverage](june/coverage.csv) · [Alternative inputs](june/sensitivity.csv) |
| August | [Reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-august-mcgimsey-2001-reported.csv) · [Fitting](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-august-mcgimsey-2001-fitting.csv) | [Localities](august/localities.csv) · [Archive](august/archive-sites.json) | [Provenance](august/provenance.json) | [Coverage](august/coverage.csv) · [Alternative inputs](august/sensitivity.csv) |
| September | [Reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-september-mcgimsey-2001-reported.csv) · [Fitting](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/spurr-1992-september-mcgimsey-2001-fitting.csv) | [Localities](september/localities.csv) · [Archive](september/archive-sites.json) | [Provenance](september/provenance.json) | [Coverage](september/coverage.csv) · [Alternative inputs](september/sensitivity.csv) |

The reported and fitting files contain the same accepted evidence in each case. The complete, unfiltered observations remain in the [source transcription](../../sources/spurr-1992/samples.csv) and [sample checks](sample-checks.csv). IDs end in the numbered station, prefixed by `J`, `A` or `S` for the event. `CP92-J-FL` and `CP92-J-MHS` are the two named June places. Join sample lines by table number, PDF page and data row. Consult the [original sources](../../sources/spurr-1992/) for full comments, headings and footnotes.

- [Field review](REVIEW.md) covers site selection, units, preservation, deposition processes, duplicate reports and published estimates.
- [Original plates and enlargements](plates/) cover all numbered sites, including unmeasured and disputed ones. [Symbols](../../sources/spurr-1992/markers.csv), [registration](plate-registration.csv), [station coordinates](station-positions.csv) and [vent](vent.json) preserve the data behind the map checks.
- [Neighbouring sites](neighbours.csv), [named places](place-checks.csv), [terrain](terrain.csv) and [seismometers](seismic-controls.csv) check alternative interpretations of locations.
- [Source search](SEARCH.md) records observations outside the tables, overlaps, unresolved attributions and priorities for further work.
- [Validation design](SPLIT-DESIGN.md) separates geographical support from numerical feasibility. The [forecast plan](FORECAST-PLAN.md) records the subsequent modeling decisions. No held-out forecasts enter these field choices.

## What the surveys can test

[Accepted sites](design/geometry.csv) occupy angular spans of only 21°, 43° and 38° respectively. Cross-track edges are weakly sampled, and many distal samples have a mass measurement but no depth. August's reported secondary maximum in mass loading extends far beyond its last usable thickness observation. No fitted isopach, model volume or successful along-track forecast on its own establishes the missing edges or tails. The published bulk and dense-rock volumes have different derivations and share evidence with this collection.

## Offline replay

Run from the repository root with the project environment active. No network connection, private file or model fit is required.

```sh
python -m benchmarks.spurr_1992 --verify
python -m benchmarks.spurr_1992_design --verify
python -m benchmarks.spurr_1992_support --verify
python -m pytest -q tests/test_spurr_1992.py
```

[The field replay](../../../benchmarks/spurr_1992.py) checks source hashes, assembles station evidence, checks geodetic transforms and regenerates every principal CSV and all alternatives in memory. The [sensitivity definitions](../../../benchmarks/spurr_1992_sensitivity.py) identify the affected evidence and whether a change concerns location, depth, grouping or inclusion. The alternative hashes describe input scenarios. No refit is implied. To write the corresponding files and the three candidate registry entries into an ignored working directory, run

```sh
python -m benchmarks.spurr_1992 --verify \
  --sensitivity-dir results/spurr-1992/sensitivity \
  --registry-out results/spurr-1992/registry.json
```

The [geographic design replay](../../../benchmarks/spurr_1992_design.py) enumerates candidate splits. [An independent implementation](../../../benchmarks/spurr_1992_support.py) checks support and interval-width effects. The [source instructions](../../sources/spurr-1992/README.md#geodetic-context-and-replay) cover optional re-extraction of PDF drawings, Bulletin excerpts and elevation data.
