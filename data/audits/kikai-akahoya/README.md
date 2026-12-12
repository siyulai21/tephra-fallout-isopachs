# Kikai–Akahoya eruption · Plinian Unit A

**187 separate sites** constrain the primary ash and pumice fall of the opening Plinian phase. The input has 159 measurements, 18 minima and 10 intervals. It excludes the welded intraplinian current deposits of Unit B, climactic flow deposits, the widespread later Akahoya ash, tsunami sand and reworked material. A volume fitted to this target represents one eruption phase.

[Reported observations](../../inputs/kikai-akahoya-unit-a-reported.csv) · [Fitting observations](../../inputs/kikai-akahoya-unit-a-fitting.csv) · [Localities and decisions](localities.csv) · [All source rows](sections.csv) · [Original files and figure references](../../sources/kikai-akahoya/README.md) · [Checksums](provenance.json)

## Event, age and source location

The [Smithsonian Global Volcanism Program](https://volcano.si.edu/volcano.cfm?vn=282060&vtab=Eruptions) assigns VEI 7 to the Akahoya event. Its 4350 BCE entry explicitly uses uncalibrated radiocarbon. We use the rounded **7.3 ka** event age of [Haruta, Maeno and Suzuki (2026)](https://doi.org/10.1016/j.jvolgeores.2026.108541). [Kuwahata (2013), pp. 112–113](https://doi.org/10.4116/jaqua.52.111) reviews the Lake Suigetsu varve and calibrated radiocarbon estimates, including the 7,165–7,303 cal BP interval from the [SG06 chronology](https://doi.org/10.1016/j.quascirev.2013.01.026). This is a regional age assignment. None of the outcrop thicknesses depends on a local radiometric age or on a lake core measurement.

Haruta et al. infer a source in the western part of the submarine caldera. The GVP reference position **30.793° N, 130.305° E** supplies a reproducible proxy at the western end, near Satsuma Iwojima. The precise prehistoric vent is unresolved. Small shifts matter most for the sections within 2 km. Decimal positions in the workbook refer to measured outcrops. We use them as geographic longitude and latitude, with no explicit datum or survey error specified. Stored digits identify records and do not imply comparable field accuracy.

## Reconciliation

| Source group | Localities | Fitted | Other decisions |
|---|---:|---:|---|
| Haruta et al., A total | 227 | 186 | 20 patches, 12 qualitative records and nine reworked totals without a quantified primary bed |
| Additional profile | 1 | 0 | Same date and position as the section at Takeshima Harbor |
| Additional locations in the text | 2 | 0 | Locations 1 and 7 lack an in-place thickness in the outcrop table |
| Additional survey checks | 141 | 0 | Of 142 none_UnitAB rows, one also appears on A total |
| Miyawaki excavation | 1 | 1 | Mean of a defined excavation |
| **Total** | **372** | **187** | **184 archive probes and one linked repeat** |

The [section reconciliation](sections.csv) preserves 766 rows with original cell values, dates, coordinates, notes, worksheet and row numbers. The primary key is the outcrop code. Dates span 25 September 2021 through 31 January 2025 and come from the thickness or observation date column. The ID can describe a different visit. The clast-axis and maximum-diameter columns use millimetres and do not enter bed thickness. On A1(tk1), 59 otherwise empty rows contain only a zero in clast column T. None has a location or thickness.

The nine component sheets contain A0 (5), proximal A1 (14), distal A1/tk1 (52), A2 (11), A3 (9), proximal A4a (15), distal A4a/tk2–9 (50), tk8 (38) and A4b/tk10–12 (203). The tk8 measurements are nested within A4a and never added twice. For each total the ledger lists the numeric components' sum, counting the stated minimum of an inequality and leaving unquantified components out. This column serves as a check. Missing components do not count as surveyed zeros. The principal coordinates come from A total, with component offsets no greater than 5.11 m. Fitting uses a single observation per section. Excel roundoff is removed from the accepted numeric values while [sections.csv](sections.csv) preserves the source digits.

The [numbered-location crosswalk](numbered-locations.csv) links all 23 locations in the paper. The word “absent” in the comparison sheet means the outcrop code is missing from the workbook. Loc. 1 (Heikenojo 1) has reworked intervals and scale breaks in Fig. 3a. Loc. 7 has an exposure of Unit B in Fig. 9b. Neither yields a defensible numeric Unit A thickness. Both retain the explicit degree-minute-second positions.

At Takeshima Harbor the components for 2022102202 (20, 4 and 121 cm) have exactly the dates and positions of 2022102201, including the more precise component coordinates. The latter has its own explicit total and is Loc. 11 in Fig. 3b. We retain this section once. The other partial log gives no independent position.

## Which beds enter

The published abstract separates A0 ash, A1 pumice, the ambiguous A2, and the subsequent A3, A4a and A4b fall sequence. The [authors' supplementary material and field photographs](../../sources/kikai-akahoya/README.md#supporting-material) distinguish these from the intraplinian welded units. Where an investigator reports an intact Unit A thickness we use their total, even if the component table is incomplete. Approximate entries `c.a.180` and `c.a.150` remain marked in the ledger. The field evidence supplies no numerical error bar.

### Ten A2 intervals

A2 can contain current deposits or ash falling from a current-generated plume. At Nagahama 1 the section and photograph show deformed pumice in A2 (Figs. 3a, 4f–g). The field total is an upper endpoint conditional on preservation of the measured package. The lower endpoint takes the lesser of the package minus A2 and the sum of measured fall components excluding A2. This accommodates mismatches between the component sheets and total without assigning a disputed thickness to direct fall. The quantities in the table are centimetres.

| Outcrop | Total | A2 | Sum excluding A2 | Accepted |
|---|---:|---:|---:|---:|
| 2022102201 | 232 | 4 | 228 | 228–232 |
| 2022102401 | 134.5 | 5 | 94.5 | 94.5–134.5 |
| 2022102402 | 150.5 | 4 | 146.5 | 146.5–150.5 |
| 2022102405 | 165 | 5 | 160 | 160–165 |
| 2022102505 | 103.8 | 5 | 101.8 | 98.8–103.8 |
| 2022102601 | 115 | 30 | 85 | 85–115 |
| 2023013101 | 193 | 5 | 142 | 142–193 |
| 2023013102 | 84 | 4 | 77 | 77–84 |
| 2023013104 | 232 | 5 | 195 | 195–232 |
| 2023020201 | 216 | 3 | 216 | 213–216 |

At Utsunzaki and 2023013102, the 2025 totals postdate the January 2023 component readings. At Komoriko the A4a photograph (Fig. 4h) shows several facies, and the component sheets do not account for 35 cm of the package. At 2022102505 and 2023020201 the component sums exceed the recorded total by 3 cm. The wider bounds retain those discrepancies. Erosion or thickening between exposures could defeat the assumption that the two logs constrain the same preserved package.

### Minima and discordant sections

- At 2021092602 and 2021092603 vegetation obscures the bed. At 2022050301, 2023011413, 2023011416, 2023032102, 2023032902 and 2023033002 the upper contact is unconfirmed. The A total inequalities include the measured components. For example, 2022050301 preserves 13 + 8.5 + >20 cm, giving >41.5 cm. Adding the 4 cm tk8 value again would duplicate part of A4a.
- At 2023020501, 2023020510 and 2023020516 on Satsuma Iwojima the authors give >200, >600 and >500 cm. The section breaks, evidence of redistribution and the thickness of overlying Unit B make a whole-cliff measurement inappropriate. The Sakamoto photos in Figs. 4a–b identify the thick Unit A package, and Fig. 9a separates Unit B. We retain the field minima with explicit uncertainty about primary preservation at these proximal exposures.
- At 2022050404, 2022050409, 2022050410 and 2023010711 the totals match the numeric beds exactly, leaving a component marked `triv.` or `obs.` unresolved. Use the measured sums of 42, 42, 32 and 26.5 cm as minima. No arbitrary thickness is assigned to those marks.
- At 2022050304 the reworked A4b and total leave a 16 cm A1 minimum. At 2022102602 (Nagahama 2) the A1 entry is reworked, so only A0, A3 and A4a contribute 1 + 3 + 10 = 14 cm of the 73 cm section. At 2022102301 (Sataura 1), Fig. 3b marks reworking and a questionable A1 assignment. We retain the identified 165 cm A4a alone from a 222 cm package.
- At Koabi (2023020301) the direct total of 119 cm and A4a of 109 cm were measured on 3 February 2023. A1 was measured on 17 April 2023. The later 25 cm measurement combined with the earlier A4a would yield 134 cm. We use the direct total because the workbook does not establish unchanged contacts between visits. Oura (2023020401) has a similar 35 cm total against 34 cm in components from two visits.

All 18 minima enter the fitting table as points at the preserved minimum. The original lower qualifiers remain in the reported input and score as exceedance events in field validation. The ten intervals retain both endpoints.

## Additional field record from Miyawaki

The [excavation report](https://www.jomon-no-mori.jp/wp-content/uploads/2020/04/H46001-3-0028.pdf) identifies site 88, Ōsaki, Kagoshima, at 31°27′00″ N, 131°00′12″ E. The site register position represents the 9,000 m² excavation, surveyed on a 10 m grid in 2015–2017. Its nearest Haruta locality is 2023021002, 4.58 km away. The measured site mean of **10 cm** for Ⅴc, 幸屋降下軽石 (Kōya pumice fall), is repeated as approximately 10 cm in the geological account. The station enters once as KA-MIY88.

The [four-layer transcription](../../sources/kikai-akahoya/miyawaki.csv) separates overlying Akahoya ash Ⅴa (30 cm) and sand Ⅴb (10–30 cm) from the fallout and the underlying local sand Ⅴd (5–8 cm). The geologist reports no Kōya flow deposit here and no conspicuous weathering or gully erosion at the basal sand–pumice contact. The source of the underlying sand remains uncertain. Sand injection can remove fall at other excavations, so this average applies only to Miyawaki. The site's pottery residue dates concern earlier occupation. The 7,300 cal BP correlation in the report uses the regional tephra chronology.

## Occurrences, survey checks and open leads

The [archive inventory](archive-sites.json) supplies locations for predictions. The [neighbour table](neighbours.csv) gives the bearing, vent distance and nearest three accepted sections for every probe. The [sector counts](coverage.csv) show strong northeast and east sampling. Only one fitted site falls in the southern sector and none in the southwest. Quantitative observations lie 1.56–144.01 km from the reference point. Four Unit D checks on the Kii Peninsula extend beyond 500 km and provide no numeric constraint on this phase.

- Twelve A4b and total entries marked `triv.` lack a quantitative scale. At 2022091517 a patchy fine pumice layer is identified beneath K-Ah, with 3 cm at neighbouring 2023013003 only 1.30 km away. The neighbouring reading cannot set a threshold. Nine other totals labelled `rew.` have no separately quantified primary component.
- Twenty A4b notes say “patch”. A height of residual pumice can reflect loss or concentration. The measured height lacks a transferable preservation fraction or evidence for the original bed's continuity. At 2023051012 the same date and coordinates have both a 0.5 cm patch and a survey check recording Unit D. We retain one unresolved probe. Even its closest measured site, 2023051216, is 17.76 km away.
- The supplementary survey tab identifies younger C, D, K-Ah or K-Ky at each site. The authors' Fig. 7a distinguishes these checks from points where Unit A was present. We retain the checks as survey evidence, with no secure preservation calibration for the earlier unit. Two Yakushima checks discuss tsunami or reworked deposits. [Nanayama and Maeno](https://doi.org/10.1111/iar.12291) describe 30 cm of tsunami gravel at Koseda. That thickness belongs to the gravel body.
- The [Nishihara crosswalk](nishihara.csv) checks all 65 Table S2 profiles. Twenty-four have K-Ah entries. At Locs. 4, 5 and 8-1 the 20, 25 and 20 cm readings concern K-Ah, with no separate Unit A at the corresponding survey checks. Loc. 7-2 has 25 cm of K-Ah. Haruta's Loc. 22, 13.4 m away, records a distinct 1.5 cm A4b bed. We retain that direct measurement. The four reported position pairs differ by 13–59 m.

[Search log and remaining coverage gaps](search.md) · [Source replay program](../../../benchmarks/kikai_airfall.py)

## Influence of the evidence

Omitting the ten mixed A2 sections changes the median integral from 4.278 to 4.347 km³. Removing the three Iwojima minima gives 4.725 km³. Removing three readings reconstructed from preserved components gives 4.914 km³. Weaker single-component minima at four locations give 4.272 km³. The Miyawaki excavation has little effect on that integral (4.274 km³ when omitted). The contrast between removing sections and weakening their evidence is important for the proximal footprint.

The [sensitivity results](wrapped-sensitivity.csv) include point predictions, sampled contour reach and independent whole-Earth quadrature. The [case page](../../../eruptions/kikai-akahoya/README.md) uses the map grid integral for the principal volume. Verify the scenario inputs with `python -m benchmarks.wrapped_angular.survey_sensitivity kikai-akahoya --verify`.
