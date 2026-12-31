# El Chichón, B airfall of 3–4 April 1982

This page documents the historical B-only replay. The [current all-phase audit](PHASES.md#proximal-b-erosion-and-full-paper-check-on-31-december-2026) qualifies 21 of these readings as minimum B thicknesses after checking the authors’ erosion warning on p. 130. The original signed inputs and diagnostics below remain available for comparison.

## Local section coverage

**el-chichon-1982** · Of the previously undecided sections, 4 were judged complete and 3 partial. Treat the locality reports of accumulated ash following the explosions as local totals or limits. The EG observations of B and the April 3 reading before the evening explosion select only part of the sequence.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

[A1, A2, B and C field register and expanded map](PHASES.md) · [Source files](../../sources/el-chichon-1982/README.md) · [All 69 station decisions](localities.csv) · [Other reports](../../sources/el-chichon-1982/other-reports.csv) · [Coverage](coverage.csv) · [Archive inventory](archive-sites.json) · [Checksums](provenance.json)

The [Smithsonian Global Volcanism Program, volcano 341120](https://volcano.si.edu/volcano.cfm?vn=341120&vtab=Eruptions) assigns **VEI 5 to the 1982 eruption sequence**. The model represents only the **B Plinian fallout** of [Carey and Sigurdsson (1986)](https://doi.org/10.1007/BF01046547), from the phase beginning 4 April at 01:35 UTC, the evening of 3 April locally. The letter refers to the authors' subdivision of the 1982 falls. GVP also uses the label *Tephra unit B* for a much older deposit around 1360 CE. The two stratigraphic classifications must be kept separate.

## Material and timing

Carey and Sigurdsson distinguish A-1 on March 29 UTC, B and C on April 4 UTC. Their aggregate volume and plume estimates span several falls. [Sigurdsson, Carey and Espindola (1984)](https://doi.org/10.1016/0377-0273%2884%2990055-6) identify fallout, surges and flows during the second major explosive episode. [Macías, Sheridan and Espíndola (1997)](https://doi.org/10.1007/s004450050155) place the B fallout after the first surge, block-and-ash flow and intervening current units of phase III. The later F2 and S2 current deposits and phase IV fall C are also outside the target. The earlier chronology gives 01:39 UTC for the second explosion. The station authors and phase reappraisal use 01:35 UTC. These are onset times for the episode.

The [IAVCEI file](../../sources/el-chichon-1982/thickness.txt) supplied by Steve Carey classifies these local thicknesses explicitly as fall B. That direct unit assignment governs. A numerical total across multiple 1982 units, a hot current thickness, pumice clast diameter and mineral percentages cannot replace a measurement of this bed.

## Replaying the field table

There are 69 lines of data after the five-line header, all at distinct geographic positions. The file contains no field codes. Each stable ID uses the original one-based physical line, so ECB-006 refers to the first station. The [reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/el-chichon-1982-carey-1986-reported.csv) and [fitting](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/el-chichon-1982-carey-1986-fitting.csv) files contain the same **63 positive thicknesses**, spanning 1 to 200 mm or 0.1 to 20 cm. Six zeros remain available for unconditioned predictions.

- Divide the first column, Thickness(mm), by ten for centimetres. Retain 1.5 mm at ECB-009 as 0.15 cm.
- Use the authors' degrees, minutes and seconds. Apply the western sign to the whole longitude. A resolution of 15 arcseconds is common, or about 440–460 m per step here. The exported decimal places permit replay and imply no survey precision.
- Use the [companion vent](../../sources/el-chichon-1982/EC_vent.txt) at 17.360° N, 93.228° W. The current Smithsonian reference at 17.3602° N, 93.2297° W lies 182 m away.
- The projected columns have thousands separators. Removing 10,000,000 m from every northing and interpreting the pairs as WGS84 UTM zone 15N reproduces **68 of 69** printed geographic locations to within 1 mm. The derivation of these columns and their datum are unspecified. Their close agreement tests parsing and internal consistency only. The ledger publishes both coordinate pairs and their geodesic separation for every line.

### Unusual records

**ECB-048, 54 mm.** The table gives 17°21′15″ N, 93°10′15″ W. Its grid pair of 481,851.245 m and 11,919,665.385 m decodes to 17°21′45″ N at the same longitude, 922 m farther north. Use the same explicit DMS fields as for all other rows. The grid coordinates elsewhere reproduce the 15-second increments almost exactly, consistent with a transformation of rounded angles. Either position is plausible. A pre-conversion notebook would resolve the discrepancy. The 80 mm site immediately to the south has a different latitude and thickness. There is no basis for merging them.

**ECB-049 and ECB-050, 140 and 200 mm.** The nearest point is 2.14 km SW and the thickest is 5.00 km ESE. The positions agree with both coordinate representations. [Engwell et al. (2015)](https://doi.org/10.1007/s00445-015-0942-y) describe a downwind maximum around 6 km. Retain the explicit site thicknesses. Thirteen stations within 6 km lie in the distance range affected by currents. The division of fallout and adjacent current beds relies on the compilers' stratigraphy here. Individual contact logs and any local erosion corrections have not been recovered. No other units are added to the two thick records.

**ECB-074, 6 mm.** The last line follows several points southeast of the volcano, yet its longitude is 93°52′30″ W. The corresponding easting of 406,888.013 m agrees. The WSW point lies 76.49 km from the vent and 68.43 km from its nearest positive neighbor. Engwell Fig. 5 shows this isolated western point in its El Chichón panel. This is a reuse of the same survey, so a mistake predating publication remains possible. The two-way ENE–WSW transport described in the literature makes a western fall plausible. A one-degree edit to align the point with the preceding rows would invent a location. Keep it as printed and interpret the western footprint cautiously.

### Six reported absences

[Engwell et al. (2015), Fig. 5](https://doi.org/10.1007/s00445-015-0942-y) marks sites with no ash observed in red. These markers agree with the six numerical zeros. The plot was checked for semantics and coverage only. All coordinates and values come from the native table.

| Site | Distance from vent | Nearest measured B site | Separation | Neighbor thickness |
| --- | ---: | --- | ---: | ---: |
| ECB-006 | 55.90 km | ECB-009 | 17.01 km | 1.5 mm |
| ECB-007 | 49.48 km | ECB-009 | 17.19 km | 1.5 mm |
| ECB-008 | 28.80 km | ECB-027 | 9.45 km | 10 mm |
| ECB-011 | 42.56 km | ECB-009 | 20.23 km | 1.5 mm |
| ECB-017 | 17.23 km | ECB-037 | 6.52 km | 1 mm |
| ECB-018 | 16.20 km | ECB-037 | 3.23 km | 1 mm |

For each of these sites we have no verified search area, intact reference section or threshold for distinguishing thin B ash from weathering, disturbance or adjacent phases. Detecting 1 mm at a different station establishes no uniform sensitivity. The six absences stay in the archive as **inspected, no bed observed** with no fitted limit. Their north and northwest positions flag weakly supported margins. Of the 63 positive sites, 18 are NE, 13 E, 10 SE, eight N, five S, five SW and four W. None are NW.

## Additional records sought

The [supplementary review](../../sources/el-chichon-1982/other-reports.csv) separates source-specific quantities from the station file. [Smithsonian SEAN March 1982](https://doi.org/10.5479/si.GVP.SEAN198203-341120) gives early local estimates. Nicapa's 7.5 cm was reported before the evening event. Its subsequent 25–40 cm total and Ostuacán's 15–20 cm describe the accumulated deposits. No common measured point, complete pre- and post-B sections or successive contact readings link these reports. A settlement midpoint and a regional cumulative range do not define a site limit. The [April update](https://doi.org/10.5479/si.GVP.SEAN198204-341120) records about 100 sampling sites and difficulty distinguishing the 3 April layer distally. Its map shows compacted multi-event ash. The later explicit B table provides the finest unit classification recovered.

[Juvigné (1983), §3, Fig. 2 and Table 1](https://popups.uliege.be/0037-9395/index.php?id=3188) reports 17 early samples at six named stations. Mineral percentages do not quantify local thickness or whole-deposit mass per area. A separate roadside collection in April 1983 sampled bulk deposits whose component falls were generally inseparable away from the vent. [Donnay and Juvigné (1985)](https://doi.org/10.3285/eg.35.1.17) analyze 74 such samples. Their sample distribution, concentration surfaces and the earlier 1 mm selection contour supply no individual B bounds. [Alfaro Sánchez and Cervantes Borja (1987)](https://doi.org/10.14350/rig.59408) report soil profiles and analytical depths from the affected region, without independent B thicknesses.

The search followed El Chichón, El Chichonal, Chiapas, *ceniza*, *depósitos de caída*, *espesor*, *retombées*, the B unit, the named towns, and Carey, Sigurdsson, Coutiño, Corzo, Borraz and Juvigné across the Smithsonian, IAVCEI, University of Rhode Island, UNAM, Université de Liège, Crossref, DataCite, DOAJ and citation records. The [1986 institutional entry](https://digitalcommons.uri.edu/gsofacpubs/1109/) and [1984 institutional entry](https://digitalcommons.uri.edu/gsofacpubs/1119/) link to publisher records. Their full field sheets were unavailable. Juvigné cites the Coutiño group volume study as in preparation. A separate field register for that work was not recovered. Later [fine-ash transport](https://doi.org/10.1007/s11069-008-9283-x) and [numerical dispersal](https://doi.org/10.1016/j.jvolgeores.2012.04.006) leads yielded no independently verified B station pairs. This case consequently estimates a single fall within the VEI 5 sequence.

Rebuild offline with `python -m benchmarks.chichon_airfall`. Check bytes with `python -m benchmarks.chichon_airfall --verify`.

## Influence of the evidence

The isolated 6 mm western observation matters much more to the estimated area than the position conflict. Omitting ECB-074 reduces the median integral from 0.274 to 0.129 km³, whereas omitting ECB-048 yields 0.273 km³. The alternate location for ECB-048 comes from the projected coordinates in the station file. A separate test omits the 14 and 20 cm proximal readings together.

The [sensitivity results](wrapped-sensitivity.csv) include point predictions, sampled contour reach and independent whole-Earth quadrature. The [case page](../../../eruptions/el-chichon-1982/README.md) uses the map grid integral for the principal volume. Verify the scenario inputs with `python -m benchmarks.wrapped_angular.survey_sensitivity el-chichon-1982 --verify`.
