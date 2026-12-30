# Hudson, 8–15 August 1991

**Current primary survey** · [141 fitted sections and holdout scores](../../../eruptions/hudson-1991/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991)

The [northeast lapilli section](fissure.md) adds a 10 cm minimum from the first fall. The [current register](fissure-provenance.json) has 142 sections including 41 partial ones. One section has no usable whole-deposit bound. The other 141 contribute 97 measurements, four intervals and 40 minima.

The [12–15 August transect](scasso.md) now extends to Estancia El Volcán, about 463 km southeast of the vent. Two new sections and a primary exposure at Perito Moreno supersede the earlier town-only interpretation. The [four section records](scasso.csv) use Phase II once at each location. The [layer readings](scasso-layers.csv) preserve local detail.

## Paired layers at Laguna sin Nombre

On 30 December 2026 UTC we recovered **six bed observations in three sections** from the [original terrestrial register](../../sources/hudson-1991/terrestrial_measurements.csv), rows 44–46 including the header. [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) report two traverses of each exposed face on 12 January 2020. Row 44 describes two sampled grey layers, the finer basal unit below coarse ash. Rows 45–46 repeat that order. The pair in the notes gives the basal widths. The two thickness columns measure the full bed. Taking the within-face differences gives the coarse widths. Each face contributes once to its section.

| Section suffix | WGS84 longitude, latitude as recorded | Full face readings, mm | Basal, mm | Coarse remainder, mm | Retained basal + upper, cm |
|---|---|---|---|---|---|
| CCL1_S01 | −71.84252, −46.52327 | 105, 97 | 45, 42 | 60, 55 | 4.4 + 5.7 = 10.1 |
| CCL1_S02 | −71.84251, −46.52314 | 35, 35 | 20, 15 | 15, 20 | 1.8 + 1.7 = 3.5 |
| CCL1_S03 | −71.84245, −46.52308 | 77, 80 | 40, 35 | 37, 45 | 3.8 + 4.1 = 7.9 |

Use the table’s whole-millimetre precision for cumulative heights above the base. Round the mean internal contact and the mean total once each, with half millimetres rounded upward, then difference the heights and divide by ten. Thus S02 has equal unrounded means of 17.5 mm. Its apparent 1 mm difference comes entirely from rounding. S03 has a mean total of 78.5 mm and a recorded 79 mm. The individual raw widths above remain the basis for finer comparisons. The GPS datum is assumed. The three site numbers and unique coordinates distinguish the exposures despite their proximity. In the same series S04–06 have only coarse ash recorded. No thin basal unit is inferred there.

[Streeter et al. (2024)](https://doi.org/10.3389/feart.2024.1433960), §§2.4, 3.2–3.3 and 4.1, pp. 6, 8–9, 13, describe coherent layers at stable vegetated shrub sites, grain-size changes within CH1991 and a lack of persistent, correlatable subunits. No intervening soil or older ash is identified on these three faces. Infer complete local sections, retaining the risk of wind removal or trapping during early redistribution. The measured means are proxies for primary fallout. The colour changes cannot be equated with Phase I and II or the [Scasso numbers](scasso.md). The [sample register](glass.csv) links IERTS000H to S01 without a phase-specific analysis. Keep **unknown** phase attribution on both components, using site-specific labels. For Phase II thickness use only the existing independent assignments elsewhere.

The [new phase register](../../inputs/hudson-1991-phases.csv) has 162 readings across 142 sections, with the same 101 complete and 41 partial sections. The 137-site reported and fitting surveys are unchanged. The [previous register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f950df79fd8d772b80d26cf62ad1f0850bf54e47/data/inputs/hudson-1991-phases.csv) gives the unsplit control. Section sums, endpoints and all identifiable regional contributions agree. The legacy survey design can no longer treat these components separately as local totals. The section model still combines them. See [source fingerprints](fissure-provenance.json).

Crossref searches for Hudson 1991 near Puerto Deseado and for marine and lacustrine sediment records near Aysén and General Carrera yielded no further station log. The search for Santa Cruz pasture ash in Spanish and the OpenAlex queries were rate-limited. DataCite returned no matches for `Hudson 1991 tephra Argentina` or `Hudson tephra Aysen`. Rechecked the 73 pit records and 40 core drives. Mixtures at LLP_G01–02 and G05 and LM_G01–03 lack a basal thickness separable from soil. The LM01a and LM02 core masses concern mixed sediment. Neither supports a calibrated retention bound. The next useful evidence would be separate analyses of the two S01 samples or contact photographs keyed to these three faces.

## Glass chemistry and the two August falls

**Earlier on 30 December 2026 UTC.** The [register before splitting the three shrub sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f950df79fd8d772b80d26cf62ad1f0850bf54e47/data/inputs/hudson-1991-phases.csv) retained 159 readings in 142 sections. Sixteen previously unknown assignments become ambiguous. Glass identifies a likely contributor without measuring its share of the local bed. The register now has **50 certain, 21 ambiguous and 88 unknown** rows. The [preceding register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0d4aa68f45f1823bc8c3e1e841b6d21776c15cbe/data/inputs/hudson-1991-phases.csv) had SHA-256 `ea8946b4e25822700e82e1a30b4c5ac422d334d02babb298eef0f37215f0f352`. No thickness, endpoint, position or completeness flag changed. The [137-site source survey](../../inputs/hudson-1991-fissure-reported.csv) still omits all five [interim reports](#the-northern-fall-and-the-august-chronology). Four share town proxies with later readings. In the section fit the four interim amounts supply separate minima and the early ceiling supplies no whole-eruption bound. Never add the visits together.

[Kratzmann (2009), pp. 11–12, 71, Tables 1.4 and 2.6](https://doi.org/10.23860/diss-2317) differentiates **matrix glass** at 50–54 wt% SiO₂ in Phase I from 60–65 wt% in II. The Phase II units themselves overlap. [Kratzmann et al. (2010), pp. 337–340, 347–348](https://doi.org/10.1016/j.jvolgeores.2009.11.021) and [Boletín 44, pp. 30–32](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896) support different dispersal directions. Geography alone cannot establish either assignment. For the aggregate II column use the existing sum `II-A+II-B+II-C+II-late`. The alternatives mean I alone or I plus that sum at AY20, and the sum alone or with I elsewhere. This tests the local package without claiming four visible beds, resolving the internal contacts or setting an absent phase to zero.

* **H91-AY20.** [Wils et al. (2020), Fig. 9 and §4.4, pp. 13–14](https://doi.org/10.1029/2020JB019405) report basaltic trachyandesite. The AY20 plus signs cluster with the low-silica 1991 comparison glasses in both panels, well below the Phase II field. Some points lie beyond the narrow reference range. Infer I with possible II admixture. Retain the [1.5–2.5 cm interval](AYSEN.md) at the covered marker between turbidites. Do not transfer the truncated MD07-3117 thickness.
* **H91-LJe14B-E1.** [Fagel et al. (2021), §§3.1, 4.3, 5.1, pp. 6–7, 9, Figs. 2–4](https://doi.org/10.1016/j.quascirev.2021.107134) report nine E1 glass analyses averaging 62.39 ± 1.07 wt% SiO₂ and 2.48 ± 0.10 wt% K₂O. Infer II with I unresolved. The sharp-based buried E1 lies at 4.5–5 cm, in the 1981–1996 CE radionuclide age interval, despite the regional non-deposition account in §2. The 4–5 cm analytical sample and 4.5–4.9 cm age-model removal in Table 2 serve different purposes. Use the logged **0.5 cm** once at 46°50′42″ S, 72°00′47″ W. E2 is the deeper 1971 candidate. The second coring attempt failed.
* **Six lake drives and eight pits.** [Streeter et al. (2024), §§2.7, 3.2, 3.5, 4.1, pp. 7–10, 13–14, Fig. 8](https://doi.org/10.3389/feart.2024.1433960) identify one discrete CH1991 horizon, compositionally homogeneous overall. Their 367 shards from 20 locations across all six lakes and catchments overlap Phase II, with outliers. The [sample crosswalk](glass.csv) checks all 21 IGSNs from IERTS0001 through IERTS000L against the [Lawson et al. field tables](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). Names and both coordinates agree. Row counts include the header in the [core](../../sources/hudson-1991/lake_core_measurements.csv) or [pit](../../sources/hudson-1991/terrestrial_measurements.csv) file. The year is the SESAR assignment, not an independent date. Of 19 identifiers linked by [Streeter's glass dataset](https://doi.org/10.60520/IEDA/113146), exclude LS06 without a depth, mixed LM01a, LM02 and LM_G03, and the **1971** sample at LS_W03. This leaves suffixes **1, 3, 6–9, A, D, E, G, I–L**. Only these retained 1991 sample sites inherit the pooled evidence for II. Neither the 19 links nor the pooled plot identifies the full set of 20 stations by analysis. The workbook was unavailable for independent shard checks. This is a weaker inference than the two core-specific comparisons. Reopen if station analyses identify a different group.

Streeter et al. §2.7 selected the 63–500 μm fraction. Excluding Phase I alone at the 14 linked sites is a shared assumption about the sampled population. Test restoring all 14 to unknown together.

The [contacts](#southern-field-sheets) stand independently. For example, LS_G01 has younger coarse ash over a possible older 8–12 mm bed. CCL3_G04 retains a measured layer in a **partial** section because of possible wash. CCL1_S01 has no linked glass record. Its two textures cannot identify phases. Of 73 pits and 40 named drives, 65 and 33 remain in the survey. The other 84 retained pit and core records, SD2–4 and PC0607B lack comparable sample ties. Neither a grain-size profile nor an analysis of the neighbouring Anónima A core transfers to a B-core phase.

Crossref searches included `Hudson 1991 tephra phase fissure I II Aysen` and `Hudson 1991 erupcion espesor fase ceniza Aisen`. DataCite `Hudson 1991 tephra Streeter` recovered IEDA 113146. OpenAlex rate-limited the searches. The Scasso and Streeter papers repeat surveyed areas, with no new distal station key. [Source hashes](fissure-provenance.json) cover the papers and IEDA DataCite record. The crosswalk records the SHA-256 of each DataCite JSON and SESAR page retrieved by sample DOI. A linked sample supplies no new thickness.

### How much depends on the shared glass evidence?

[Single](../../../eruptions/hudson-1991/README.md) remains 5.455 km³ because every section total and bound is unchanged. Joint rises from 10.083 to 10.432 km³. Keeping only the two direct revisions and reverting all 14 linked assignments to unknown gives 10.323 km³. Much of the increase is in the unassigned component, which grows from 8.408 to 8.752 km³ in the full revision. No station gains a measured split.

The measured section targets and folds are unchanged. Single retains mean absolute log errors of 0.379 across blocks and 0.573 at the outer sites. Joint changes from 0.4122 to 0.4129 across 97 measurements and from 0.477 to 0.483 at 22 outer sites. The attribution change offers no clear gain in section prediction.

## Juncal Alto and Río Ibáñez

**H91-JA12, about 4 cm.** [Lachowycz (2016)](https://doi.org/10.5287/ora-jvy17qav5), Supplementary Table 4.1, p. 266, gives the base of the white medium lapilli at 6 cm in the Juncal Alto peat trench (46.2515° S, 71.9438° W). This leaves about 2 cm of cover. The team sampled each visible layer from top to bottom (p. 117, Fig. 4.2b iii). Stratigraphic order and glass composition tie JA12 to 1991. JA11 lies deeper, and the authors infer that 1971 is absent from this trench (Table 4.2, pp. 129–130). They place the mafic first fall north of both sections (pp. 123, 127). Count one complete Phase II package with no internal split. Infer complete local coverage from the buried bed and full inventory. Young roots complicate dating and wind loss before burial remains possible.

[Naranjo & Stern (1998), p. 294, Fig. 3](https://doi.org/10.1007/s004450050193) show a 1991 cap above T9 (1971) at the same bog, 94T-49/59. No independent trench position supports a second reading. Assuming WGS84, JA12 lies 88.48 km from Hudson and 4.55 km from the nearest fitted station, H91-N04. The unresolved [Puerto Ibáñez circles](localities.csv) B02 and B03 lie 2.10 and 2.23 km away.

**Río Ibáñez.** Lachowycz revisited roadcut 94T-45 (p. 117, Fig. 4.2a). Table 4.1 of the supplement, p. 265, gives 40 cm for RI4 at 46.1231° S, 72.5603° W. Its listed basal depth of 12 cm conflicts with that thickness. The roadcut is only 43 m from H91-K17 and shares the H1, H2 and 1991 sequence. Treat RI4 as a likely repeat and retain the earlier [54 cm subdivided column](#recovering-the-southeast-beds) once. The 28 Kratzmann Phase II entries add no widths. Laguna Alta groups HUD110 with stations 3 and 4 without a Phase I thickness.

**Map check.** The southeast axis persists. The 2 cm Single contour reaches
about 459 km. JA12 gives 4 cm against 5.25 cm fitted. Single changes from 5.483 to
**5.455 km³**, including 2.356 beyond the 4.76 cm anchor. Joint changes from 10.259
to **10.083 km³**. Phase II contributes 1.675 and unassigned ash 8.408. The latter
includes 7.994 km³ of extrapolation and cannot be read as a Phase I volume.

Measured whole-section block and outer log errors change from 0.378 and 0.572 to
0.379 and 0.573 for Single and from 0.423 and 0.478 to 0.412 and 0.477 for Joint.
The new sets have 97 and 22 targets. Removing JA12 recovers the previous volumes.
Marking its otherwise intact bed as partial local coverage gives 5.527 and 10.187 km³.
Replacing the entire K17 column with RI4 as 40 cm of Phase II in a partial section
gives 5.357 and 10.169 km³. These tests hold the vent and estimator fixed.

## Northern pits and lake cores · 29 December 2026

The [43 station notes](northern.csv) link **29 soil pits and 14 cores** at Laguna de los Patos (LLP), Laguna Magdalena (LM) and Laguna Serena (LS) to [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). The [phase register](../../inputs/hudson-1991-phases.csv) now reports the span of the four observations at each station along with its preservation evidence. These spans describe unevenness within a pit or tube. The survey uses one estimate per station. It retains the published millimetre rounding and the previous LM04 correction. This review changes no endpoints, phase assignments or section flags.

* **[Land, rows 2–37](../../sources/hudson-1991/terrestrial_measurements.csv).** A continuous layer below cover supplies a plausible local total under the excavation protocol in [Streeter et al. (2024), §2.4 and Fig. 4](https://doi.org/10.3389/feart.2024.1433960). The sharper bases of LLP_G04 and LLP_G06 support this inference independently. Both contacts at LM_W04 are sharp despite possible overland flow at the hollow. LM_W03 has four measurable faces (95–110 mm) but a roughly 40° slope. Its measured bed stays complete within a partial section. Keep the six uncertain or mixed LLP and LM pits (G01, G02 and G05 at LLP, G01–03 at LM) and reworked LS_G04 outside the fit.
* **Older ash.** At LLP_W02 the 40–65 mm span includes roots in the pit and an explicit 10 mm basal contribution on two faces. Removing that contribution from the sum of 204 mm before dividing by four gives 46 mm. Keeping it gives 51 mm. Only this evidence supports the 4.6–5.1 cm interval. The other descriptions of basal ash, including the 1971 lenses at LS_G02 and patches at LS_W03, do not say the older bed entered the 1991 measurement. See the [sample checks](SEARCH.md) and [earlier arithmetic](#southern-field-sheets).
* **[Cores, rows 2–23](../../sources/hudson-1991/lake_core_measurements.csv).** Four readings support recovery where the observer gives no contact description. LM05 has sharp margins. LM06a preserves a more diffuse layer below organic cover on a separate drive from LM06. Neither an empty drive nor a missing water depth supplies an ash bound. LM04 has 172, 164, 170 and 170 mm (169 mm on average). At LLP04 the 42 mm reading differs sharply from 180, 144 and 143 mm. The mean is 127.25 mm and the ledger gives 127 mm. The authors identify no failed side. Retain the four together and check omission of that core. The [LS01 calculation](SEARCH.md) uses separate evidence, since the field sheet has no thickness.

The whole-section and joint fits reproduce 3.2794 and 7.6323 km³ with identical holdout errors. Omitting LLP04 yields 3.2779 and 7.6876 km³. Omitting LM_W03 instead gives 3.2804 and 7.6332 km³. Both remain informative locally. The whole-section model predicts only 7.10 cm at LLP04 against 12.7 cm and 7.09 cm at LM_W03 against a 10.4 cm minimum.

## Southern field sheets

On 29 December 2026 UTC we checked 54 retained sections against [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). The register now gives the number and span of readings at each site with local qualifications. Readings across one pit or drive describe variation across the bed and enter the mean once. No site or measured thickness changed. Four CCL3 meadow beds change from partial to inferred complete. All four remain undifferentiated.

[Streeter et al. (2024), p. 6 §2.4, §§3.2–3.3 and Fig. 5B](https://doi.org/10.3389/feart.2024.1433960) describe selecting locally flat, stable sites with mature vegetation and exposing the substrate. Their southern grass sample is 83 ± 35 mm across 18 pits. From the four faces of each retained grass pit in the [land register](../../sources/hudson-1991/terrestrial_measurements.csv), rows 38–43, 50–55 and 62–68 excluding row 63, the site means give 83.33 mm and sample SD 35.03 mm. This links the measured population to the field protocol. It cannot establish perfect retention at individual pits. At CCL2_G01 the four readings 105, 105, 105 and 110 average 106.25 mm. The survey already uses 10.6 cm despite 114 mm in the mean column.

| CCL3 grass pit | Four faces in mm | Evidence for local coverage |
|---|---|---|
| G01 | 23, 30, 25, 30 | Both contacts visible though diffuse. Include the thin bed in full. |
| G02 | 115, 95, 85, 87 | The crew rejected this disturbed pit. Continue to exclude it. |
| G03 | 48, 35, 30, 32 | Possible periodic flooding. Keep partial. |
| G04 | 30, 32, 20, 25 | Possible surface wash at the meadow margin. Keep partial. |
| G05 | 138, 141, 105, 115 | Cover like G01. Infer whole local bed from the excavation protocol. |
| G06 | 97, 87, 112, 100 | Same cover evidence as G05. Infer whole local bed. |
| G07 | 30, 35, 25, 50 | Four measured faces but no individual contact description. Whole local bed by protocol alone, the weakest inference. |

The other 18 land sites have two readings each beneath shrub cover. Keep the steep CCL2_S06 face partial. The [18 lake drives](../../sources/hudson-1991/lake_core_measurements.csv) have four readings each except CCL1_01 with a single 70 mm extrusion measurement. Water depths give context for retention. They supply no ash thickness. At CCL1_S01–03 the lower sublayer widths and the paired totals permit coarse remainders (rows 44–46 below). The protocol does not distinguish pulses I and II at these sites.

**Sensitivity in km³.** The whole-section and joint fits move from 3.331 and 7.582 to 3.279 and 7.632. Counting only G01 of the four as complete gives 3.313 and 7.860. Omitting the four gives 3.352 and 7.542. Removing all six retained meadow pits together gives 3.411 and 7.603. Their proximity limits their independence. Seek contact notes for G05–07. Searches for Scasso, Hudson and Serret found no additional original station table. The 25 and 35 cm wind scenarios are hypothetical. Chile Chico is already represented in the [regional search](SEARCH.md).

Streeter PDF SHA-256 `bc8d6103a3d1a9c1456d01fc46e0439741fdec5e07225adc0adc183964bf9fc5`.

[Earlier sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-phases.csv) · [Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-fissure-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-fissure-fitting.csv)

## Previous additions

The [Río Ibáñez section](IBANEZ.md) added a 110 cm minimum to the earlier survey. The [Ibáñez register](ibanez-provenance.json) had 138 sections including 41 partial ones.

The [Laguna Magdalena review](#laguna-magdalena-grass-and-shrub-pits) restored two separate coarse ash beds. Those 132 survey sites comprised **100 measurements, five intervals and 27 minima**. Of 137 sections in that edition, 97 were complete and 40 partial. Five of the partial sections are interim reports and stay outside the fit. [Source hashes](magdalena-provenance.json) · [Unfitted sites](archive-magdalena.json) · [Independent searches](SEARCH.md#magdalena-and-santa-cruz)

The [Aysén Fjord core audit](AYSEN.md) added one 1.5–2.5 cm interval for the 1991 marker in AY20. MD07-3117 corroborates the correlation. That edition comprised 130 mapped sites and 152 readings across 135 sections.

The [Anónima bog and lake audit](COCHRANE.md) adds one 1 cm H3 bed in core PC0607B. That 129-site edition counted the corroborating A core and B core only once. The two further lake records remain outside the fit. Earlier comparisons below retain their original targets and methods.

[Phase readings](../../inputs/hudson-1991-phases.csv) · [Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-fitting.csv) · [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/eruptions/hudson-1991/results/expanded-transport-trend.png) · [Signed Phase II audit](README.md)

## What the new survey measures

The first fall went north-northeast. The much larger second fall went southeast. **Two ports are the only numerical constraints here on the first fall.** The 132-position map fits one thickness field across both falls. It cannot separate their volumes. Treat it as a sensitivity study, especially east of Perito Moreno, where vegetation and wind may have strongly modified the observed ash.

Starting from the [123 Phase II observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-phase-ii-reported.csv) at `79ec438b3c7162bbfc79413dcffeb2680d381b04`, add the two ports and three Argentine field areas plus the [LS01 lake estimate](#laguna-serena-ls01-hudson), the [Anónima bog](COCHRANE.md), [AY20](AYSEN.md) and the two [Magdalena pits](#laguna-magdalena-grass-and-shrub-pits), replace one Chilean mean with a range and omit one reworked deposit. The 123-site and 127-site editions remain available for replay.

* The 154 readings have 137 section IDs at 133 positions. Splitting seven columns adds 17 rows. Five interim reports have distinct IDs, four at positions also used by the final reports. The other is a Chile Chico town proxy. The register preserves 147 measurements, six ranges and one ceiling. Whole local beds can have unresolved contributions from the two falls.
* For joint work use `I`, `II-A`, `II-B`, `II-C`, `II-late` in order. Direct counts are 2, 7, 6, 4 and 4. Three additional readings span subsets of II and 18 span all of II. The five `II-in-progress` reports have ambiguous early contributions. Keep them outside the resolved phase design. The strict design also sets aside 105 `undifferentiated_distal` beds. Treating these as totals is an assumption in the [joint fit](../../../docs/methods/joint-phases.md). “Complete” describes the local reading within its stated scope.
* For the expanded map, sum disjoint packages only in the same logged column. A known single fall supplies a minimum on the two-fall target. Even a maximum of 7 mm for I cannot cap I plus II. The [fitting convention](../../../docs/methods/reported-minimum-fitting.md) fits all 27 minima at the reported floor and scores them separately as exceedances. The 105 unresolved deposits enter as 100 measured beds and five ranges with both endpoints. There are no overlapping interim reports or cross-site sums.

## The northern fall and the August chronology

[Naranjo, Moreno & Banks (1993), Boletín 44](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896), printed pp. 11 and 30 ([scan](https://bibliotecadigital.ciren.cl/server/api/core/bitstreams/19af41bd-5eca-4722-9635-959f6b53d06e/content#page=12), PDF pp. 12 and 31), give 5–7 mm at Puerto Chacabuco (PC) and 5 mm at Puerto Aisén or Aysén (PA) during the 16-hour fall of 8–9 August. Preserve 0.5–0.7 and 0.5 cm. The 7 mm account on p. 30 and [Naranjo (1991), first page](https://www.andeangeology.cl/index.php/revista1/article/download/V18n2-a09/2699) describe Chacabuco again. [BGVN 16(7)](https://doi.org/10.5479/si.GVP.BGVN199107-358057) also gives the range.

Named localities use [GeoNames CL and AR](https://download.geonames.org/export/dump/) (CC BY 4.0, checked 23 December 2026). WGS84 offsets from 72.97° W, 45.90° S put populated places 3950166 and 3874997 at 49.6 and 59.3 km, bearings 14° and 21.5°. Their 12.1 km separation agrees approximately with 13 km in the text. The location test substitutes harbour feature 11525670 at 72.83333° W for the settlement.

The [northeast review](fissure.md) now retains the 10 cm layer just beyond 10 km NE at a sector proxy. The photo about 10 km north in Fig. 23 has no thickness of its own. Fig. 24 is contoured. The 25 and 35 cm scenarios depend on different winds. Light fall at Coihaique on 10 August lacks a thickness. [Kratzmann et al. (2010), p. 347](https://doi.org/10.1016/j.jvolgeores.2009.11.021) could no longer examine in situ phase I fallout. The [thesis](https://doi.org/10.23860/diss-2317), ch. 2, describes wind fractionation of the analysed basaltic sample. None supplies another station. Later episodes including fine ash at Bahía Murta on 11 October lack a separable August thickness. Exclude lava, bombs, currents and lahars.

**Time of the interim readings.** Boletín 44, pp. 19–20, gives 3, 2, 2, 1.5 and <1 cm at Villa Cerro Castillo, Puerto Sánchez, Chile Chico, Río Tranquilo and Puerto Guadal. At 10:30 Chilean time on 13 August 1991 (14:30 UTC), event 2 was still in progress. [Kratzmann et al. (2010)](https://doi.org/10.1016/j.jvolgeores.2009.11.021), pp. 339–340, 349, 351 and Fig. 2, associate II-A with event 2. Satellite observations show plume detachment at 15:30 UTC and the event 3 restart at 20:00 UTC. An early II-A contribution is plausible. Event 1 may have contributed and the share of II-A already deposited is uncertain. None measures the final thickness of II-A. Preserve all five partial readings as ambiguous and keep the later station readings in the principal survey.

**Northern leads.** Boletín 44, pp. 12 and 15, describes more than 5 m of dark tephra above ice exposed in crevasses near the head of ventisquero Huemules and east of the fissure. Seek the exact sections and a separation of airborne material from the near-vent deposits. The >2.5 m account at 10 km (pp. 20, 32) also mentions ballistic blocks. Neither supplies a located primary thickness.

For 12–15 August, the five 13 August reports as of 10:30 local time (Boletín 44, pp. 19–20) precede the [Table 2 totals](../../sources/hudson-1991/Naranjo-T2.csv), p. 22. The [crosswalk](../../sources/hudson-1991/related-reports.csv) links each to the selected later observation. Preserve the Puerto Guadal ceiling of 1 cm only at that time. Puerto Sánchez has 2 cm early and 1 cm later, consistent with different positions or loss. Nine of ten Table 2 localities supply mapped readings. Use the field point B06 at 9 cm east of Chile Chico once, testing the town account of 12 cm separately. Keep both Puerto Ibáñez circles with one shared 1.5 cm label unresolved. Seven other [Banks and Iven circles](figures/README.md) have unique labels.

## Recovering the southeast beds

[Kratzmann et al. §4 and Fig. 10](https://doi.org/10.1016/j.jvolgeores.2009.11.021), pp. 347–348, and the [2009 thesis](https://doi.org/10.23860/diss-2317), pp. 141–143 and Fig. 3.10 on p. 169, describe interbedded fine ash and lapilli. Appendix A and Table 1.S1 resolve field identities but supply no internal contact heights. See the [71-location review](localities.csv), [numbered diagrams, keys and eight close-ups](figures/README.md#kratzmann-sections), [column coordinates](../../sources/hudson-1991/Kratzmann-F10.csv) and [total checks](log-check.csv). No isopach was sampled.

Read solid correlated contacts in order A/B, B/C, C/late. The table gives native pixel y downward. A dash keeps that boundary unresolved. L27 remains one package. On L28 and L29 preserve C with later beds, on L33 preserve B through late. The authors locate the C maximum at L29, where the C/D tie is dashed. Keep D with overlying material everywhere because the upper correlation is uncertain and erosion possible. Stars are clast measurements. The packages need not each represent one plume.

| Log | Fig. 10 y | Fig. 3.10 y | Disjoint packages from base, cm |
|---|---|---|---|
| L27 | – / – / – | – / – / – | 22.5 |
| L28 | 956.5 / 887.5 / – | 1685 / 1602.5 / – | 20 + 5 + 22.5 |
| L29 | 942.5 / 882.5 / – | 1669 / 1598 / – | 21 + 4.5 + 28.5 |
| L30 | 1037.5 / 819 / 623.5 | 1781.5 / 1522.5 / 1293 | 14 + 16 + 15 + 26 |
| L31 | 932.5 / 643.5 / 542.5 | 1659.5 / 1319 / 1199 | 22 + 21.5 + 7.5 + 33 |
| L17 | 1108.5 / 863.5 / 768.5 | 1868.5 / 1578 / 1467 | 8.5 + 18.5 + 7 + 20 |
| L32 | 1095.5 / 925.5 / 873.5 | 1855 / 1653 / 1591.5 | 9.5 + 13 + 3.5 + 14 |
| L33 | 1105.5 / – / – | 1867 / – / – | 9 + 24.5 |

In Fig. 10 the scale runs from y 1226 to 149 over 80 cm. Round each cumulative height to the nearest 0.5 cm before differencing. A two-pixel pick shift is 0.15 cm per edge. The clockwise-oriented thesis figure has 80 cm over 1273 pixels and its own base for each log. The largest difference in unrounded contact height is 0.14 cm. This is one reader checking two printings of the same diagram. All eight totals survive exactly.

## Chilean field corrections and cores

Revisited the 73 pits and 40 lake drives in [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), including the [original notes and GPS fixes](../../sources/hudson-1991/terrestrial_measurements.csv), with [Streeter et al. (2024), §§2–4](https://doi.org/10.3389/feart.2024.1433960). Count the header as row 1.

* **LLP_W02, row 9.** Sides 1 and 4 explicitly include 10 mm of fine grey basal ash each. The four sides (65, 44, 55, 40 mm) average 51 mm including that ash and 46 mm without it. Use 4.6–5.1 cm. The association with CH1971 at W01, W04 and W05 makes the older age plausible but leaves the W02 contact undated. Presence of a basal layer alone, as at LM_G04, cannot establish that it was included in a reported thickness.
* **LS_G04, row 29.** The observer identified reworking in a hollow between outcrops. Drop the 5.1 cm mean. There is no separable primary thickness or reliable direction of bias.
* **CCL1_S01–03, rows 44–46.** Paired faces give 45/42, 20/15 and 40/35 mm of fine basal material within 105/97, 35/35 and 77/80 mm. The coarse remainders are 60/55, 15/20 and 37/45 mm. Retain each package once. These textures alone cannot identify I or particular II units. Keep the [earlier arithmetic corrections](README.md) at CCL2_G01 and LM04 (10.6 and 16.9 cm).

Before the [Magdalena review](#laguna-magdalena-grass-and-shrub-pits), this left 63 land positions and 33 [drives](../../sources/hudson-1991/lake_core_measurements.csv) from January 2020. Preservation, focusing and organic inclusions vary. Retain the prior exclusions of four drives without a bed, two mixed and one still lacking a thickness constraint. LS06 mass alone lacks the density needed here. [Fagel et al. (2021), §3.1 and Figs. 2–4](https://doi.org/10.1016/j.quascirev.2021.107134) place [Jeinimeni E1](../../sources/hudson-1991/Fagel-E1.csv) at 4.5–5.0 cm down LJe14B, a 0.5 cm bed. E2 belongs to 1971. Keep the eruption-level assignments unresolved even where II is the likely dominant source.

### Whole local beds checked on 24 December 2026

**59 former unknowns now have whole-section evidence.** At that review, 100 undifferentiated records still lack a pulse assignment. Contact evidence answers a different question from identifying the contributors to a bed.

* **31 lake columns.** [Streeter et al., §§2.3–2.4 and 3.2, Figs. 4C and 4H](https://doi.org/10.3389/feart.2024.1433960) describe recoring where the underlying contact was invisible, typically recovering 5–15 cm of substrate. The coherent bed lies 0.5–2 cm beneath the sediment surface. Four radial readings measure one layer. The [drive log](../../sources/hudson-1991/lake_core_measurements.csv) supports this interpretation at LS02–04, LS05a, LLP01–02, LLP03a, LLP04–06, LM03–05 and six each at CCL1, CCL2 and CCL3. For blank notes the inference rests on the published recovery protocol and recorded readings. CCL1_01 has a single extruded measurement between dense clay and organic cover. LM06a was initially judged partial because of diffuse contacts. The repeat-core review below supersedes that decision. Keep mixed LM01a and LM02 excluded.
* **Seven land sections.** In the [pit notes](../../sources/hudson-1991/terrestrial_measurements.csv), LLP_G04 and LLP_G06 have distinct beds under vegetation with sharp bases. At LLP_W01 organic material covers the ash and soil separates it from older tephra. LM_W04 has sharp upper and lower contacts, although overland transport remains a concern. LS_G01–03 have a distinct layer in grass and moss above a separate fine layer, lenses or flecks attributed tentatively to 1971. These readings refer to the local layer. The contact assessment cannot rule out focusing or secondary contributions.
* **One Jeinimeni core.** The [E1 interval](../../sources/hudson-1991/Fagel-E1.csv) is bounded in the LJe14B log. Use its 4.5–5.0 cm contacts once. The 7.4–7.9 cm E2 bed is older. The [Spanish account of H2](https://revista.geologica.org.ar/raga/article/download/1809/1789) also concerns a different eruption.

* **Twelve pasture pits.** The [original field notes](../../sources/hudson-1991/terrestrial_measurements.csv) at CCL1_G01 and CCL2_G01 extend explicitly to G01–G06 in their respective blocks. In both pastures the 1991 bed is even under a dense grass root mat, with a diffuse top. The sharp bases are on brown fibres (CCL1) and grey clay (CCL2). A diffuse upper contact adds uncertainty without demonstrating truncation. Keep the earlier arithmetic correction at CCL2_G01.
* **Eight more Laguna Serena pits.** [Streeter et al. §2.4 and Fig. 4E](https://doi.org/10.3389/feart.2024.1433960) describe selection of stable surfaces and excavation through the bed into substrate. LS_W01–06 each have four face readings, cover by litter, grasses or forbs, and a separate observation on deeper 1971 ash. W01, W02 and W04 lack that older bed. It occurs in patches at W03 and W05 (5–15 and 5–10 mm) and continuously at W06 (7–10 mm). W03's fine basal sample concerns material taken for analysis. W02 and the similar W04 have a slope caveat. At grassy LS_G05 and LS_G06 an almost continuous older layer (8–10 and 8–18 mm) lies below. Exclude the older ash throughout. Keep the reworked LS_G04 out. These decisions describe the surviving full local bed and do not establish which pulses supplied it.

The 41 further [coverage judgments](README.md#local-section-coverage) comprise 36 land logs, LM06a, SD2–4 and PM. Recheck substrate and cover before further assignments. `python -m benchmarks.phase_sources --verify-companions` replays the changes. No phases, positions, endpoints or survey measurements changed.

### Southern shrub sections and the Magdalena repeat core

The 26 December 2026 review changes **18 section flags** from partial to complete. These are inferences about the local bed. No new pulse assignments, sites or thickness changes follow.

[Streeter et al. (2024), §§2.4, 3.2–3.3 and Figs. 4I–J, 5B](https://doi.org/10.3389/feart.2024.1433960) distinguish exposed ash **between** shrubs from the stable sites the crew measured. They avoided the exposed patches, selected surfaces with signs of stability and excavated through the bed to the substrate. Dry sediment often prevented cutting a turf block. The two readings on the exposed face measure the layer at two points. They do not represent separate pulses. The 18 site means in [Lawson et al., terrestrial register](../../sources/hudson-1991/terrestrial_measurements.csv) reproduce the published southern shrub sample (88.44 mm, sample SD 26.80 mm, reported as 88 ± 27 mm). This checks the population to which that protocol applies.

| Register rows and sites | Local evidence and decision |
|---|---|
| 44–49, CCL1_S01–06, 12 January 2020 | Grass, moss and stabilising crust amid exposed patches. S01–03 include both fine basal and coarse upper layers in the two face readings. S04 records a single coarse bed and S05–06 explicitly match it. Retain all six as whole local beds. |
| 56–61, CCL2_S01–06, 13 January | The group note extends the shrub, grass and moss setting and face protocol to all six sites. S01 lies beneath a shrub on a gentle slope, S02–03 refer to the same conditions, S04 lies under a taller shrub and S05 beside shorter ones. Infer complete at S01–05. Keep S06 partial. Its 40° slope departs from the selection protocol and its 130 and 95 mm readings give the largest face difference in the group. Loss or trapping on that slope is unresolved. |
| 69–74, CCL3_S01–06, 14 January | The note explicitly covers all six faces, generally in moss. S01 records soil, litter and grass at the surface at the base of a shrub. There is no report of an exposed ash surface at that face. Infer whole local beds under the group protocol. Keep the meadow separate. The diffuse G01, disturbance at G02 and possible flooding or wash at G03–04 preclude transferring the shrub decision. |

At [Laguna Magdalena, rows 22–23](../../sources/hudson-1991/lake_core_measurements.csv), LM06 yielded no layer. In the adjacent LM06a drive, the crew saw a layer beneath thick reddish organic cover and described its contacts as diffuse. [Sections 2.3 and 3.2](https://doi.org/10.3389/feart.2024.1433960) specify repeat coring when the basal contact was invisible and four readings around the tube. The 98, 85, 75 and 104 mm readings average 90.5 mm, rounded to 91 mm in the log. Both boundaries were discernible even though their exact placement was uncertain. Retain one complete local bed at LM06a alone.

These decisions leave room for transport, compaction and some post-depositional loss. The field team could not consistently correlate the internal texture changes across sites. No bed is split or assigned to a specific August fall.

The [Boletín 44 scan](https://bibliotecadigital.ciren.cl/server/api/core/bitstreams/19af41bd-5eca-4722-9635-959f6b53d06e/content) and the earlier northern and southern ledgers remain the basis for the August chronology. Searches for Hudson 1991, Santa Cruz, espesor de cenizas, Scasso, distal fallout and Patagonian lake cores recovered the [St Andrews measurements](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) used here. Publisher and repository checks did not recover the missing [Scasso et al. station key](https://doi.org/10.1007/BF00304107) or a new station-specific marine thickness.

## Three Argentine field areas

[Saba & de Lamo (1994), Mastozoología Neotropical 1, 113–122](https://mn.sarem.org.ar/article/dynamic-responses-of-mammals-to-the-eruption-of-volcan-hudson/), [pp. 114–116 and Fig. 1](https://mn.sarem.org.ar/wp-content/uploads/SAREM-SBMz_MastNeotrop_1-2_03_Saba.pdf#page=3), describe four 50 × 2 m wildlife strips per area. The authors report local ash deposition and a distinct intermound layer. Use one preserved reading per area. They visited on 10–13 December 1991, 25–28 February 1993 and 29 November–3 December 1993. The text gives no specific date for each depth. Mound trapping, deflation or later infill could bias either endpoint relative to fresh fall. The ranges describe local variation, with no guarantee that initial thickness lies inside them. Test omission below.

| Site | Field constraint | Position and alternatives |
|---|---|---|
| SD2 | Jeinimeni alluvial plain, 19 cm on mounds and 27 cm between them. This is much thicker than the nearby 8–9 cm reports. | Use the crossing between Chile Chico and Los Antiguos, Paso Río Jeinemeini, 46°33′ S 71°40′ W in the [8 August 1997 bilateral register, PDF p. 5](https://www.pasosfronterizos.gov.cl/media/2018/04/acuerdo-complementarioentre-el-gobierno-de-arg-coordinaci%C3%B3n-de-cierre-y-apertura-d-epasos-fronterizos.pdf#page=5). Compare river mouth 3853518. |
| SD3 | East-facing slope in a glacial valley. The layer between mounds is 3 cm. The 8 cm describes mound height. | Follow the stated 54 km south from Perito Moreno (3841475) toward Estancia La Vizcaína (3847162, 59.4 km away at 181.2°). This places the site north of the ranch at 47.076143° S, 70.940815° W. Reject the eastern namesake 3847163. Test the ranch and a road approach. |
| SD4 | Estancia La Frisia, 4 cm between mounds and 11 cm on them. The contrast reverses relative to SD2. | Ranch 3851171 is about 72 km straight from Bajo Caracoles (3865028), compared with 80 km in the text. Test 80 km at 69.39° from town. The ranch extends support to 268 km from Hudson. |

Fig. 1 checks relative locations. All three coordinates approximate field areas. For the SD3 road alternative use the RN40 locality 44.4 km south of town at 46.91256° S, 70.72208° W in [Breitman et al. (2014), appendix](https://sedici.unlp.edu.ar/bitstream/handle/10915/57408/Documento_completo__.pdf?sequence=1#page=27), then 9.6 km toward the ranch (46.982991° S, 70.795043° W). The Saba PDF SHA-256 is `3f73314e57ec70a26173c179710641d4ae7f370eb73bde958cf6fea04c43e75a`. Only observations and citations are reproduced.

Control site 1 on a plateau 20 km from Río Mayo had no evidence of ash and no detection threshold. Trap areas A and B near Los Antiguos lack individual thicknesses. [Pearson (1994), pp. 104–105](https://mn.sarem.org.ar/wp-content/uploads/SAREM-SBMz_MastNeotrop_1-2_02_Pearson.pdf#page=2) describes redistribution. The regional 5–15 cm cannot be assigned separately to the stations west of Perito Moreno or at La Aurora.

## Search limits on 23 December 2026

Reopened the [299-record ledger](localities.csv), [prior searches](SEARCH.md), [source inventory](../../sources/hudson-1991/README.md) and [Argentine decisions](argentina/README.md). Followed Hudson, Cerro Hudson, CH1991, Aisén/Aysén, Chile Chico, Los Antiguos, Jeinimeni, Tres Cerros and Santa Cruz with *espesor de cenizas*, *caída*, *agosto 1991*, *estancias*, field sections, mammals, plume, lake cores, marine sediments and boreholes. The first-fall evidence comes from Spanish-language reports. The additional southeast readings come from field ecology.

The [original Scasso paper](scasso.md) became available after this earlier search. Publisher and repository previews and the paper collection did not yield a full readable station key. [Scasso & Carey (2005), p. 6](https://lajsba.sedimentologia.org.ar/lajsba/article/download/73/12-1) support nine layers totalling 8 cm at Los Antiguos. Follow-up leads through Arias, Bitschene & Mendía, Oliva & Clifton (1993) and Serret (1992) yielded no further recoverable station-depth pairs. Regional maxima, Craig B.2 farm estimates without unique coordinates, roof loads, shelters and drifts cannot substitute for open-field thicknesses. The [2020 transect, p. 12](https://presentations.copernicus.org/EGU21/EGU21-209_presentation.pdf#page=12) gives one shared 22–60 mm span for S01, S07 and S11. Test that envelope only as a sensitivity. Keep the 3–4 cm Perito Moreno town range undivided.

The Atlantic coastal endpoints still lack site-specific depths. Searches for the Falklands, offshore Atlantic, ODP/IODP and Antarctic records yielded no securely correlated August 1991 bed with a local thickness. Older Hudson markers, atmospheric detections and chemistry alone cannot supply one. No marine hole or drill position entered this edition.

## Map and prediction checks for the earlier 127-site edition

[Rebuild the expanded field](../../README.md) and replay `python -m benchmarks.phase_sources --verify-companions`. The [registry](../../datasets.json) records the expanded input and map digests. Use the registered slug to reproduce the signed field. Both Angular Reach models were rerun with accelerated numerics, standard splits and no parameter tuning. All five signed gap-thinning holdout rows reproduced. The 123-entry signed site index also reproduced exactly. Review covered the overview, near-vent sheet, two catchments, 17 detail sheets and both model maps at all three scales.

Whole-Earth integrals in km³ of bulk ash follow. Q25 and Q75 integrate pointwise surfaces. Neither method supplies a joint volume interval. The last three columns compare the preferred thickness–area extrapolations for each survey.

| Survey and model | Q25 | Median | Q75 | Exponential | Power | Weibull |
|---|---:|---:|---:|---:|---:|---:|
| Signed II, gap thinning | 1.832 | 3.758 | 9.151 | 3.174 | 4.498 | 4.498 |
| Signed II, transport trend | 1.972 | 4.129 | 10.25 | 3.548 | 4.928 | 4.928 |
| Both falls, gap thinning | 3.006 | 5.456 | 12.48 | 3.581 | 6.383 | 6.383 |
| Both falls, transport trend | 3.052 | 5.553 | 12.69 | 3.670 | 6.644 | 6.644 |

Transport trend uses the site-bracket screen for II and the survey-majority screen for both falls. Applying only the site brackets to both falls gives 4.753, 14.231 and 14.231 km³. The latter two extrapolations diverge on the infinite plane and the Weibull scale is unidentified. Equal values do not establish independent agreement.

For transport trend the area above 1 cm increases from about 32,720 to 68,401 km². In the expanded map 73.5% of the integral falls outside the station convex hull, 37.6% inside 35.8 km and 32.6% beyond 268 km. These overlap. The signed equivalents are 87.8%, 56.6% and 18.4%, with an outer limit of 175.3 km. Adding the two northern points narrows the largest angular gap from 302.1° to 204.9° clockwise from 169.1°. Its share declines from 46.4% to 12.6% for transport trend and from 44.5% to 11.6% for gap thinning. About 1.49 km³ of the expanded transport field is below 1 cm beyond the survey. The change in volume cannot be assigned to Phase I.

| Transport trend holdout | Measured beds | Log loss | 95% coverage | Minimum exceedance loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Signed geographic | 122 | 0.842 | 91.9% | — | 3.184 (1) |
| Expanded geographic | 96 | 0.697 | 94.9% | 1.753 (27) | 3.527 (4) |
| Signed outer | 30 | 0.721 | 90.0% | — | 2.783 (1) |
| Expanded outer | 24 | 0.809 | 95.8% | 1.482 (5) | 3.963 (3) |
| Expanded quadrants | 96 | 3.295 | 100% | 1.785 (27) | 4.862 (4) |

Each populated fold has equal weight. Lower loss is better. Measured log thickness, minimum exceedance and interval probability are separate outcomes. Geographic loss falls while outer loss rises, with different cases, targets and splits. Geographic fold 1 covers only 16 of 19 measurements. Signed II has no eligible quadrant split. In the expanded quadrant test the southeast predictions train on just two northern minima. Their broad intervals cover all 96 measurements at 95% and none at 50%. Gap thinning gives geographic loss 0.858 → 0.722 and outer loss 0.725 → 0.808 on the same respective editions. Expanded geographic minimum and interval losses are 1.770 and 3.495.

### Geological limits of the transport map

Both expanded maps resolve five nested displayed loops with no inward turns of 20° or outward turns of 90° at the 2% chord scale. The northern sites lie beyond the 2 cm line. Median values of 0.67 and 0.42 cm at PC and PA miss the latter minimum. Neither map resolves a distinct northern lobe. The 2 cm line encloses 122 of 127 positions and reaches 295 km at 123°. The 4 cm line reaches 164 km, short of La Frisia (2.38 cm modelled against 4–11 cm). SD3 agrees at 3.06 cm and Perito Moreno at 3.62 cm falls inside its interval.

The 8 cm loop reaches 85.5 km and misses 28 of 41 thicker measured beds and three of 12 minima. It includes 27 thinner measurements. Predictions of 9.16 cm at LLP_W02 and 4.93 cm on the Jeinimeni plain miss the ranges in opposite directions. Lake Jeinimeni E1 gives just 0.5 cm against 2.53 cm modelled. The 16 and 32 cm loops extend 59 and 43 km along the southeast axis. The model smooths the proximal maximum to 38 cm at L31 against 84 cm recorded. No station fixes the peak under the caldera ice or a possible secondary maximum near 500 km.

### Which observations control the result?

The following local diagnostics refit transport trend without changing the published choices or tuning to withheld data. For each alternative integrate the median with two scrambled Sobol sets of 2,048 points (seeds 81173 and 31991), uniform azimuth and uniform log(1 + radius / 50 km) over the same equal-area Earth domain with the radial Jacobian. This quick screen gives 5.55 km³ on the retained survey. Use the full integrals above for the reported maps. Reach is the last sampled kilometre at or above 1 cm on a fixed ray to 700 km.

| Evidence varied | Approximate median integrals, km³, in stated order |
|---|---|
| Omit PC, PA or both | 14.96, 8.53, 7.08 |
| PC at 7 mm or at the harbour | 5.76, 5.56 |
| Omit SD2, SD3 or SD4 | 5.55, 5.63, 4.33 |
| Omit SD3 and SD4 or all three areas | 4.19, 4.15 |
| Intermounds only at SD2 and SD4, or 4 cm minimum at SD4 alone | 5.13, 5.11 |
| SD2 river mouth, SD3 road, SD3 ranch, SD4 at 80 km | 5.55, 5.41, 5.62, 5.65 |
| Omit the 2020 Chilean campaign, omit just its cores or treat all 95 readings as minima | 4.49, 5.46, 5.53 |
| Omit LLP_W02, restore its 5.1 cm mean or restore both historical pit readings | 5.55, 5.54, 5.56 |
| Omit L31, Jeinimeni E1, Los Antiguos or Perito Moreno | 5.49, 5.31, 5.57, 5.61 |
| Puerto Sánchez at 2 cm, Chile Chico at 12 cm or shared Argentine span at all three stops | 5.54, 5.50, 5.64 |

With all retained sites, reach toward PC (14°), Perito Moreno (116.69°), La Frisia (124°) and the valley (131°) is 44, 379, 394 and 385 km. Without SD4 it falls to 42, 279, 288 and 280 km. Without PC the 116.69° and 124° rays reach the search limit. The strong cross-directional response to losing one port cautions against assigning the long southeast tail to either fall. The most useful additional evidence would be more measured northern sites, the strip coordinates and the original Scasso distal station logs.

## Laguna Serena LS01, Hudson

The [Lawson et al. field register](https://research-portal.st-andrews.ac.uk/p/file/document/300147972/lake_core_measurements.csv) ([dataset](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), row 2) reports no field thickness for LS01 on 7 January 2020. A sample was taken and the observer mentions possible recovery from a photograph. [Streeter's 2023 LS01 registration](https://doi.org/10.58052/IERTS0001) has the identical name, date and GPS fix (46.24360° S, 72.092686° W). The listed 55 mm maximum sample depth supports an **inferred 5.5 cm** ash thickness when checked against [Streeter et al. (2024), §§2.3, 3.3, Table 2 and Fig. 5A](https://doi.org/10.3389/feart.2024.1433960).

* The registry describes a 30 cm Universal Corer. At all seven controls with a numerical thickness in Table 2, the registered sample span matches the ash bed in mm. In order, IGSNs [IERTS0003](https://doi.org/10.58052/IERTS0003) through [IERTS0009](https://doi.org/10.58052/IERTS0009) are LLP06 74, LM01a 96, LM02 85, LM03 121, CCL1_01 80 − 10 = 70, CCL2_03 141 and CCL3_06 74. The field notes at CCL1_01 describe ~1 cm cover. Only that control has an explicit upper depth. The others report the bed thickness in the maximum-depth field. LM01a and LM02 remain excluded for mixing.
* In the [published plot](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g005.webp), green circles in panel A are individual lake thicknesses. The 936 × 1925 raster gives (x, y) ≈ (706.5, 543) from the upper left for the unaccounted-for Laguna Serena circle between y = 561 (50 mm) and 469 (75 mm), or ~54.9 mm. LS02 49, LS03 73, LS04 86 and LS05a 68 mm give 69.0 ± 15.34 mm. Including 55 mm yields 66.2 ± 14.69 mm, matching the published 66 ± 15 mm. Across the northern lake cores it restores n = 17, median 86 mm and range 43–168 mm using the source means. This checks the attribution, independently of catalog exclusions or arithmetic corrections.
* [LS06](https://doi.org/10.58052/IERTS0002), 6.7 m away, explicitly lacks a thickness in both the registration and Table 2. LS05 has no bed. The nearest included drive LS04 is 20.8 m from LS01. Keep the LS01 fix and a single undifferentiated bed. Infer complete local coverage from the protocol requiring a visible basal contact and collection between the visual boundaries. Section 3.2 reports 0.5–2 cm of cover and the coring protocol typically recovers 5–15 cm of substrate. No individual LS01 contact log or pulse split is available.


The [revised archive register](archive-serena.json) removes LS01 from the occurrence-only list. The [previous survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-two-falls-reported.csv) permits an omission check.

### Effect of LS01

The old and new surveys differ by this reading alone. Regional-flanks median volume increases from 5.3109 to 5.3165 km³. Geographic log loss for measured beds moves from 0.721 to 0.719. Outer coverage is 23/24 in both editions. The modeled 9.10 cm at LS01 exceeds the inferred 5.5 cm. This agreement in catalogue-scale metrics provides no independent validation of the local estimate.

### Laguna Magdalena woodland edge

[Lawson et al. (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [terrestrial measurements](../../sources/hudson-1991/terrestrial_measurements.csv), row 22, record LM_W03 on a roughly 40° slope at the woodland edge on 10 January 2020. As at CCL2_S06, this departs from the locally flat sampling criterion in [Streeter et al. (2024), §2.4](https://doi.org/10.3389/feart.2024.1433960). The note does not document bounding contacts or a stable patch here. The sharp contacts at LM_W04 apply only to that pit. Downgrade section coverage at LM_W03 to partial because retention is uncertain. No erosion rate or thickness adjustment is implied. Preserve the measured mean of 105, 95, 110 and 105 mm, rounded to 10.4 cm. The two August falls remain unresolved.

## Laguna Magdalena grass and shrub pits

On 10 January 2020 the crew measured six pits in this group. The [original locality ledger](localities.csv) rejected LM_G05 and LM_G06 because soil was present. A second reading of [Lawson et al. (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [terrestrial register rows 18–19](../../sources/hudson-1991/terrestrial_measurements.csv), distinguishes the **discrete coarse tephra layer** from the indistinct material at other mixed sites. Keep these two readings as qualified proxies for local fallout. No separate soil thickness is available to subtract.

| Section | Longitude, latitude | Four faces in mm | Pit mean and accepted thickness |
|---|---|---|---|
| H91-T-LM_G05 | −72.08992, −46.23738 | 50, 48, 24, 31 | 153/4 = 38.25 mm → 38 mm → **3.8 cm** |
| H91-T-LM_G06 | −72.08992, −46.23755 | 44, 48, 43, 57 | 192/4 = 48 mm → **4.8 cm** |

* **Field evidence.** G05 is in short grass. The note compares its grass to LM01, then explicitly describes a thick, distinct coarse tephra layer mixed with soil. G06 is shrubby with some grass and the observer compares its tephra directly to G05. [Streeter et al. (2024), §§2.4, 3.2, 3.5 and 4.1](https://doi.org/10.3389/feart.2024.1433960) selected stable ground, excavated through the layer into substrate and found a single discrete CH1991 bed. Each pit was about 20 × 20 cm. The protocol used four readings when a coherent root mat and soil held the faces together, two where loose sediment prevented this. Infer complete local coverage at both pits from the four faces and excavation through the bed. The register marks both pits unsampled. No photograph of their individual contacts was located. Fig. 4D–E illustrates the method.
* **Redistribution and attribution.** Section 4.1 reports strong winds from 16 August 1991. The authors infer partial reworking of many deposits over weeks to months, with no terrestrial structures diagnostic of prolonged remobilisation. In §3.5 the 367 glass shards from 20 locations overlap phase II, a survey-wide check that cannot identify individual pulses at these two unsampled pits. Neither record describes a drift, exposed residual patch, steep slope, missing contact or older basal unit. Thickness can still be inflated by soil or trapping, or reduced by deflation or compaction. G05 varies twofold across the pit. These effects preclude assigning a direction of bias. Use the published rounded means once each without density correction. Retain unknown phase attribution and undifferentiated distal scope. No internal pulse split or overlap with 1971 is documented.
* **Identity check.** Preserve the original GPS entries, assuming WGS84. The sites lie 77.73 and 77.74 km from the vent, on bearings 119.16° and 119.17°. The southern pair of white land symbols at Magdalena in [Fig. 3, left](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g003.webp) are aligned north–south about 7 pixels apart on a 250 m bar of about 98 pixels. Their separation agrees with 18.9 m on WGS84. This checks the relative geometry only. The printed ticks displace the terrestrial cluster by tens of metres. Keep the surveyed coordinates. G04, the nearest previously admitted pit, lies 45.5 and 61.8 m away respectively. Separate numbered pits with separate readings count once each even within a cluster, as with CCL2_S01 and S03 at 1.9 m separation. Four faces at one pit are replicates. Neither the proximity nor the similar 4.3 cm G04 reading supplies independent regional coverage.
* **Survey cross-check.** In [Fig. 5A](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g005.webp) the purple Magdalena group spans about 38–61 mm. The six register means (47, 45, 61, 43, 38, 48 mm) give 47.0 ± 7.72 mm (sample SD), consistent with the plotted mean and whiskers. The plot checks the group, with overlapping symbols and no per-pit labels. Use the table for row identity and thickness. The pooled northern sample sizes in §3.3 do not identify omitted pits.
* **Remaining exclusions.** The notes on LLP_G01, G02 and G05 and LM_G01–03 describe mixing or indistinct beds without the positive evidence for a discrete coarse layer at LM_G05. The G03 laboratory sample identifies grains without separating the mixed host thickness. Keep CCL3_G02 discarded and LS_G04 excluded for recorded reworking. The anomalously low densities and organic content at LM01a and LM02 remain [separate concerns](README.md#preservation-in-january-2020). Of 73 land records, 65 now supply measurements or intervals. The [archive](archive-magdalena.json) removes the two restored records from the 78 Serena probes and adds the two [Cochrane leads](COCHRANE.md) and [Bosques Petrificados](SEARCH.md#magdalena-and-santa-cruz), giving 79 unfitted sites. The prior [130-site edition](aysen-provenance.json) omits just these two pits from the principal survey.

The earlier 130-to-132-site survey update gave 3.17136 km³, previously 3.17184. See the [current survey](../../../eruptions/hudson-1991/README.md) for revised results. Geographic-block measured log loss rises from 0.572 to 0.589 while outer loss falls from 1.027 to 1.019. Outer 95% coverage stays at 19 of 25 measurements. Both pits map near 6.93 cm. Soil admixture and stripping may affect both readings together. In exploratory SPS refits at 1,440 angles and 385 radial samples, the bulk estimate is 3.1711 km³ with both, 3.1716 without either, 3.1530 without G05 and 3.1539 without G06.
