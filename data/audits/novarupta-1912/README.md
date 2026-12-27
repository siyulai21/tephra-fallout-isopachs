# Novarupta · What do the 1912 sections measure?

**Current survey.** The [four SWAN soil pits](SWAN.md) bring the reconstruction to 83 locations. The [phase register](../../inputs/novarupta-1912-phases.csv) has 167 readings at 108 sections. The original survey and subsequent extensions follow.

## Local section coverage

**novarupta-1912** · Of the previously undecided sections, 19 were judged complete and 8 partial. Treat field totals and buried ash intervals as local deposits. At Hidden Harbor the end of FGH may be the only sampled part. Allow for incomplete exposure at the two P localities and DR14 and uncertain recovered margins in the composite or mixed marine sections 646K1, 647K2, 649K2 and 657K1.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

[Reconstruction](../../../eruptions/novarupta-1912/README.md) · [Source register](../../sources/novarupta-1912/README.md) · [Station decisions](localities.csv) · [Log cards](PLATE.md) · [Sensitivity and prediction](RESULTS.md)

**Publish provisionally.** We recovered 72 distinct working locations for cumulative primary fallout from the three explosive episodes of 6–8 June 1912 and their delayed settling. The 60 measurements, three ranges and nine preserved minima are thicknesses in different states of preservation. They mix fresh estimates, old soil horizons and submarine beds. No common correction for compaction or losses is supported. Ignimbrite, surges, collapse mud and redeposition are outside the target.

**Field revision.** The [79-site survey](../../inputs/novarupta-1912-expanded-reported.csv) adds two Kodiak soil profiles, the [Isthmus spruce exposure](ISTHMUS.md) and four Shuyak marsh sections. At Lower Mageik Creek the flow cut into B2. Retain ≥341 cm and fit the stated minimum in the [revised input](../../inputs/novarupta-1912-expanded-fitting.csv). The 72-site edition, cards and original locality ledger above describe the earlier fit.

The [phase register](../../inputs/novarupta-1912-phases.csv) covers 104 sections, including 25 outside the revised survey. The [bed assignments and near-vent station checks](LAYERS.md#phase-register-for-episodes-iiii) explain which components overlap survey totals.

## Counting the evidence

This table describes the original 72 positions. The [revision](LAYERS.md#island-survey-and-prediction-checks) adds three measurements and three ranges and reclassifies one original measurement as a minimum.

| Source | Ledger entries | In fit | Rule |
|---|---:|---:|---|
| USGS figure 20 | 9 | 9 | Sum disjoint beds at a single exposure. Use Table 3a for S9. |
| 1992 Table 3a | 30 | 13 | Two profiles already represented. Fifteen readings confined to E or H. |
| Other sections and reports | 18 | 17 | Do not double the bay head near S8. |
| USDA series with explicit contacts | 17 | 16 | Keep one floodplain accumulation out. |
| Shelikof and adjacent shelf | 22 | 12 | Reconcile 25 intervals, including three additional intervals in the same cores. |
| Brown Bear | 8 | 5 | Hold a possible concentration and two possible mixtures. |

[Reported observations](../../replay/novarupta-1912-airfall-reported.csv) retain original event types. [Fitting observations](../../replay/novarupta-1912-airfall-fitting.csv) apply the [minimum convention](../../../docs/methods/reported-minimum-fitting.md) once per accepted minimum. A ledger `>` represents a minimum, including interpreted ≥ endpoints. The [archive probes](archive-sites.json) cover 14 additional uncertain records. They supply no training thickness. Retain 507G1 and 542S1 at archive coordinates for screening only.

### What can be added?

**Adopt the preserved sums.** The [three column sums](episodes.csv) are deposits grouped by settling sequence. A+B, C+D+E and F+G+H need not come from only one eruptive episode each. [PP1791 pp. 87–88](https://www.arlis.org/docs/vol1/D/795250655.pdf#page=103) reports late settling of Episode I glass in later units. This matters for assigning erupted mass by phase. It leaves the sum of the measured airfall beds unchanged. PP24, PP25 and PP45 constrain only surviving portions above nonfall deposits. Keep them as minima. At K-192 the sample splits of 6, 6 and 7 cm partition a known 19 cm section. Use the section once.

**Keep isolated layers in the phase register only.** The Table 3a E and H entries identify selected horizons for glass analysis. No accompanying end of exposure, loss thickness or complete surveyed package is established by the table. These are valuable lower constraints in a model of the appropriate components. They have a different sampling process from a surviving section logged to both ends. S76H is 5 cm in the same rounded polar position as S7 whose H scales to 5.02. **Keep separate section IDs.** In the [1992 scan](https://zenodo.org/records/1232468) Table 2 p. 654 lists separate series for 7 (K-1000 through K-1017) and 76 (K-1062 through K-1087), including different basal A and G samples. Table 3a p. 656 assigns H sample K-1089 to 76. The earlier ledger linked it to S7 without an established tie. Remove that link, leave the co-located reading out of the fit and protect both together in holdouts. At S70 only E+H = 20 cm is known. We retain both layers and the individual sample IDs. Treating all 13 additional stations as measured at their layer minima is an explicit [challenge](ROSTER.md). These sample depths stay out of the cumulative input.

The [layer recheck](LAYERS.md) documents positions, possible aliases, the Cerberus scale conflict and additional field leads. In a [joint three-field test](../../../comparisons/phase-fields/novarupta/README.md) the ash samples improved prediction of H nearby but did not recover the withheld southeastern sections.

### The printed stations

**Adopt the transcription.** Two readings of [Fierstein and Hildreth 1992](https://doi.org/10.1007/BF00430778), pp. 655–656, confirm all 30 entries in the [station sheet](../../sources/novarupta-1912/stations.csv). Section, representative sample ID, distance, bearing and thickness agree, including all three ranges. The 46 sample IDs cover 29 sections. Additional analyses at one section do not add sites. Our `profile` code identifies the 15 entries before the four E and eleven H rows. The heading gives total thickness. Footnote c describes sample position. The field logs and an archived sample support that interpretation for S9 and S65 ([K-692](https://avo.alaska.edu/geochem/sample/171981), [K-854](https://avo.alaska.edu/geochem/sample/171961)). The heading needs two qualifications.

* **S8, Geographic Harbor.** The decimal in 9.5 cm is real. K-913 comes from the middle of FGH. The pink fall alone measures about 24 cm on p. 663, and Figure 3, p. 650 shows about 1.3 m to soil, including about 10 cm of FGH. Compare Fig. 13c and [PP1791 Fig. 20](PLATE.md). Keep 129 cm and decline 9.5 as the whole bed. It plausibly measures FGH alone.
* **S82, Hidden Harbor.** The 26 cm beside K-889 could cover FGH alone or a section sampled at the top of FGH. Retain the reported total provisionally because the column heading is explicit and the sample position alone does not establish missing units. The shared constraint would be at least 26 cm if either reading represents intact primary ash. Omitting it gives [70.6 cm at the site](../../../comparisons/novarupta-1912/README.md#what-if-the-sample-is-incomplete). Do not use this discrepancy to relabel it. Seek a basal contact and a complete log before relying on S82 as a cumulative test. S81 and S83 print 74 and 74.5 cm respectively. Both have top samples with no explicit FGH restriction. Keep them provisional pending basal coverage.

**Preserve location conflicts.** Table 4 on p. 657 gives 19, 2.3, 17 and 110 km for K-285, K-732, K-803 and K-689 respectively. Table 3a gives 15, 3, 18 and 111 for their sections S33, S11, S106 and S9. Retain the distances paired with bearings in Table 3a. Its 49 km at S63 compares with about 50 in the introduction. The Table 3b note reverses the zone assignments for K-691 and K-693 relative to Table 3a. Neither is a separate depth. These issues affect location or phase interpretation. No principal row changes.

## Positions

We used the Novarupta dome at 58.2654° N, 155.1591° W, also for reports historically ascribed to Mount Katmai. Apply WGS84 forward geodesics to the stated kilometres and clockwise bearings. S2 at 3.8 km and 40° gives about 58.2915° N, 155.1175° W. The ledger shows the inverse check, including departures from reported distance when using a geographic proxy. Coordinate decimals support replay only. The [archived atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/dfd1db5271eca007f5bf4c69d0db9fa3dea5e675/eruptions/novarupta-1912/observations/README.md) shows the original adopted positions.

* MP165's approximate plotted registers are checks on the printed values. S7 is closer to 121° in the register and schematic inset than the stated 130°. S9's register position places it about 147 km from the vent at 139°. The profile and Table 3a put it at 110–111 km and 120° on NW Kodiak. Use 111/120. S9 and S59 then plot about 0.4 and 0.7 km off land on the fine GSHHG coastline. No snapping to the shoreline. S63 uses the named Brooks Camp north bank and S66 the named island as proxies. Test their polar alternatives.
* The reported S82 bearing reaches a point 8.74 km from Hidden Harbor's GNIS 1403359 reference and 6.12 km from S8. The corresponding offsets at Kukak and Kuliak bays are 7.53 and 1.53 km. Bay reference points are weak station controls. Keep the reported bearings. Historical letters, bay positions and village coordinates are also approximate, especially TON in the bay itself. Seldovia's ¾ inch on 9 June is a partial fall, Katalla's ¼ inch a rough event estimate. Do not extend either to neighbouring settlements.
* For the Kodiak profiles, compare explicit type locations in degrees and UTM zone 5N. AFOGNAK's easting supports the angular position and implies northing 6458432.87 m, consistent with a missing digit. SHARATIN's stated 57°02′29.14″ puts it offshore, 46.4 km south of its UTM position at 57°27′29.14″. Use UTM there. Test NARROW_CAPE at both locations 3.34 km apart. Use the angular position elsewhere. Separate identifiers, elevations and depths distinguish the Izhut, Marka and Spiridon pedons within 1.35 km. The series names alone are unsuitable geographic labels.

## Tracing the 1912 horizon

### Soils

Take the difference between the top and base contacts in the typical profile. MARKA's 8–34 cm gives 26 cm even though the general range ends at 25. Keep SHUYAK's 3 cm on a rooted shoulder provisionally. A series can occur far from the place that gave it its name. The KALSIN description repeats the older survey's four contacts and buried horizons. Count the 11 inches once. **Decline KIZHUYAK** for the principal input. Its 9–105 cm interval includes an 80 cm middle horizon on a floodplain. The associated series descriptions and older survey indicate excessive alluvial accumulation. With possible losses as well, there is no secure primary fraction or bound. Test all 96 cm separately.

The [island review](LAYERS.md#kodiak-and-shuyak) now locates profiles 60 and 62 and all four Shuyak marsh sections. Keep the following limits on additional observations.

* [Kellogg and Nygard 1951, Table 20](https://upload.wikimedia.org/wikipedia/commons/a/a7/Exploratory_study_of_the_principal_soil_groups_of_Alaska_%28IA_exploratorystudy07kell%29.pdf#page=118) gives 11, 12 and 10 inches for Buskin valley, Middle Bay and the ridge toward Kalsin (60, 62 and 63). The third appears again in the later soil survey's Table 8 and may have been disturbed. The UGAK road description also needs reconciliation with historical road alignments.
* [Blong et al. 2017](https://doi.org/10.1186/s13617-017-0059-4), Table 5, X7 near Kalsin Bay, gives a 16.04 cm mean across 24 readings over 120 m with the three layers present in only six. Mixing and diffusion at the top preclude a common original contact. Retain the transect summary for comparison. The [South Carry Inlet](https://doi.org/10.1016/j.quascirev.2018.10.028) 4 cm reading is separate from the namesake SHUYAK series.

### Shelikof Strait

**Publish the selected beds provisionally.** The [interval sheet](../../sources/novarupta-1912/shelikof.csv) joins D181EG to D181WG by core ID, date and water depth. The two files date the samples to May 1981 while the report describes a later summer cruise. The geographical matches to Appendix A are strong. At 650 the EG latitude is off by a degree, at 651 the longitude by nearly a degree, at 657 the longitude by a third of a degree. Use the report position once per core. Distinguish the paired geological and geotechnical casts.

Hampton describes the graded marker with refractive index 1.485 ± 0.002. Compare Figures 2B and 9 (PDF pp. 34 and 41) against burial to the *top* of each candidate bed. Multiply the nearby accumulation-rate labels in cm per century by 0.68 or 0.69 for collection in 1980 or 1981. At 646 and 647 this gives 64.86 and 60.72 cm, close to the observed 65 and 61. The rates use the same marker. This checks identity only. Bed thickness comes directly from the logged contacts.

* 646K1 and 647K2 span 30 and 41 cm and contain multiple pulses. Other eruptions or redeposition cannot be excluded throughout. The 23 and 26 cm beds at 650 and 651 also exceed the author's regional maximum of about 20 cm. Bracketed contacts and matching burial warrant testing all four together by omission.
* 656K2 ends at 43 cm, just 1 cm into ash. At 657K1 take 84–101 cm and test inclusion of the mixed cap at 76–84 cm. At 662K1 use 32–34 cm alone. Seven cm of sandy mud separate the lower ash.
* Keep 526 and 538 with mismatched burial, 507 outside the map, ambiguous surface intervals and casts lacking paired contacts out of the fit. No zero from an absent description. The unnamed dart bed in [Hampton et al. 1981, p. 17](https://pubs.usgs.gov/of/1981/1133/report.pdf#page=17) needs a reliable core ID.

### Gulf of Alaska

Use the two 1 cm beds at BB4 and BB5 and the 2 cm beds at BB16–18. Discard the separate basic ash deep in BB4. Test the eastern triplet as a group. **Defer** the two possible mixtures at BB24 and BB25 and the 7 cm bed at BB20. The latter is the same UW 110-20 interval at 0–7 cm reported in [AVO 161631](https://avo.alaska.edu/geochem/sample/161631). The archive and UW differ on corer type and water depth. [Federman and Scheidegger](https://doi.org/10.1016/0377-0273%2884%2990024-6) and the related station record point to the possibility of concentration in a bathymetric low. Confirm the depositional setting before treating this as a local primary depth.

**Unfinished marine checks**

* Verify [Menard 1953](https://pubs.geoscienceworld.org/gsa/gsabulletin/article-abstract/64/11/1279/4531/PLEISTOCENE-AND-RECENT-SEDIMENT-FROM-THE-FLOOR-OF) C-7 against [Scripps](https://doi.org/10.7289/V57S7KRR) imlgs0191424 at 56.9967, −148.8233. A plausible 2.5 cm map counterpart conflicts with 2 cm over 37 cm blue mud and a length field of 4 cm. [Wilcox 1959, Fig. 62](https://dggs.alaska.gov/webpubs/usgs/b/text/b1028n.pdf#page=14) helps establish the ID. Match the Federman symbols to Oregon State's Yaquina Y70-2 casts [37](https://osu-mgr.org/api/file/Collection/Holdings/Y7002/coringdatasheet/OSU-Y7002-37-coringdatasheet.pdf) and [39](https://osu-mgr.org/api/file/Collection/Holdings/Y7002/coringdatasheet/OSU-Y7002-39-coringdatasheet.pdf) near 56.142, −147.335 and 55.998, −146.405. Require contact and cast confirmation.
* [Sharma 1986](https://www.govinfo.gov/content/pkg/GOVPUB-I-89caeb0a7b5a36fdae3f6eaaf876308e/pdf/GOVPUB-I-89caeb0a7b5a36fdae3f6eaaf876308e.pdf), MMS 86-0018, Table I-1 p. I-105, matched by core and fix on 23 December 2026. Figs. I-53–55 show sediment analyses. The I-59–61 references on p. I-129 point to N-19, Q-23 and GAC-1. Use the core accounts on pp. I-115 and I-119.
  * F-7, fix F-9, 58°31.9′ N 152°50.5′ W, Shuyak Strait. Light brown ash at 9–12 cm gives a 3 cm recovered zone. Mixing during coring and extrusion and possible winnowing leave the primary thickness unconstrained in either direction.
  * G-8, fix G-9, 58°24.1′ N 152°59.2′ W, Foul Bay. The 1 cm ash-derived silty clay immediately below 0–2 cm conflicts with a possible 7–9 cm identification in the unnamed pair on p. I-129. Different contacts and uncertain primary origin preclude a 1–2 cm interval.
  * H-10, fix H-9, 58°14.2′ N 153°15.0′ W, Malina Bay. The 78 cm is burial in a sequence affected by turbidity currents. No bed endpoints.
* [DSDP 179](https://www.deepseadrilling.org/18/volume/dsdp18_10.pdf), pp. 377–378, 384 and 388, lacks a thickness for the tentative upper marker. Do not transfer the deeper 10 or 15 cm.

## Search limits and verification

The search included Novarupta and Katmai, regional names around Kodiak, the Alaska Peninsula, Bristol Bay, Cook Inlet and the Gulf, and Russian and Japanese leads. We checked historical and stratigraphic tabs of [Payne and Symeonakis](https://doi.org/10.1007/s00445-012-0674-1) for sources. They include repeat localities and occurrences. No complete station register with depths for the hundreds of original sections emerged. Follow Martin's 1913 chart, [Curtis 1968](https://doi.org/10.1130/MEM116-P153), [Fierstein's thesis](https://dggs.alaska.gov/pubs/id/27791), [Pinney at Windy Creek](https://avo.alaska.edu/explore/reference/3790) WC3/4/7/8 and [Riehle et al.](https://avo.alaska.edu/explore/reference/982) site II to the original logs. A regional estimate for Bristol Bay cannot resolve individual stations.

[Houghton et al. 2004](https://doi.org/10.1007/s00445-003-0297-7), Figs. 5, 7–8 and 10, offers a particularly useful **phase** challenge. A first screen found 67 potential point groups with 52, 47 and 40 tentative labels for local falls 1, 2 and 3. These are subdivisions of Episode III. Check zeros, associations and registration before use. At 95-4 two drawings give roughly 950 cm of later fall over flows with bearings 175° and 172°. Count once if recovered. Keep 94-1 as a possible repeat of S2. The [caption review](LAYERS.md#near-vent-measurements) resolves the 94-Z sector for one direct reading. Full map verification, separation from density currents and authority to reproduce the source plates are still needed for publication of a digitization.

Six specialist searches covered sections, proximal units, station archives, Kodiak, other mainland and historical reports, and marine cores. Follow-ups using shared clues are informed. A seventh reviewer inspected the frozen choices at `1604c6ca` (review SHA-256 `57e7f926bf5abb23ac6d993586f0ff2600c9b1fb5445987df164b28519d0b0e4`). We rechecked the plotted contacts, indexed sections, coordinate conversions, core records and counterexamples. The review caught printed page numbers labelled as PDF positions in the Hampton references. The corrected edition at `f5a5a776` adds the cover offset. We regenerated affected fits. The principal map and Earth quadrature record reproduced byte for byte. These checks concern transcription and interpretation. No independent validation set was opened.

### Follow-up on 23 December 2026 UTC

Rechecked the 104-row ledger, previous [exclusions](LAYERS.md#other-sections-worth-recovering), PP1791, extracts of Table 3a against its indexed text, Houghton captions and logs, MP164/165, shelf core accounts and the DSDP Leg 18 Site 179 report. The 1992 Zenodo scan was inaccessible on this pass. See the [source register](../../sources/novarupta-1912/README.md) for the earlier scan check, editions and hashes. Searches combined Novarupta, Katmai, 1912, A–H, VTTS, Juhle Fork, Knife Creek, K-742, K-889, K-1089, 94-F, 94-Z, 95-4, 95-5, 97-6, 97-7 and 97-11 with ash, fallout, soils, lake, borehole and core terms. “Катмай пепла толщина Кадьяк Новарупта отложения” and “1912 火山灰 カトマイ 厚さ アラスカ” yielded no additional station depth. The Wells et al. park soil survey lead yielded an ash map but no retrievable pedon log.

* PP1791 Fig. 17 repeats S2-like C and D depths at 4 km NE with E 10–15 cm. Fig. 37 at Katmai Pass includes mixed B1 and resembles S4. Fig. 122 may overlap S7 or S76. Retain as alternatives pending explicit identities. Successive eyewitness thicknesses at Kodiak have no common exposure tied to the September KOD observation. Do not add them.
* In MP164 the 202 named 1912 samples span 104 station IDs. A volcano-only search also returns Sterling Mire ST24. The [Payne and Blackford proof](https://eprints.whiterose.ac.uk/id/eprint/88124/1/Payne_BlackfordproofKenaiTephra.pdf), pp. 6–7, records a 5 mm zone at 24 cm but places it at ~470 cal BP and leaves the correlation unresolved. Exclude it. For Skilak Lake SK-7 and SK-11, 3–6 cm is burial. The sampling slices and general bed range in [Bégét et al. 1994](https://doi.org/10.1016/0377-0273(94)90028-0) provide no thickness specific to either 1912 bed. Seek the original core logs.
* The [marine review](#gulf-of-alaska) resolves the Kodiak station references but gives no additional defensible primary endpoint. No accepted site requires a change of position, thickness or attribution. All earlier provisional warnings stand.

Run `python -m benchmarks.novarupta` to rebuild and compare the ledger, phase register, input files, episode sums and archive. See the [plate replay](PLATE.md), [source files](../../sources/novarupta-1912/README.md) and [results](RESULTS.md) for the other checks.
