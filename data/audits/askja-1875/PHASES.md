# Askja · Airfall of 28–29 March 1875

**Current primary survey** · [208 sites and holdout scores](../../../eruptions/askja-1875/README.md) · [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/askja-1875/results/angular-reach+regional-flanks/deposit.png)

The section survey now supplies the catalogue fit. Earlier comparisons below retain their original targets and methods.

[Case](../../../eruptions/askja-1875/README.md) · [Phase table](../../inputs/askja-1875-phases.csv) · [Expanded survey](../../inputs/askja-1875-expanded-reported.csv) · [Fitting table](../../inputs/askja-1875-expanded-fitting.csv) · [Map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/eruptions/askja-1875/results/expanded-transport-trend.png)

**212 readings at 208 mapped positions.** The [signed layer D survey](README.md) contributes 136 readings unchanged. We added 66 downwind C readings, four more beds at two of the existing rim sections and six pits near Seyðisfjörður. There is no verified whole sequence. The expanded comparison maps preserved material, with different beds represented at different sites.

## What the maps support

The expanded median integrates to **0.3712 km³**. Nearly half lies beyond the farthest station (145 km). The comparison has only one measured package, at SG-25. The 2 cm contour ends at 102 km and misses that pit. Of 92 minima at least 8 cm thick, 33 lie outside the 8 cm line. The mapped volume cannot establish a whole-eruption total, a lower bound on it or a volume increment due to C. Fitting partial beds at their minima can depress the fit where the missing bed is thick.

* Angular Reach + transport trend and gap thinning both give 0.3712 km³ and pointwise quartile surface integrals of 0.2286 and 0.6772 km³. There are no coherent draws for a joint volume interval. Multisegment exponential, power law and Weibull give 0.2427, 5.724 and 5.724 km³. The last two coincide to this precision and each puts 5.572 km³ in the extrapolated tail. Neither provides independent confirmation.
* [Grid integration](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/survey_extent.py) puts 58.0% outside the site hull, 50.0% beyond 145 km and 56.1% below 1 cm. These overlap. The largest angular gap spans 88.4° clockwise from 139.5° (0.0093 km³). The proximal contours smooth over sharp changes on the rim. The 1 cm line reaches 163 km towards 82.5° and extends offshore without marine control. All nine displayed levels resolve, with one outward bend of at least 90°.
* The [signed D map](../../../eruptions/askja-1875/README.md) reproduces 0.3656 km³. Its pointwise quartile integrals are 0.2904 and 0.4937 km³. The three area laws give 0.3102, 9.755 and 5.947 km³. The D transport fit places 37.1% outside the hull and 29.5% beyond the farthest site.

Transport-trend holdouts use equal weights among populated folds. Numbers in parentheses are observation counts. A measured log-density loss, a minimum exceedance loss and a ceiling event loss score different evidence. Each design withholds all six pits together. Covering SG-25 in all three designs tests the same single bed.

| Survey and holdout | Measured loss | 95% coverage | Minimum loss | Upper loss | Interval loss |
|---|---:|---:|---:|---:|---:|
| D, blocks | 1.472 (134) | 89.2% | 2.417 (1) | — | 4.320 (1) |
| D, quadrants | 2.719 (134) | 58.7% | 1.707 (1) | — | 3.220 (1) |
| D, outer band | 0.974 (34) | 100% | — | — | — |
| Expanded, blocks | 1.414 (1) | 1/1 | 1.217 (202) | 0.011 (5) | — |
| Expanded, quadrants | 1.830 (1) | 1/1 | 1.233 (202) | 0.025 (5) | — |
| Expanded, outer band | 1.417 (1) | 1/1 | 0.787 (46) | 0.015 (5) | — |

Gap thinning gives a block minimum loss of 1.226 on the expanded survey. The other expanded scores agree to three decimals. The change in measured coverage cannot demonstrate improvement. Most signed measurements have become one-sided constraints on a broader package.

### Sensitivity to source interpretation

Refit transport trend changing one choice per row. The last column gives the fitting CSV SHA-256 prefix. For the scale test replace all regional C coordinates by the ledger's scale columns. For the last three tests append the indicated C dot as a minimum with the ledger reference. Keep all other rows in order. The scenarios measure the effect of changing the evidence and are separate from conditional uncertainty.

| Treatment | Median km³ | Longest radius at 1 / 2 / 16 cm (km) | Input |
|---|---:|---:|---|
| All 208 positions | 0.3712 | 163 / 102 / 6.64 | `774e847a9c` |
| Drop the five eastern ceilings | 0.3728 | 164 / 102 / 6.65 | `33176c3fc7` |
| Drop all six pits | 0.3581 | 159 / 101 / 6.63 | `e7bc617a50` |
| Use 9 and 5 cm for SG-34/35 | 0.3693 | 162 / 102 / 6.64 | `1ec3366bd8` |
| Drop all 66 anonymous C dots | 0.3745 | 185 / 128 / 29.8 | `02efe79bd6` |
| Drop both 0.1 cm C dots, 064 and 065 | 0.4082 | 181 / 113 / 6.87 | `8547e9b993` |
| Use the regional C scale bar | 0.3686 | 162 / 102 / 6.61 | `cc34c4ff9e` |
| Admit 051 as 15 cm of fall | 0.3526 | 159 / 101 / 6.42 | `5e1567e9ee` |
| Assign 1.9 cm to 071 | 0.3744 | 163 / 102 / 6.66 | `e0eb24bcc5` |
| Assign 9 cm to 071 | 0.3666 | 162 / 103 / 6.63 | `0ce7a0d9e6` |

Removing the anonymous C dots moves the 16 cm limit by 23 km even though the integral changes by only 0.0033 km³. At C-084 and D-120 the expanded median is about 7 cm at both dots, against minima of 1.8 and 19 cm. It also falls short at X1 (299 versus 419 cm), 07-61 (183 versus 390 cm) and SG-25 (1.23 versus 2 cm). In the published comparison splits no C site within 1 km of a D position has its nearest D neighbour on the other side of a training/test split.

## Airborne packages

Use the partition `IA, B, C1, C2ash, D`. IA denotes the thin initial ash, B the subplinian fall, C1 the phreatoplinian fall, C2ash only the airborne component associated with the later currents, and D the mapped Plinian pumice package. [Carey, Houghton and Thordarson (2010)](https://doi.org/10.1007/s00445-009-0317-3), Figs. 2–5 and the unit descriptions, distinguish downwind C from ground-hugging C2. The authors infer a co-surge contribution downwind. Keep `C1|C1+C2ash` as two possible memberships for **one** thickness. There is no direct C2ash measurement.

* Six distal beds remain `undifferentiated_distal`. For a strict design use `undifferentiated_as_total=False`. The default treats each as a constraint on the sum, an assumption. In the expanded field, those six observations retain their original kinds. Each other section contributes one minimum from its disjoint measured beds and lower endpoints. The fit uses the stated minima as points. Individual intervals, ceilings and the >216 cm report at D-008 retain their qualifiers in the phase table.
* D includes D1, D3 and D5 and may include local D2 and D4. The [rim review](sections/README.md) explains the fountaining and welding caveat. Neither the D-only map nor the expanded map isolates a pure plume deposit at those sites. The expanded comparison keeps the D vent for every record. The source patches in [Sparks et al. (1981), Fig. 12](../../sources/askja-1875/sparks-p252.png) vary between phases.

### Two actual joins

* **ASK-X1.** [Original Fig. 2b](../../sources/askja-1875/Carey-2010-F2.png) · [Contact picks](sections/Carey-opening.png) · [Bar and D](sections/Carey-log.png) · [X1 position](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/askja-1875/sections/Carey-map.png). Apply the same 64–67 px per metre to the lower log. On the native 708 × 468 image, y increases down. Read the contacts through the column and the marginal rules. The C1 top spans y 257–272 under the irregular LC2 base. Its base at 416–419 is the B top. The B base at 437–440 and initial ash base at 440–444 nearly touch. Round the outer ratios down and up. C1 gives 214–254 cm, B 26–38 cm and IA only ≤11 cm. The IA bound assumes the thin symbol is to scale. Its timing relative to precursor A is uncertain [Carey (2008), pp. 10–11](https://www.soest.hawaii.edu/earthsciences/wp-content/uploads/2025/09/Carey_RJ_2008_Dissertation.pdf#page=24). The C1 interval includes the reported regional maximum of 228 cm. Erosion by C2 can reduce what survives. Exclude LC2, MC2 and UC2, and give the IA ceiling no weight in the sum. The retained minimum is **26 + 214 + 179 = 419 cm**.
* **ASK-0761.** [Meara (2011), pp. 91–94 and Table 7.7](https://era.ed.ac.uk/server/api/core/bitstreams/64485065-d8e6-4513-ab03-f577542b431d/content#page=115) · [Section](../../sources/askja-1875/Meara-F5-15.jpg) · [Registration](sections/Meara-map.png). At 07-61, 5.5 m less 1.6 m of C2 gives **100 + 290 = 390 cm** of C1 and D. Retain the previously corrected location. Do not transfer these beds to the other B and C sampling squares.

## Recovering the C stations

The [source inventory](../../sources/askja-1875/README.md) records the table search, native plate, hashes, hydrology and coastline. We revisited the [D ledger](localities.csv), [archive](archive-sites.json) and [other records](../../sources/askja-1875/other-records.csv) and searched for station lists under Askja, Dyngjufjöll, Öskjuvatn, layer C, phreatoplinian fall and the authors’ names. We found no keyed C spreadsheet. Carey's 488-site study includes several units and zeroes. Its Fig. 10 and the Icelandic Meteorological Office [futurevolc layer](https://luk.vedur.is/arcgis/rest/services/futurevolc/futurevolc_isn93/MapServer/8) cannot supply station measurements.

[Sparks, Wilson and Sigurdsson (1981)](https://doi.org/10.1098/rsta.1981.0023), p. 250 [Fig. 10b and caption](../../sources/askja-1875/sparks-figure-10.png) · [Numbered map](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/askja-1875/layer-c/numbered.png) · [All close-ups](layer-c/visual-check.md) · [Transcript](layer-c/sparks-figure-10b.csv) · [Decisions and positions](layer-c/localities.csv)

Only upright labels attached to field dots enter the transcript. Sloping contour numbers and the stippled lake do not. I reread all 87 locations on separate native-pixel enlargements on 23 December 2026. This was a self-check. [Sparks pp. 252–253](../../sources/askja-1875/sparks-p253.png) report compacted centimetres, local averaging and possible redistribution. No decompaction or site-specific error has been imposed.

| Panel | Candidate IDs | Retained | Reason for withholding |
|---|---|---:|---|
| Proximal | ASK-C-001–019 | 0 | Rim C includes possible current beds. Metre-scale ash alone cannot establish primary C1. |
| Medial | 020–063 | 43 | 051, 15 cm, is only about 2.7 km from the reference vent near the east rim. The facies are unresolved. |
| Regional | 064–087 | 23 | At 071 one dot sits between 9 and 1.9. The separate 1.5 below belongs to 073. |

[Carey (2008), pp. 50–52](https://www.soest.hawaii.edu/earthsciences/wp-content/uploads/2025/09/Carey_RJ_2008_Dissertation.pdf#page=64) places the C2 currents mainly inside the older caldera, with limited runout to the southwest. Retained C dots lie 4.8–107 km away downwind. Erosion, redeposition and unrecognised currents remain possible. A mixed or eroded rim thickness supplies no reliable ceiling on original C1.

### Registration and independence

[Controls](layer-c/controls.csv) · [Coefficients](layer-c/registration.json) · [Residuals](layer-c/coastal-checks.csv) · [Overlay](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/askja-1875/layer-c/controls.png). Use the [same lake and coastal vertices as D](README.md#coordinates-and-vent) with new picks for each drawing in b. Full-page pixels have upper-left origin, x right, y down and upper-left pixel centre (0.5, 0.5). The separate fourfold view starts at y 790. In ISN93, apply the complex slope to (x − x₀) + i(y₀ − y) and add the lake centre (606255.19 E, 505368.96 N). The rotation is 2.442°. Scales are 26.316, 73.529 and 183.592 m per pixel. The regional bar alone gives 187.5 m per pixel and can move a dot 2.28 km. The six fitted coastal controls have RMS 2.38 km and maximum 3.31 km. Five withheld controls have RMS 1.68 km and maximum 2.61 km. Neither error describes the inset accuracy. The four to five pixel symbols themselves span about 0.3–0.4 km on the medial inset.

Of the 66 C dots, 55 fall within 1 km of a D position. C-084 and D-120 are only 96 m apart. The anonymous panels probably revisit some of the same exposures. Their locations do not establish which ones. Preserve separate IDs, never pair by distance and test omission of the whole C map. The count of extra mapped positions cannot establish the number of independent outcrops.

## Eastern Iceland

The local reports use A-1875 for Askja ash of 1875. It is **not** the precursor A of Sparks. All six pits are about 130–132 km from the vent. Each has a distinct logged bed. Treat the five enclosing intervals as weak upper bounds on the preserved material assuming an intact horizon. Erosion or incomplete recovery could invalidate transfer to original airfall. Heights, drilling depths and distances to other pits contribute no thickness.

* [Knudsen and Larsen (2013), RH-21-2013](https://www.vedur.is/gogn/snjoflod/haettumat/se/haettumatskynning-agust-2019/Seyfj-skyrsla-ok-glare-endaleg-2013.pdf), Figs. 9, 13, 14, 16–17 and accompanying Icelandic descriptions. SG-21 was dug on 18 August 2003, SG-28 on 19 August 2003 and SG-24/25 on 5 August 2004.
* [Guðmundsson, Knudsen and Hallsteinsson (2003)](https://www.vedur.is/gogn/snjoflod/haettumat/se/haettumatskynning-agust-2019/boranir_i_thofum_og_botnum.pdf), Appendix 3 and SB-09 drilling log. [Helgason and Hjartarson (2018), JKH/AH/2018-01](https://vedur.is/gogn/snjoflod/haettumat/se/haettumatskynning-agust-2019/JKH_AH_2018_01.pdf), Table 1 and pp. 7–10, Figs. 7–12, pits dug 14–15 September 2017.

| Pit | Location in ISN93 metres, except SG-25 | Local constraint in cm |
|---|---|---|
| SG-21 | Múlavegur lot about 733113 E, 537876 N | Pale probable Askja ash below 10 cm gravel and above a different ash at 87 cm. ≤77. Gravel contact makes preservation uncertain. |
| SG-24 | Playground about 733317 E, 538355 N | Upper 94 cm includes three separate 3, 8 and 15 cm debris beds below the ash. ≤68 including all remaining soil. Use the logged pit once across its two walls. |
| SG-25 | Austurvegur–Fossgata, 65.2627° N, 13.9966° W | “Á 75 cm dýpi er 2 cm þykkt gjóskulag frá Öskugosinu 1875.” A **2 cm** bed at 75 cm depth. Adjacent slide deposits are separate. |
| SG-28 | SB-09 at 733981 E, 538168 N minus 20 m grid northing | Ash within the 20 cm soil below 30 cm mixed ground. ≤20. A deeper 2 cm grey layer is separate. The 32 m borehole depth verifies the tie. |
| SG-34 | 732687 E, 538185 N | Ash at 15 cm under clean soil, over a 24–35 cm slide. ≤24 from the surface. |
| SG-35 | 732622 E, 538196 N | Clear ash at 14 cm, above debris at 19–24 cm. ≤19. A 5 cm spacing to older Veiðivötn ash concerns another horizon. |

For SG-34/35 the quoted marker depths may pass through the ash. Reading them as exact tops would tighten the ceilings to 9 and 5 cm. Use this only as a sensitivity test. SG-33, 37 and 38 give depth or occurrence without a secure second contact. SG-36 is discontinuous and disturbed. SG-26/27 have deformed soil. At SG-21 and 24 exact pit positions remain unknown.

SG-25 uses the unique shared vertex of [IS 50V roads](https://gis.lmi.is/geoserver/ows?service=WFS&version=2.0.0&request=GetFeature&typeNames=IS_50V:samgongur_linur&outputFormat=application%2Fjson&bbox=732500,537000,734500,539500,EPSG:3057) 69716, 78616 and 94135. The 2013 description also names Hafnargata and places the pit about 90 m south of Búðará. Modern road names split nearby. The junction is about 73 m from the mapped stream and within 2 m of [OpenStreetMap node 2077808753](https://www.openstreetmap.org/node/2077808753). Allow tens of metres for the pit. SG-21/24 use midpoints of address references from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) via [Geofabrik Iceland](https://download.geofabrik.de/europe/iceland.html), ways 197564305 and 537451312 (Múlavegur 41 and 30), 197565974 and 197565975 (Austurvegur 34 and Brekkuvegur 3). The closest D mark to the pits is D-084, over 2 km away.

## Remaining evidence and replay

* The 23 December search included Öskjugos, Öskjuvikur, gjóskulög, þykkt, jarðvegssnið, borholur, Askeregnen, askregn and A-1875. [Sigurgeirsson, Gjóskulög á Austurlandi](https://www.vedur.is/media/vedurstofan/utgafa/greinargerdir/1995/Gjoskulog.pdf) gives regional fresh and compacted ranges. The [Arnórsstaðir survey](https://fornleif.is/wp-content/uploads/2023/07/FS821-20321_Arnorsstadir-a-Jokuldal.-Forkonnun.pdf) gives about 5 cm for Jökuldalur generally. The [Skríðuklaustur logs](https://steinunn.hi.is/files/2022-09/FORK_2000.pdf#page=19) show a dotted marker. The 7 cm separation above turf is a stratigraphic offset. These cannot assign thicknesses to individual sites.
* [Sigvaldason (1979), pp. 9–10](https://nordvulk.hi.is/sites/nordvulk.hi.is/files/NVI_Reports_pdf/nvi_report_7903_low_text.pdf) describes irregularly bedded near-vent ash. The [earlier search](../../sources/askja-1875/README.md) covers January and later activity, composite maxima, local welding profiles and the separate Víti vent. E in Fig. 11 is lithic loading alone. Neither E nor F has a recovered site-specific bulk fall thickness here. The [radar and trench study](https://doi.org/10.1029/2023JE007834) includes younger cover, ice and displaced pumice. Revisit if the 1875 primary contacts can be separated.
* [Mohn’s 1877 plate](https://commons.wikimedia.org/wiki/File:Askeregnen-1875-03-mohn-1877.jpg) plots arrivals and occurrences. [Persson (1971), Fig. 1](https://resource.sgu.se/dokument/publikation/c/c656rapport/c656-rapport.pdf#page=5) adds millimetre annotations. [Nordenskiöld (1876)](https://doi.org/10.1017/S0016756800154858) and the original weather reports remain leads for matching observers. [Carey (2008), pp. 58–60](https://www.soest.hawaii.edu/earthsciences/wp-content/uploads/2025/09/Carey_RJ_2008_Dissertation.pdf#page=72) flags fresh, wind-thickened ash and prioritises three mass collections. We have no site-specific transfer to compacted thickness. Do not impose a 0.5 multiplier or 1:3 C/D partition.
* Checked Scandinavian peat, [Polish lake records](https://pure.port.ac.uk/ws/portalfiles/portal/23293130/Kinder_et_al_2020_JQS_Postprint.pdf), [Hämälänlampi](https://doi.org/10.1002/jqs.70079), [Larsson’s review](https://doi.org/10.58051/ns01-jf70) and offshore Iceland, ODP and IODP searches. No independently located primary marine bed with a supported thickness emerged. Cryptotephra sample widths, shard counts and glass tables lack a calibrated bulk-thickness transfer. The cited Icelandic field descriptions and tables supported the pit readings. We could not retrieve the original pit image files to measure closer contacts. Priorities are those logs, the Carey station book and the historical observers’ records.

Run `python -m benchmarks.askja_airfall --plates --verify` for both panels and the section illustrations, then `python -m benchmarks.phase_sources --verify-companions` and the [expanded fit and map commands](../../README.md). [Plate receipts](layer-c/plates.json) and the [registry](../../datasets.json) identify the figures and fitting bytes. The C transcript SHA-256 is `08f0d94a785be8b74380106689245e1d336f60142c6a7f33bb7e8c7d2482f188`, the controls `b64c4ac614ce00cda195c82aa001d0e7bdbbc0d2e2ab4927d5ba3aa1106ec725` and the phase CSV `8c2a5a7cd5f395da20064900c200ce120092f9262c8445af3ad69b632bce1d85`.
