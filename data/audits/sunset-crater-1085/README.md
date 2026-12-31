# Sunset Crater, Arizona · c. 1085 CE

[Directional SPS sensitivity and matched holdouts](../field-checks-2026-12-30.md)

## Local section coverage

**Three excavations give the preserved primary stack.** The other 106 sites give lower bounds, including [three Kana’a profiles](#three-kanaa-profiles-north-and-northeast-of-the-vent) and [two Cinderhill pits](#east-flank-profile-and-park-inventory). In particular, Pasdeloup et al. report 84 cm including upper ash at SC006. Their overview of units I–V omits that ash. The excavation at SC034 stopped inside unit I. See the [pit reconciliation](#transect-of-measured-columns) for the five changes to coverage and the unit arithmetic. The [preceding register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f4138b79b8a80c5b101da072d3eecc1c15eef2c3/data/inputs/sunset-crater-1085-phases.csv) treated all eight columns as complete. Its input digests are in `prior_inputs` in the receipt.

[Reconstruction](../../../eruptions/sunset-crater-1085/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sunset-crater-1085) · [Reported CSV](../../inputs/sunset-crater-1085-prairie-reported.csv) · [Fitting CSV](../../inputs/sunset-crater-1085-prairie-fitting.csv) · [Phase table](../../inputs/sunset-crater-1085-phases.csv) · [Checksums](prairie-provenance.json) · [Prior survey](soil-provenance.json)

## What the sections measure

The eruption opened on a southeast fissure, shifted to the central cone and produced several subplinian falls before activity waned. The target includes primary fallout throughout that sequence. A pit with undivided fall retains the entire reported thickness, including any surviving late ash. The last small explosions left patchy deposits, often reworked. No separate field thickness can be assigned to every late pulse. The map thus represents preserved bulk fall. It cannot recover all the ash originally deposited.

The [tree-ring chronology](https://doi.org/10.1016/j.jvolgeores.2019.08.001) and [USGS account](https://www.usgs.gov/volcanoes/san-francisco-volcanic-field/science/sunset-crater) support an approximate late eleventh-century date. Searches included the traditional 1064 date and 1050–1100 range. The [Global Volcanism Program landform register](https://volcano.si.edu/volcano.cfm?vn=329020) places Sunset Crater at 35°21′51″ N, 111°30′10″ W. This is the central vent used for every fit. Early activity extended southeast toward Gyp Crater and Vent 512. The vent proxy does not resolve that moving source.

| Record | Registered locations | Fitted sections | Phase rows | Contribution |
|---|---:|---:|---:|---|
| [Alfano, T](stations.csv) | 68 | 49 | 134 | Observed unit depths, summed as minima |
| [Hooten & Ort, H](pits.csv) | 37 | 30 | 31 | Pit minima including one two-bed section |
| [Amos, A](pits.csv) | 10 | 10 | 10 | Undivided minima preserved in Table 7.1 |
| [Pasdeloup, SC](columns.csv) | 9 | 8 | 50 | Three primary stacks and five I–V minima |
| [Hooten & Ort, Appendix D](pits.csv) | 2 | 2 | 2 | One primary basal unit and one bedded interval, both preserved minima |
| [NRCS & NPS, Sunsetcrater pedons](pits.csv) | 2 | 2 | 2 | Unweathered cinders above an older soil, preserved minima |
| [NRCS & NPS, Wupatki uplands](wupatki-pedons.csv) | 3 | 3 | 3 | Dark surface horizons only, conditional minima |
| [NRCS & NPS, Kana’a pedons](pits.csv) | 3 | 3 | 3 | Cinders through the logged depth, conditional minima |
| [NRCS & NPS, Cinderhill](pits.csv) | 2 | 2 | 2 | C4 alone, conditional minima |
| [NPS, Lava Flow Trail amphitheater](pits.csv) | 1 | 0 | 0 | Youngest tephra, depth unresolved |
| [Clarke, SESAR](sesar.csv) | 23 new | 0 | 0 | Scoria samples without depth, plus 15 prior T stations reclassified as occurrences |
| **Total in station register** | **160** | **109** | **237** | **106 minima and three measured sections** |

[Section preservation](#preservation-by-physical-section) · [Station maps](#station-maps) · [Sensitivity and holdouts](#sensitivity-and-holdouts)

The [51 other locations](archive-sites.json) carry evidence or survey information with no usable depth. No fitted coordinates coincide. Sum only disjoint layers within one `SectionID`. Do not pair stations by nearest distance, round them together or append a second survey’s total to a partial column. The 187 component entries give 59 sections and the remaining 50 entries each give a direct minimum. The [survey replay](../../../docs/methods/reported-minimum-fitting.md) uses marked points at the stated minima. Published section fits use one-sided constraints. No site-specific variance is available.

Use U1 for the opening fissure fall, U2 for vent migration and U3–U5 for the three main subplinian units. B23, B34 and B45 are intervening falls. UpperAsh denotes the later preserved ash explicitly included at SC006. They identify stratigraphic positions, without implying a distinct eruption for every bed. A complete component means the reported depth of that bed, even where the section is incomplete. Of 237 readings, 184 have named units and 53 lack a secure regional assignment. No undivided deposit is asserted to contain every phase. A joint design with `undifferentiated_as_total=False` leaves those 53 unresolved.

### Measured units at T stations

[Alfano et al., GSA Bulletin](https://doi.org/10.1130/B31905.1) · [GSA Data Repository Item 2018329](https://doi.org/10.1130/2018329) · [Supplement, pp. 3–6](https://ndownloader.figshare.com/files/23312651) · [Author record](https://iris.unica.it/handle/11584/257435)

Match SM1, SM2 and SM3 by printed T number. SM1 gives 1–61 and 64–69. SM2 also marks 70. There is no corresponding 62 or 63 in those tables. The separate lava and welded-product sampling groups supply no bed depths. Read the **first five** numeric fields of SM3 in cm. The next five give maximum clast diameter in mm. SM4 is a grain-size table. A double dash supplies no measured depth, even when the clast column has a number as at T4 U4 or T16 U2. The real blanks at T24 U3 and T41 U5 retain their positions. No missing field contributes a zero or an invented detection threshold.

The 49 nonempty rows give 134 readings. T24 contributes 5 + 12 + 10 = 27 cm. T42 contributes 20 + 133 + 80 + 30 = 263 cm, and T55 contributes 158 + 15 = 173 cm. These conspicuous values survive visual rereading in the original thickness columns. Even T30 and T45, with all five unit depths, lack evidence for a complete roof and intervening deposits. All 49 sums remain minima. Eighteen table rows without a depth and map-only T70 stay in the inventory.

#### Direct evidence for omitted falls

At **21 of the 49** measured T stations, the authors sampled at least one additional unit for which they gave no thickness. These 25 unmeasured occurrences independently establish that the recorded phase rows represent a partial sequence. Every measured row at each of those stations shares the partial flag. The first row per section identifies the additional samples. T16 U2 and T43 U3 and U4 add three occurrences at two stations without any bed depth. Both stay in the station inventory only.

To reproduce the [28 occurrences](sampled-units.csv), match all 67 printed T numbers in [Alfano et al., GSA 2018329](https://ndownloader.figshare.com/files/23312651), SM3 (pp. 5–6) and SM4 (pp. 7–8), to [the station ledger](stations.csv). Compare corresponding unit numbers within each T row. Retain a blank or dash in the thickness column if the same unit has a maximum clast diameter, a median and sorting pair, or both. Nineteen have both kinds of evidence, eight have diameter alone and T13 U3 has grain statistics alone. The original blank at T24 U3 has a 28 mm maximum clast, median −1.7 φ and sorting 0.7 φ. The blank at T41 U5 has no corresponding sample. These properties cannot establish a bed depth or detection limit. The other 28 measured T stations retain their prior preservation judgment.

### Amos and SC scoria samples

The [sample ledger](sesar.csv) reconciles **93** SESAR records by A. Clarke, updated 16 June 2020. Of these, 68 have Amos numbers. The 24 SC records form a separate series from the 2022 Pasdeloup pits. The last, [Sunset Crater](https://doi.org/10.58052/IEAC1000P), has a generic location 694 m from the vent. Cone construction and the lack of an exposure description make that sample unsuitable as a separate fall station.

I checked the field name, unit, depths and coordinates in each SESAR record, including [Amos1](https://doi.org/10.58052/IEAC1000Q), [Amos26](https://doi.org/10.58052/IEAC1001F) and [SC00](https://doi.org/10.58052/IEAC10002). Each identifies a Sunset Crater scoria fall deposit, with no named geological unit, sampled depth interval, or section contacts. Accept the collector’s source and fall assignment provisionally. Sampling cannot establish primary preservation, phase, measured thickness, a detection limit or even that a continuous bed survived. All new locations are [occurrences only](archive-sites.json). The [receipt](prairie-provenance.json) gives the discovery query and digest of the transcribed fields. The other 55 Clarke records returned by the title search plot near 31.8–31.9° N in Mexico despite the title. Exclude them.

**Station identity.** Amos1–25 and the SC samples all report UTM zone 12. The Amos26–68 zone column then increases by one at every row, from 13 to 55, while eastings and northings remain in the Arizona cluster. Interpret the sequence as a numbering error. Assume WGS84 zone 12N throughout (EPSG 32612 to 4326). Agreement with the T station pattern below independently supports that correction. The printed zones remain in the ledger. Coordinates carried to six decimal places are for reproduction only. The datum, method and precision are undocumented. The regular spacing of many eastings in steps of about 42.45 m suggests measurements from a map.

Compare the Amos points to the [Alfano SM2 centres](stations.csv), without using thicknesses. Longitude offsets vary across the field. A spatial registration tests for a common station pattern without assuming that either source has accurate absolute positions. Project SM2_lon and SM2_lat to EPSG 32612, then fit each projected ordinate by ordinary least squares to the SESAR eastings, northings and a constant. Start with the pattern of perimeter stations and adjacent pairs below. Reassign to the nearest SM2 point within 180 m, about four SM2 pixels, and refit three times. All distances in this comparison are planimetric metres.

~~~text
Amos  1   5  11  13  20  21  22  56  44  62  65  63
T    41  11  54  56  49  61  22  69  45  21  03  01
E′ = 1.074907644 E + 0.000283852 N − 36133.2820
N′ = −0.004642563 E + 1.006806526 N − 24513.5165
~~~

The final 66 pairs are reciprocal nearest neighbours. With each matched pair removed from the regression in turn, its residual has a median of 21 m and a maximum of 165 m across the set. The nearest alternative T centre after the full fit is 471 m away or farther for each match. Selection and registration use the same data. These are checks of relative pattern, with no independent ground control. Do not replace any measurement position or transfer a depth. The ledger gives SM2_residual_m after registration and distance_m to the closest prior station **before** registration.

* Of 66 matches, 49 already have measured thickness and two (T16, T43) already have sampled units. At **T11, 21, 27, 46–48, 50, 57, 59 and 64–69**, the matching sample supports changing an unresolved station to a probable occurrence. T33 and T70 remain unresolved. No T components change. At T23 and T37, Amos39 and Amos46 also favour the map neighbourhood over the printed position.
* Amos51 and Amos58 remain over 2 km from the nearest SM2 station after registration. Retain [Amos51](https://doi.org/10.58052/IEAC10024) once at the approximate zone-corrected position. [Amos58](https://doi.org/10.58052/IEAC1002B) is only 251 m from the reprinted Amos A station before registration. Treat it as a possible repeat.
* For each Amos A–J point, its nearest numbered Amos sample lies 204–530 m away in the original zone-12 coordinates. The second candidate is at least 1,073 m away. These are possible ties, without an explicit identity key or a common georeferencing method. Five connect to measured T stations (C to T60, E to T45, H to T49, I to T51 and J to T30). Their T sums are smaller than the respective whole-pit minima. Test shared sampling by omitting those five T stations together. Never add the two depths or infer extra units by subtraction.
* Group SC05-B with SC05 (62 m apart) and SC09B with SC09 (52 m). Keep the unsuffixed position for each pair. Neither confirms independent replication. The 22 resulting SC localities include SC00 in the southwest, 16.70 km from the vent and 5.84 km from the nearest previous station, and SCN01 in the northeast at 17.53 km, 5.00 km from the nearest previous station. SC08 and SC14 are within 150 m of earlier points, but no station key identifies the same exposure. Preserve these sample records without additional weight.

**Remaining searches.** DataCite, Crossref, OpenAIRE, the Arizona and author repositories and a paper collection were checked for Sunset Crater, tephra, Amos, Wagner, Wupatki and Flagstaff. The [GSA supplement metadata](https://api.figshare.com/v2/articles/12539846) identify the archived source. The current file request failed, so the registration uses the existing SM2 picks. No original log joining the A–J pits to the numbered samples surfaced. The [Cushing et al. meteorological data](https://doi.org/10.5066/P9ICDQUF) describe sensors at 1–48 cm within cinders. The USGS archive was inaccessible. The abstract gives neither a precise position nor enough information to separate primary fall from wind or slope accumulation. Do not infer a 48 cm fall minimum. NASA searches for Cinder Lake and Sunset Crater gave no additional section. Reopen with the sensor pit description or Amos's numbered logs.

### Pits north and east of the cone

[Hooten & Ort (2007), chapter 7, pp. 87–93](https://www.academia.edu/11686253/Sunset_Crater_Archaeology_The_History_of_a_Volcanic_Landscape_Environmental_Analyses) · [Table 7.1](https://figures.academia-assets.com/37133462/table_034.jpg) · [Figure 7.1](https://figures.academia-assets.com/37133462/figure_092.jpg) · [Figure 7.3](https://figures.academia-assets.com/37133462/figure_094.jpg)

The authors excavated pits and incorporated ten stations from R. Amos (1986, Arizona State University, MSc). The table skips number 37. The lettered sites A–J are AA–AJ here. Preserve their full depth once, without attempting to match Amos’s eight falls individually to five later units. H14 has massive coarse ash overlain by graded ash and lapilli, 13 cm apiece (p. 89). These local lower and upper beds lack the marker needed for correlation. Their combined minimum is 26 cm. Table totals elsewhere remain undivided. The chapter’s distal distinction beyond 7 km separates 30 `undifferentiated_distal` entries from nine unresolved proximal totals. The latter and both H14 beds are `phase_subset` with unknown attribution.

The basal clay and overlying soil or alluvium lie outside the fall package. The authors explicitly interpret the preserved primary deposits as minima (pp. 89, 93). Erosion, root disturbance and intermittent winds make that interpretation less secure in the north. Exclude identified drifts, channel fill and remobilized lenses. Retain the table’s pit observations with that caveat. H03, H05, H09, H10, H32, H33 and H35 have `N/A`, explicitly no tephra recorded. Wind stripping and the lack of a stated detection limit preclude a numerical upper bound. These observations still test the model’s wide northern and western footprint.

### Wupatki profiles in Appendix D

[Hooten & Ort (2007), Appendix D pp. 155–156 and chapter 6 pp. 78–83](https://www.academia.edu/11686253/Sunset_Crater_Archaeology_The_History_of_a_Volcanic_Landscape_Environmental_Analyses) · [Table D.1](https://figures.academia-assets.com/37133462/table_060.jpg) · [Table 6.1](https://figures.academia-assets.com/37133462/table_031.jpg) · [Table 6.2](https://figures.academia-assets.com/37133462/table_032.jpg) · [Figure 6.1](https://figures.academia-assets.com/37133462/figure_088.jpg)

The analytical appendix gives individual bed descriptions behind the regional estimates on p. 83. The authors interpret the primary fallout found here as minimum thickness. Keep both logs partial, with no assignment to a particular pulse. Their coordinates in degrees and decimal minutes on p. 79 agree with the degrees, minutes and seconds on p. 155. Table 6.2 groups the Sunset-derived sample locations and lists 060904 as 609004, in parallel with 060901 and 060903. The chemical comparison supports source attribution. The field descriptions determine which material to count.

* **D-1609**, site WS1609, Structure 2 near Citadel Ruin, 35°34.20′ N, 111°28.10′ W. Of 50 cm, only the basal **5 cm** fines upward from coarse ash and lapilli and is explicitly identified as primary fallout. The upper 45 cm consists of wind-reworked material with organic debris and more lithics. H36 at the same latitude is 0.28′ farther east, about 423 m away. Keep the two positions separate.
* **D-060904**, 35°31.80′ N, 111°22.00′ W. The **10–15 cm** bedded deposit includes a central 3–4 cm lapilli zone. Its fine material above and below the lapilli and uncommon lithics support a preserved fall interpretation by the criteria on p. 79. This is an inference, weaker than the explicit assignment at WS1609. The text calls the locality Deadman Wash. Use the matching sample coordinates in both tables and retain the wash setting as a warning about possible redistribution. Do not substitute the Homestead sample D7. The observed interval belongs to the preserved package only. In the whole-sequence survey use a conditional minimum of 10 cm. The lapilli zone is internal and contributes no extra thickness. The nearest earlier station with thickness is H27, approximately 6.12 km away.

**Location check.** Figure 6.1 shows unnumbered dots. Use their relative pattern as a coarse check. In the native 1906 × 1001 image I associated 060901, 317002, 317001, 407001 and 22500D1 with centres (338,327), (875,284), (769,424), (825.5,560) and (707,507) respectively. Fit x and y to the west and north minutes in Table D.1 by ordinary least squares with a constant. This uses 35° N for 060901, consistent with the monument, despite the 34° in Table 6.1. With both new stations withheld, the predicted centres are (489,341) and (823,500) for WS1609 and 060904. The closest dots are (497,351) and (799.5,505) respectively, within 14 and 24 pixels. The next candidates are over 110 and 60 pixels away. This supports the broad locations. Retain the tabulated coordinates. The two D lines of the pit ledger give the lower endpoints. Leave the Figure 7.1 pixel and offset fields blank for these independently tabulated stations.

**Other samples.** The 20–30 cm at 060901 and 20–45 cm at 407001 are wind deposits. At 060903 the loose 10–15 cm lacks a diagnostic primary bed and the position near Doney is uncertain. The thin surface material at 317001 and 317002 contains other rock fragments. The authors also flag anomalous 317001 chemistry. For 22500D2 the two tables disagree by three minutes of latitude and the deposit contains abundant red-brown scoria. Exclude 22500D1, 022300M1 and 022300ST as samples of other vents. The coordinates of D7 already occur at H01. Its geochemistry supplies no additional depth. No other profile here justifies a bound on original airfall.

### Two profiles west of the vent

The [2014 NRCS and NPS soil survey](https://archive.org/download/SunsetCraterAZ2014/SunsetCraterAZ2014.pdf) describes two Sunsetcrater pedons. The authors distinguish young dark cinders from the brown, oxidized cinders of an older eruption beneath them (pp. 110–111, Fig. 100). The lower deposit may be from Lenox Crater. Stop at the C3–2Bw contact. C1–C3 are soil horizons within the cover and give no phase boundaries. Each profile contributes one undifferentiated proximal minimum.

| Section | Printed pages and figures | NAD83 zone 12N, E and N in metres | C1, C2 and C3 lower contacts, cm | Base |
|---|---|---|---|---|
| NRCS-29 | 58–60, Figs. 55–56 | 451778, 3915583 | 5, 20, 46 | Clear smooth |
| NRCS-30 | 62–64, Figs. 59–60 | 451533, 3913204 | 5, 18, 30 | Abrupt wavy |

Use the metric contacts as printed. Invert the map sheet's NAD83 UTM coordinates with EPSG 26912 to 4269 and treat NAD83 and WGS84 as coincident at survey precision. The [pit ledger](pits.csv) records the converted decimal minutes. The [September 2025 NRCS series description](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SUNSETCRATER.html) repeats the three depths, textures and contacts of map unit 30. Its type location at 35°21′39.50″ N, 111°32′00.50″ W falls within 2 m of that position. Count it once. The nearest previous stations are AD and AE respectively, both over 1 km away.

Both sites have low reported runoff and coarse, cinder-rich cover on a shoulder or backslope. The survey describes windblown fines entering voids below the surface (pp. 111–112). Treat the surviving thickness as a minimum conditional on no net thickening by those fines or by slope wash. Rooting, surface loss and the steeper terrain at NRCS-30 make original preservation uncertain. Neither record verifies the full local sequence.

The 26 December 2026 review covered the survey’s map units 20–30 and NRCS series records. The other profiles lack this marked boundary to an earlier eruption. The [later Kana’a review](#three-kanaa-profiles-north-and-northeast-of-the-vent) recovers three open bases. Cone construction, rafted cinders, wind accumulation and lava crevice fill complicate the other units. Neither the [Wupatki](https://soilseries.sc.egov.usda.gov/OSD_Docs/W/WUPATKI.html) nor the [Wukoki](https://soilseries.sc.egov.usda.gov/OSD_Docs/W/WUKOKI.html) series assigns its deeper cinders to this eruption. In the [archaeological survey](https://www.academia.edu/11686253/Sunset_Crater_Archaeology_The_History_of_a_Volcanic_Landscape_Environmental_Analyses), the control pit at AR-03-04-02-2572 has a stated 42 cm cover but Table 3.5 puts the older Av top at 40 cm. The runoff setting and lack of a precise pit position prevent a separate constraint. [Site NA:1920B](https://nmgs.nmt.edu/publications/guidebooks/downloads/9/9_p0186_p0190.pdf) preserves two ash layers with windblown sediment between them and no individual depths.

### Three Kana’a profiles north and northeast of the vent

The [park soil survey](https://archive.org/download/SunsetCraterAZ2014/SunsetCraterAZ2014.pdf) reports three additional local profiles continuously in cindery tephra through **152 cm**. Each constrains the preserved fall from below, conditional on primary origin and the reported depth of examination. They cover 1.58–2.17 km from the vent. Their bases and original roofs remain unknown.

On 30 December 2026 UTC we checked the [archived PDF digest](prairie-provenance.json), the individual profiles, their photographs and sample boxes, and the ecological and landscape descriptions together. The earlier screen required a visible contact with an older soil. This missed the evidence on **p. 119 and Fig. 96, p. 120**, where the surveyors distinguish Kana’a from nearby soils that accumulate transported fines. The four Kana’a profiles, including excluded MU25, have different depths to their final black horizons. Their common endpoint is the reporting depth of 60 inches, given as 152 cm. It supplies no basal contact or individual eruptive unit.

| [Pit ID](pits.csv) | Printed pages, figures | NAD83 zone 12N E, N (m) | Horizon bottoms (cm) | Cinders by horizon (%) | Nearest previous section |
|---|---|---|---|---|---|
| NRCS-21 | 21–24, 15–16 | 454864, 3915025 | 8, 20, 28, 152 | 73, 42, 62, 88 | SC034, 1.98 km |
| NRCS-24 | 34–37, 28–29 | 455675, 3915239 | 5, 10, 20, 48, 152 | 73, 65, 88, 65, 77 | SC034, 1.40 km |
| NRCS-26 | 41–45, 38–39 | 454122, 3915679 | 8, 15, 152 | 76, 77, 96 | AB, 1.79 km |

**Source and preservation.** The survey describes field profiles on pp. 3–4 and 10. It relates the new soils to the common volcanic parent on pp. 109–111 and explains the redistribution of fine ash on pp. 111–112. Fig. 61 assigns 21 and 24 to Cindery-Ashy Upland, state 1, phase 1.2. Pages 69–71 relate this upland to Sunset and place 1.2 below cones. Both profiles report negligible runoff. The 21 shoulder and 24 footslope can still receive slope wash. Fig. 96 identifies Kana’a in MU24 specifically. Both logs end in black 10YR 2/1 coarse sand with 2% clay. No older clay-rich brown unit, rafted agglutinate, organic crevice fill or intervening soil is described.

The [Kana’a type description](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KANA%40A.html), October 2013, matches all three horizons at MU26. Its NAD83 coordinates 35°23′00.30″ N, 111°30′18.40″ W lie 2.5 m from the converted position. Count it once. The survey cover caption, p. ii, describes fresh Sunset tephra covering an older cone northwest of the vent and also warns of wind ripples. MU26 is on a steep backslope, with low runoff. Fig. 74 puts it in the thick, nonvegetated 1.2a class (pp. 77–79). Its black gravel and absence of an oxidized basal layer support the transfer, though a buried older cone, slope creep or local concentration could invalidate this minimum.

Convert with EPSG 26912 → 4269, as for NRCS-29. [Copernicus relief](terrain.json) gives about 2,126, 2,113 and 2,106 m respectively at the nearest 1″ posts in `north.npz`. Centred gradients over two posts at 25.2 m east and 30.85 m north per post give roughly 6%, 3% and 26%, consistent with the map-unit ranges of 3–15%, 1–3% and 15–60%. This checks locations only.

**Limits.** The photographs show portions of profiles, without independently verifying the full 60 inches. We take the final horizon descriptions at face value. If their bottoms are conventional extensions, the last internal boundaries support weaker minima of 28, 48 and 15 cm. Test these together and omit sites individually and as a group. These soil horizons have no unique link to U1–U5 or the waning ash. All three entries are undifferentiated partial sections. No horizon is added to a profile total.

**Other pits.** MU25 (454430 E, 3915366 N, pp. 37–41) likewise ends at 152 cm in black cinders. Fig. 74 assigns MU25 to 1.1, the hummocky eolian state in Fig. 75, also called 1.1a on pp. 74 and 78. The specific wind-deposition evidence overrides the general series interpretation. MU28 Lithic Ustorthents (452747 E, 3913757 N, pp. 51–52) reaches fractured bedrock at 36 cm. Fines may enter pockets on the Bonito flow (pp. 112–115), which itself began during the eruption ([Pasdeloup et al. 2026](https://doi.org/10.1007/s00445-026-02042-z), p. 3). A local primary fraction and complete trapping cannot both be established. The separate [Cinderhill review](#cinderhill-and-the-lava-flow-trail-excavation) resolves one more profile in MU21.

The [park bibliography](https://npshistory.com/publications/sucr/), Internet Archive and Crossref searches included Flagstaff, Lenox, buried soils, cinders, Kana’a and lava fields. Searches for “cenizas tefra capa perfil arqueológico espesor” and “cendres retombées Pasdeloup” were rate-limited. A USGS groundwater report was unavailable. The NRCS identifier with the encoded punctuation resolved the type description missed earlier. Reopen the profile endpoints with original pit or auger logs.

### Cinderhill and the Lava Flow Trail excavation

The [30 December 2026 review](prairie-provenance.json) adds one lower bound and one occurrence to the [previous 107-site survey](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7dee9394bd2fa32bc10fa655fa6167721f021598/data/audits/sunset-crater-1085). Both locations appear in the [pit ledger](pits.csv). The receipt records earlier digests under `before_cinderhill`.

**NRCS-21C, northeast of the cone.** The [2014 soil survey, pp. 17–21](https://archive.org/download/SunsetCraterAZ2014/SunsetCraterAZ2014.pdf#page=29) describes two separate profiles in map unit 21. The Cinderhill backslope pit at NAD83 zone 12N 455077 E, 3914703 N converts to 35.374642° N, 111.494561° W as for MU29. It is 386 m southeast of the Kana’a shoulder pit NRCS-21 and 1.38 km from the vent. The [October 2013 Cinderhill type description](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/CINDERHILL.html) repeats all four horizons at 35°22′28.8″ N, 111°29′40.6″ W, 5.3 m away. Count the type profile once.

Keep **≥122 cm** from the lowest described horizon C4 alone. The text on p. 20 gives 12–60 inches (30–152 cm), black 10YR 2/1 very gravelly coarse sand, loose single grains, 38% cinders and 2% clay. The survey assigns Cinderhill to ejected cinders deposited on slopes (p. 110) and places this young cover within the last thousand years (p. 120). The authors identify the red rafted mounds on the Bonito flow and map them in MU28 (pp. 107–108, Fig. 85). The MU21 lava-field backslope log describes neither red clasts nor agglutinate in C4. Fig. 13 shows a black C4 sample below three samples with brown material. Exclude C1–C3 (0–5, 5–15 and 15–30 cm). They contain 6%, 7% and 3% clay. The authors describe moderate redistribution of fines in Cinderhill soils and specifically in MU21 (pp. 111–112, 119–120).

The transfer to primary fall assumes the coarse lower material stayed in place without net thickening. Low runoff and the decline in fines support that interpretation. Roots, slope movement and wind transport could still invalidate it. No basal contact, original roof or phase boundary is established. Treat C4 as an undivided partial section. As for the adjacent Kana’a profiles, the 60-inch endpoint may reflect a reporting convention. Fig. 12 shows the scale through 40 cm. Test **≥10 cm** (40 − 30) and omission separately. The [steeper MU20 pit](#east-flank-profile-and-park-inventory) has its own exposure and a different depth. Keep the red cinders on the MU22 lava field outside the fit. Blackash soils collect wind and slope sediment downslope (p. 112).

**NPS-AMP, west of the cone.** [Baril et al. (2018), NPS/SCPN/NRR–2018/1837, pp. 77, 87–88](https://npshistory.com/publications/sucr/nrr-2018-1837.pdf#page=103) identify the youngest Sunset tephra exposed during amphitheater construction in 2017. In Fig. 4.5.4-1, 1.0 m gives the height of the photographed section. The dipping beds and unclear contacts leave the amount of primary fall unresolved. The 0.5 m in Fig. 4.5.4-2 refers to an organic soil exposure. Keep one [occurrence](archive-sites.json) without a numerical bound. `N/A` here means unmeasured thickness.

Use the mapped amphitheater as an approximate locality. The bounding-box centre of [way 1159013830](https://www.openstreetmap.org/way/1159013830) at 35.3632329° N, 111.5175379° W lies 55 m east of the [Lava Flow Trail trailhead](https://www.openstreetmap.org/node/876569511). The precise excavation face is unknown. Location data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. The Overpass search on 30 December used `[out:json];nwr(35.36,-111.53,35.376,-111.506)[amenity];out center;` and returned one amphitheater.

**Search limits.** The NPS bibliography on p. 148 identifies Anderson’s 2017 fourteen-page stratigraphic report on the amphitheater, held by Flagstaff Area Monuments. Searches for Sunset Crater, Cinder Lake, Wupatki, Anderson, amphitheater, Amos, Wagner, Cinderhill and buried cinders covered the [park publications](https://npshistory.com/publications/sucr/), Internet Archive, Crossref, NASA NTRS, soil series records and a paper collection. No copy of that log or additional dated site depth emerged. The 1976 and 1980 Bateman reports describe variable cinder cover. The [NPS DataStore](https://irma.nps.gov/DataStore/Search/Quick) returned server errors for the SUCR queries “tephra”, “amphitheater” and “Anderson”. OpenAlex rate limits and SoilWeb query failures also prevented a complete index check. Reopen with the amphitheater log or original survey depths.

### East flank profile and park inventory

**31 December 2026 UTC.** One of the 14 typical pedons in the [NRCS and NPS park survey](https://archive.org/download/SunsetCraterAZ2014/SunsetCraterAZ2014.pdf#page=24) revises the earlier exclusion of MU20. At **NRCS-20C**, the field log on pp. 12–13 separates a mostly black, loose, single-grain layer of very gravelly coarse sand (C4) from three overlying mixed horizons. The clear smooth contact at 38 cm is below the granular, rooted C3. The authors record 58% cinders, 5% clay and 5% reddish brown in the colour description. Their box sample (Fig. 5) shows both dark and reddish clasts. None of these percentages converts to a fall thickness.

**Why reconsider the reddish material?** The survey identifies Cinderhill specifically as material ejected onto cone backslopes (p. 110). Fig. 96 identifies this setting in MU20. The authors also describe oxidation at the cone (pp. 108–109). The correction of the swapped UTM labels places this profile on the east side of the cone, away from the red mounds rafted onto the Bonito lava to the north and west (Figs. 84–85). The minor reddish colour on its own is inadequate evidence for rafting here. In contrast the MU22 profile on the lava field is reddish throughout. A separate older weathered soil, as at MU29 and MU30, is absent from the MU20 log.

Use the printed metric interval **38–152 cm**, equivalent to the logged 15–60 inches at survey precision, once as **≥114 cm** of undivided fall. Omit C1–C3 (0–8, 8–18 and 18–38 cm). No original roof, base or individual phase follows. This minimum assumes primary gravel remained in place and the description applies to the full reporting depth. Low runoff and the coarse C4 support that interpretation. The survey records movement of fine material in MU20 (pp. 111–112, 119–120). Rolling clasts on this steep slope, cone growth by avalanching or infill that enlarged C4 could invalidate the bound. Omit the pit to remove those assumptions. As a weaker alternative use ≥12 cm from 38 cm to the 50 cm scale mark visible in Fig. 4. The photograph does not independently confirm 152 cm.

**Position.** Page 12 labels 455144 as northing and 3913487 as easting. Only the reverse is plausible in UTM zone 12N. The same projection as MU21 gives 35.363681° N, 111.493756° W, 822 m from the vent and 1.22 km from the nearest previous fitted pit, NRCS-21C. At the nearest [north tile](terrain.json) post the elevation is 2,162 m and the centred gradient about 62% by the MU21 method. The survey gives 2,103–2,286 m and 15–60%. Allow for trees and slope changes within a post. The distinct MU20 Blackash pedon lies 167 m southeast, at 2,141 m on a gentler slope.

**Survey reconciliation.** Searched the park survey by map unit, UTM location, Blackash, cinders, cumulization, rafted and oxidation. Matched the [Blackash type profile](https://soilseries.sc.egov.usda.gov/OSD_Docs/B/BLACKASH.html) to MU20 by the 5, 18, 41 and 152 cm contacts and NAD83 type location (35°21′46.70″ N, 111°29′32.60″ W), about 20 m from the park coordinate. Count it once. The seven retained logs are MU20 Cinderhill, both MU21 profiles and MU24, 26, 29 and 30. The other seven remain here as field checks. E and N are in metres.

| Unit and printed pages | E, N | Occurrence or inspection |
|---|---|---|
| 20 Blackash, 14–17 | 455285, 3913397 | C4 from 41 to 152 cm includes brown material. Strong wind and slope additions in this soil, no base. |
| 22 Cinderhill, 26–28 | 453378, 3914320 | Reddish C1–C3 to 152 cm on lava near agglutinate mounds. Rafting unresolved. |
| 23 Cumulic Haplustolls, 30–31 | 450097, 3914268 | Playa gravel and sediment without a discrete Sunset layer. |
| 25 Kana’a, 37–41 | 454430, 3915366 | Hummocky wind deposit as discussed above. |
| 27 Lithic Haplofibrists, 47 | 452595, 3913118 | Cinders in rooted A at 8–10 cm on fractured lava. Organic and crack fill do not establish a primary layer. |
| 28 Lithic Ustorthents, 51–52 | 452747, 3913757 | Lava pockets to 36 cm, as above. |
| 28 Blackash, 54–55 | 452761, 33913778 as printed | C3 and C4 at 23–41 and 41–152 cm. Strong redistribution. A duplicated 3 would put the pit near the Lithic Ustorthents but the northing is unresolved. |

DataCite follow-ups combining “Sunset Crater” with tephra or scoria, ceniza or cenizas, and retombées timed out. The [receipt](prairie-provenance.json) lists the original file hashes and pre-review inputs. A longer pit log, evidence of lateral transport or contacts distinguishing cone debris from primary cinders would warrant revisiting C4.

### Wupatki upland pits · 27 December 2026 UTC

The [2015 NRCS and NPS survey](https://archive.org/details/usda-soil-survey-of-wupatki-national-monument-arizona) describes **27 distinct typical pedons in 22 map units**. Most fieldwork was complete by 2012. The [survey ledger](wupatki-pedons.csv) reconciles all 27 printed UTM positions, with one decision per exposure. Three enter the station register. The other 24 remain in the search ledger because transport, source mixing or the lack of a discrete ash layer precludes a local primary reading.

The park survey identifies fresh black material as Sunset tephra, oxidized red cinders as Doney material, and older carbonate-coated cinders in Big Hawk Valley (pp. 219–220 and 244, Fig. 246). It specifically relates volcanic upland cover to Sunset (pp. 167–168) and names Sunset above the Kaibab Limestone (p. 238, Fig. 240). This is a field correlation at the landscape scale. There is no independent date or chemical analysis at these three pits. Use the metric depths printed alongside 0–1 inch, following the earlier pedon convention.

| Map unit and pages | Zone 12N east, north (m) | Preserved cap and lower contact | Nearest previous fitted station |
|---|---|---|---|
| 103 Flaco, pp. 32–37 | 451999, 3933159 | Black C1, 0–3 cm, 60% cinders, abrupt smooth base on C2 with 17% clay. The summary calls it C and gives the same 3 cm. | H38 at 4.01 km |
| 104 Flaco, pp. 40–44 | 456474, 3933159 | Black C1, 0–3 cm, 20% cinders and 20% stones, clear smooth contact with brown C2. | H31 at 1.89 km |
| 115 Peshlaki, pp. 120–124 | 459137, 3933788 | Very dark gray C, 0–3 cm, 65% cinders, abrupt smooth contact on brown carbonate-bearing Bk. Fig. 128 also shows the contrast. | H24 at 2.15 km |

Use NAD83 as on the survey sheets and convert as for MU29–30. The identical Flaco northings accompany different eastings 4.475 km apart, different slopes and contrasting sediment. Keep both. The [Peshlaki series](https://soilseries.sc.egov.usda.gov/OSD_Docs/P/PESHLAKI.html) repeats the same horizons at 35°32′48.8″ N, 111°27′03.0″ W, within 2 m of MU115. Count once. Its 18 cm refers to bedrock. Neither the remaining Bk nor the Flaco C2 horizons have a secure primary depth despite cinders in each.

These three undivided distal minima assume that local surface remnants have lost at least as much bulk as they gained. Wind winnowing and sheet wash can remove fines. Added sediment, slope concentration, trapping in the level MU103 surface (Fig. 234) and stones in MU104 can invalidate the transfer. No phase assignment to U1–U5, intervening beds or waning fall is possible. Treat each as partial. Omission removes the transfer assumption. A nearby comparison is the 2 cm C1 at MU120 (pp. 153–154). Its high runoff on the toeslope below older lava, the fault-bounded valley fill and possible transport into that low make a minimum unreliable. The Miburn and Heiser dunes represent substantial later wind deposition (pp. 220–223). Neither park-wide 5–10 cm nor soil-series ranges enter as readings.

Searches for Sunset Crater, Wupatki, Cinder Lake, ash cores, the 1064 and 1085 dates, and `ceniza del volcán Sunset Crater` covered the [park bibliography](https://npshistory.com/publications/wupa/), Internet Archive, official Arizona soil series, Crossref and a paper collection. OpenAlex rate limiting and USGS catalogue access prevented complete query returns. The [1971 soil and range survey](https://archive.org/details/soilsurveyranges00depa) text search supplied no additional Sunset-specific section. The [SoilWeb](https://github.com/ncss-tech/SoilWeb-data/tree/main/files) search used the soil series, parent material and MLRA indices identified in the [Oregon survey](../Mazama/PAULINA.md#search-and-reproducibility--27-december-2026-utc). It covered 26 Arizona series on volcanic parent materials in MLRAs 35, 38 and 39 and four more with ashy or cindery classifications. Twenty-nine descriptions were accessible. The Kana’a type description was unavailable in that search. The [recheck](#three-kanaa-profiles-north-and-northeast-of-the-vent) resolves it. The NRCS search linked Peshlaki to the park survey. The Blackash and Cinderhill type sections extend to 152 cm in tephra without establishing a primary base. The earlier Wupatki and Wukoki exclusions stand. No new primary measurement emerged for the H pits without recorded tephra or the missing Alfano unit depths. Reopen the other upland remnants with direct evidence separating fallout from subsequent transport. [Survey and profile hashes](prairie-provenance.json) identify the original files.

### Transect of measured columns

[Pasdeloup et al. (2026)](https://doi.org/10.1007/s00445-026-02042-z) · [Figure 1c](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_Fig1_HTML.jpg) · [Figure 2](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_Fig2_HTML.png) · [Figure 4a](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_Fig4_HTML.png) · [Sampling workbook](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_MOESM1_ESM.xlsx) · [Second supplement](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_MOESM2_ESM.pdf)

**30 December 2026 UTC.** In the [full article](https://doi.org/10.1007/s00445-026-02042-z), p. 3 reports primary totals and p. 5 gives the caption to Fig. 2 on p. 4. The caption explicitly excludes upper ash and reworked cover from the overview. The text on pp. 8 and 10 gives individual thicknesses for three pits. [Fig. 5](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-02042-z/MediaObjects/445_2026_2042_Fig5_HTML.png), p. 9, shows their substrates and distinguishes primary fall from remobilized deposits. These three panels have different vertical scales. Use the text for depths and the panels for stratigraphic identity. No new depth is scaled from a drawing.

| Pit | Earlier Fig. 2 sum, cm | Printed I, II, III, IV, V in cm | Adopted local total and partition |
|---|---:|---|---|
| SC006 | 70 | 8, 10, 12, 12, 28 | **84 cm**. The remaining 14 cm covers ii–iii, iii–iv and upper ash together. |
| SC012 | 27 | 5, 5, 8, 5, 4 | **29 cm**. The remaining 2 cm covers ii–iii, iii–iv and iv–v together. |
| SC039 | 10 | 1, 2.5, 3, 2.5, 1.5 | **10.5 cm**. No intervening ash. The sum rounds to the authors’ 11 cm. |

At SC006 the overview sum happens to equal the sum of the five textual readings. They measure different packages. The 12 cm for IV includes its internal ashy part. Count it once. The 0.84 m primary total explicitly includes some upper ash. The detail log shows it between V and the rooted, reworked proto-soil. At SC012 no well-preserved upper ash is reported. The primary stack ends at V below the proto-soil. The authors name all three interbeds, including the thin iv–v bed missing from the earlier partition. At SC039 stop immediately below the remobilized tephra. The overlying proto-soil and lag also lie outside the measured fall.

The two `phase_subset` rows are differences within their respective pits. Membership follows the field descriptions. The 14 and 2 cm estimates depend on additivity and rounding of the printed totals and units. They are neither direct measurements of an individual interbed nor independent checks on the totals. The last row in each partition groups several stratigraphic positions. Never spread this residual among the individual beds. The aggregate and the five main units exhaust the local primary total. Counting only the main units gives the weaker partial constraints ≥70 and ≥27 cm, respectively. This also tests the effect of excluding upper ash and all unallocated interbeds.

**Five incomplete logs.** The caption states that SC034 alone failed to reach the base of I. This specific exception supersedes the general paleosol excavation description on p. 3. The authors describe I and II as over 20 cm thick (discussion of thinning). Keep the scaled exposed 22.5 cm as a minimum for I, and the scaled 22 cm for II. The section contributes ≥202 cm. SC001 reaches lava, SC014, SC028 and SC029 reach paleosol. Their I–V logs give ≥89, ≥24.5, ≥19 and ≥20 cm. The overview omits the upper ash by design and gives no whole-stack primary total or intact roof at these four pits. No additional positive depth is assumed. Wind redistribution could both remove and concentrate material, especially the upper part of V (pp. 6–8). These lower bounds assume no net thickening of the logged primary package. Test omission of the five logs if that assumption fails. SC007 still lacks a log.

**Identity and search.** ESM1 `Sampling` rows 2–13, 14–20 and 21–25 give one UTM pair each for SC006, SC012 and SC039 on 13, 14 and 27 September 2022. Their 12, 7 and 5 samples match the pit counts on p. 3. Vertical positions are sample heights. The [crosswalk](columns.csv) preserves the original `units` and `cm` for all eight columns. Only `adopted_units` and `adopted_cm` define the current disjoint rows. A leading `>` identifies an open base, and `primary_cm_as_printed` preserves the three field totals. The [receipt](prairie-provenance.json) identifies the article, figures, supplements and inputs by SHA-256. No publisher images are redistributed.

Searches for `Sunset Crater tephra Amos`, `Sunset Crater Wagner tephra`, `upper ash`, SC identifiers, Wupatki and the 1064 and 1085 eruptions covered OpenAlex, Crossref, Internet Archive, Arizona repositories, park reports and a paper collection. The publisher’s full text resolved the thicknesses missing from the sample workbook. The Hooten & Ort compilation and earlier Wupatki survey repeat previously logged material. Searches of the Arizona repositories did not recover a separate Amos or Wagner pit register. Additional `retombées` and `depósitos ceniza` queries hit rate limits. Reopen the five partial SC records with complete field notebooks, particularly a basal contact at SC034 or thicknesses above V.

Read Figure 2 (1200 × 1502) at the left edge of each column, carrying the adjacent horizontal contacts across the log. Starting with the base at row 1449 and 2 m at row 25, a contact at row `y` lies `200 × (1449 − y) / 1424` cm above the base. Round heights to the nearest half centimetre before taking successive differences, so they telescope back to the measured top. SC006 begins at 1449 and ends at 950, giving 70 cm. The [eight contact lists](columns.csv) preserve the heights needed to check the 52 components. The 0.5 cm increment is a reading convention. Line thickness, scale drift and the sediment contacts impose larger uncertainties. The metre tick near 759 provides a second calibration. The IV graphs in Figure 4a suggest roughly 74.5, 19 and 13 cm at SC034, SC001 and SC006 versus 70.5, 18.5 and 12 from Figure 2. Test this difference without splicing overlapping graphs into the sections.

## Preservation by physical section

`SectionCompleteness` records evidence for the entire local primary stack. `ThicknessCompleteness` records the reading of one bed or package. The two fields answer different questions. The [phase register](../../inputs/sunset-crater-1085-phases.csv) repeats one section decision across its disjoint components and contains no additional sum rows.

| Evidence | Decision | Sections | Reason |
|---|---|---:|---|
| SC006, SC012, SC039 | complete | 3 | The authors identify the primary totals at the three sampled pits and separate the overlying remobilized material in Fig. 5. |
| SC034 | partial | 1 | Fig. 2 caption explicitly records the unseen base of I. |
| SC001, SC014, SC028, SC029 | partial | 4 | The substrate is known. Fig. 2 covers I–V only, with no direct control on primary upper ash at the roof. |
| T sites other than T30 and T45 | partial | 47 | SM3 supplies only selected unit depths. The sums cover that subset. Neither a dash nor a blank establishes non-deposition. |
| T30, T45 | partial | 2 | SM3 measures all five main units but gives no base or roof description and no record of intervening or terminal beds at either site. |
| H pits with tephra, including H14 | partial | 30 | Hooten & Ort describe residual accumulations and explicitly limit the interpretation to preserved minima. Almost all pits reach basal clay. Soil cover, roots through the roof, exposed tops and wind stripping preclude treating the observed package as an intact original column. |
| D-060904, D-1609 | partial | 2 | The preserved primary thicknesses are minima under chapter 6, p. 83. Neither the bedded interval nor the boundary with wind cover proves an intact roof. |
| NRCS-20C, NRCS-21C | partial | 2 | Only C4 supports a lower bound. The upper soil horizons are mixed and the base remains unseen. |
| NRCS-21, NRCS-24, NRCS-26 | partial | 3 | Black cinders continue to the reporting depth. No basal contact is identified. |
| NRCS-29, NRCS-30 | partial | 2 | Cinders end at the older soil. The rooted surface records neither the original top nor the individual falls. |
| NRCS-103, NRCS-104, NRCS-115 | partial | 3 | Only the dark surficial cap has an assignable thickness. Wind stripping and mixing cannot be quantified. |
| AA–AJ | partial | 10 | The reprinted Amos totals give neither the original pit contacts nor a station-specific description of erosion. Retain the compilation’s conservative minimum without transferring a neighbouring pit’s preservation history. |

The 3 complete and 106 partial sections contribute 17 and 220 phase readings respectively. Completeness concerns the preserved local sequence. Even the detailed logs cannot exclude erosion before burial.

## Station maps

[Original 124-location register and enlargements](register.png) · [T ledger](stations.csv) · [H, A, Appendix D, NRCS and amphitheater ledger](pits.csv) · [SC ledger](columns.csv)

![Numbered station locations, enlarged groups and sampling controls](register.png)

The register is a new drawing of the factual picks. Open the original plates above to inspect labels and contacts. Coordinates in each source start at the top left pixel centre (0, 0) and increase right and down. Six decimals allow replay and do not imply GPS accuracy. Longitude is negative west. Use WGS84 and UTM zone 12N (EPSG 32612), treating unstated datums as approximate.

**A.** Extract the native SM2 image with `pdfimages -f 4 -l 4 -j supp.pdf sm`. The 1071 × 1645 JPEG contains two panels. Use the upper T station map only. Dot centres span several pixels at approximately 43 m per pixel. Fit a planar affine transform by ordinary least squares to SM1 UTM positions, excluding the two gross discrepancies described below. The 65 controls give, in metres,

```text
E = 435562.431 + 43.251416 x −  0.013278 y
N = 3933451.78 −  0.209331 x − 43.694573 y
```

The fitted median and maximum offsets from the rounded table are 394 and 702 m. Leaving each control out in turn gives 423 m median and 768 m maximum at T21. The unused crater centre (439, 454) lies 220 m from the vent reference. All T dots are inside the control hull. The remaining 65 tabulated pairs agree within 0.006° per axis. Keep unique table positions. Split the 14 stations sharing rounded pairs using their individual dots, including three without depths.

| ID | SM1 latitude and west longitude | SM2 centre | Recovered longitude and latitude | Difference |
|---|---|---|---|---:|
| T23 | 35.29, 111.41 | 494, 641 | −111.473777, 35.290302 | 5802 m |
| T37 | 35.24, 111.49 | 461, 618 | −111.489525, 35.299364 | 6586 m |

T23 falls between T22 and T24, and T37 lies just east of T38. The printed pair for each would move it away from that clear neighbourhood. Retain the dots for both. T04 and T05 illustrate a different problem. Both print as 35.27 N, 111.40 W, yet their named marks sit 18 pixels apart. Keep separate 17 and 18 cm minima.

**B.** Table 7.1 (1903 × 2388) gives degrees and decimal minutes. For H14, `35 + 27.07/60` and `−111 − 28.30/60` give 35.451167 N and 111.471667 W. Read H19’s missing minute sign consistently with the column and F’s `98.0.` as 98.0 cm. Compare with Figure 7.1 (1737 × 2635 resized to 791 × 1200 for the ledger picks) and the northern enlargement in Figure 7.3 (1302 × 1145). Table values govern throughout. The approximate check uses the crater at (254, 735) and 22 pixels/km east and up. H24 and H36 differ by about a kilometre, H18 and H20 have offsets, the western D/E symbols are uncertain and H27 has no clear matching marker. The northern non-detections are clearer in Figure 7.3. No plotted contour supplies a station or a thickness.

**C.** Use ESM1 UTM pairs for SC006, SC012 and SC039. Their distances from the central vent are 12.50, 15.56 and 22.55 km, compared with 12.52, 15.79 and 22.57 km in Figure 2. For the five other measured sections use their own Figure 2 distances with the directions in Figure 1c (1200 × 890). With the crater fixed at (161, 666), the three control sites give separate least-squares scales of 49.764 m/pixel east and 61.354 north. The horizontal scale bar gives about 49.6. Treat the map as stretched. Multiply the vector `(x − 161, 666 − y)` by those respective scales, normalize to the printed distance and add to the projected vent. For SC034 the vector (48, 12) gives 2.48 km toward the east-northeast and the approximate point −111.476730, 35.370859. SC007 uses the unscaled range from the map. No independent station validates this calibration. SC034 lies north of the vent and outside the transect controls. Marker widths and the control discrepancies imply uncertainty of at least hundreds of metres.

The [terrain receipt](terrain.json) records the Copernicus GLO-30 source, licence, required credit, crops and hashes. Local observation plates use 1″ relief, the wider frame uses 3″ and the regional locators use ETOPO. The receipt’s redistribution terms apply to the derived grids and relief. The case is inland. No coastline substitution is needed.

## Field search and exclusions

On 23 December 2026 I checked source and receiving records for **Sunset Crater Volcano**, **San Francisco Volcanic Field**, Palatsmo, Ha Gudní Káá, Flagstaff, Bonito, Kana’a, Cinder Hills, the U.S. 89 corridor, Wupatki and Grand Falls. I searched in English for tephra thickness, scoria pits, profiles, ash layers, isopachs, sampling tables, supplementary material and specific T and SC codes. I also searched in Spanish for `erupción volcán Sunset Crater ceniza escoria espesor depósitos sondeos lago sedimentos sitios arqueológicos` and in French for `épaisseur unités dépôts retombées échantillonnage fragmentation thèse`. The source and receiving regions are both in Arizona. [NPS names](https://home.nps.gov/sucr/learn/historyculture/people.htm) help locate local accounts.

* The GSA supplement, the archaeological field report and the 2026 logs are the station sources used here. I checked the author archive, the Geneva record, university and thesis searches, the publisher’s supporting files and accessible library holdings for original station tables. Amos’s 1986 master’s thesis remains a priority for the southern survey. The Arizona university searches for Amos and Wagner (2016) did not yield another accessible depth register. Reopen the map positions if field coordinates or a fuller section table appear. Do not turn the southern Amos contours reproduced by Hooten & Ort into extra measurements.
* The [Wupatki cinder study](https://wnpa.org/sites/default/files/2025-05/WUPA-Research-2000-10-Origin-of-Cinders-in-Wupatki-National-Monument.pdf) and chapter 7’s 5–10 cm regional interpretation are not additional pits. The Wupatki Visitor Center and Citadel Ruin ranges summarize nearby sampling. No separate depth was recovered at the Homestead exposure (NA 181). South of SP Crater the 0–8 cm bed changes within centimetres and is interpreted as reworked channel material. No assignment to missing number 37 is justified. Distinguish other local cinders including Doney Crater.
* [Berlin, Salas & Geib (1990)](https://npshistory.com/publications/sucr/jfa-v17-1990.pdf) report altered agricultural ridges, mounds and lee accumulations. The less-than-10 cm undisturbed cover is a description of open areas without an individual section. [Ort et al. (2008)](https://musnaz.org/wp-content/uploads/2019/02/Ort-et-al.-JVGR-2008-Sunset-Little-Springs.pdf), p. 367, describe wind redistribution at Grand Falls. Do not assign the 5 cm depth to primary fall or use the much older Merriam parent material. The [tree-ring pilot study](https://www.academia.edu/11904663/A_D_1064_A_Pilot_study_of_Archaeological_Tree_Ring_Samples_to_Search_for_Visible_Evidence_of_the_Eruption_of_Sunset_Crater_Volcano) uses mapped depth classes. These are not new field stations.
* I traced lake cores, dry-lake deposits, bog and pollen studies, wells and borehole records around Mormon Lake, Cinder Lake, the Little Colorado, the Grand Canyon and [Barringer Meteor Crater, chapter 14](https://www.lpi.usra.edu/publications/books/barringer_crater_guidebook/chapter_14.pdf). The latter identifies competing sources for two thin deposits. Burial about 0.3 m below the surface is not a bed thickness. I found no attributable section with a recoverable depth and station there. No marine cruise or ODP/IODP hole entered this inland survey. Farther searches would benefit most from original distal pit logs or ash chemistry with a measured section.

### Cinders at 41 U.S. 89 archaeological sites

Elson & Swartz (2006), *Sunset Crater Archaeology*, Anthropological Papers 30, [part 1](https://www.academia.edu/11685816/Sunset_Crater_Archaeology_The_History_of_a_Volcanic_Landscape_Introduction_and_Site_Descriptions_Part_1) and [part 2](https://www.academia.edu/11685897/Sunset_Crater_Archaeology_The_History_of_a_Volcanic_Landscape_Introduction_and_Site_Descriptions_Part_2), report Sunset Crater cinders at **all 41** sites north of Flagstaff. The abstracts derive the 5–50 cm range from the project isopach map. The following occurrence register uses the Museum of Northern Arizona site numbers in part 1, Table 1.1. Keep the sites distinct from the measured pits above. No separate thickness or new fitting weight follows from that range.

| Elevation zone | NA numbers in survey order |
| --- | --- |
| 1 | 25767, 25766 |
| 2 | 25775, 25764, 25762, 420, 181, 25777, 25756, 25755, 25769, 25770, 25949 |
| 3 | 18630, 18625, 25754, 25776, 18621, 25771, 25772, 21131, 18680 |
| 4 | 860, 21087, 25996, 25753, 25752, 25751, 21104, 21089, 21090 |
| 5 | 21103, 25773, 18417, 25774, 20700, 25779, 25780, 21092, 19007, 21091 |

Part 1, Tables 2.4–2.6, describe soil horizons at Homestead (NA 181, trench 1), Deadman’s Edge (420, trench 2) and Full House (21091, trench 3). The logs do not isolate the Sunset fall. Full House lies over an older Tappan cinder deposit. At Lenox Park (20700, trench 5), Sunset cinders locally separate A and C horizons near the northern end, **about 30 cm below the surface** (Tables 2.7–2.8, Fig. 2.15 and accompanying text). This measures burial. Older cinders underlie the buried soil, and runoff supplied sediment at the southern end. Neither the soil intervals nor the total depth to older cinders bounds the Sunset layer.

## Rechecking the readings

This is a same-reader cross-check of the source tables, symbols and logs. I inspected the original rows and figures at magnification, compared the table text with the image and rechecked the contested pairs and contact sequences against neighbouring labels or the secondary plots. The independent accuracy of the assignments remains untested. The [receipt](prairie-provenance.json) identifies the source bytes and the retained numerical records. Study images, supplements and private access links stay outside Git. The drawings and ledgers reproduce the station evidence without republishing the plates.

To see every pick on a privately obtained copy of the images, run the following from the repository root with `SOURCE` set to a private directory containing the named originals and the extracted JPEG. This writes only into that directory. The unmarked pixel crops preserve the original line work. Each number on the companion page uses the ID in the adjacent CSV.

```python
import csv, os
from pathlib import Path
from PIL import Image, ImageDraw

source = Path(os.environ["SOURCE"])
audit = Path("data/audits/sunset-crater-1085")
for table, name, xkey, ykey in [
    ("stations", "sm-000.jpg", "SM2_x", "SM2_y"),
    ("pits", "figure_092.jpg", "map_x", "map_y"),
    ("columns", "445_2026_2042_Fig1_HTML.jpg", "map_x", "map_y"),
]:
    raw = Image.open(source / name).convert("RGB")
    view = raw.copy()
    pen = ImageDraw.Draw(view)
    with (audit / (table + ".csv")).open() as stream:
        for row in csv.DictReader(stream):
            if not row[xkey]:
                continue
            key = row["SectionID"]
            x, y = int(row[xkey]), int(row[ykey])
            if table == "pits":
                x = round((x + .5) * raw.width / 791 - .5)
                y = round((y + .5) * raw.height / 1200 - .5)
            box = (x - 46, y - 40, x + 47, y + 41)
            raw.crop(box).resize((558, 486), Image.Resampling.NEAREST).save(source / (key + ".png"))
            pen.ellipse((x-6, y-6, x+6, y+6), outline="red", width=1)
            pen.text((x+6, y-12), key, fill="red", stroke_width=1, stroke_fill="white")
    view.save(source / (table + "-overlay.png"))
logs = Image.open(source / "445_2026_2042_Fig2_HTML.png").convert("RGB")
marked = logs.copy()
pen = ImageDraw.Draw(marked)
with (audit / "columns.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["contacts_y"]:
            x = int(row["left_x"])
            for y in map(int, row["contacts_y"].split()):
                pen.line((x-16, y, x-2, y), fill="red", width=2)
            logs.crop((x-18, 0, x+94, logs.height)).save(source / (row["SectionID"] + "-log.png"))
marked.save(source / "contacts.png")
```

`python -m pytest -q tests/test_minimum_fitting.py -k sunset` replays the station transform, minutes, UTM controls, log arithmetic, phase identities, joins, archive split and file digests. `python -m benchmarks.minimum_fit_inputs --bed-sums sunset-crater-1085` checks the declared sums and derived fitting bytes.

## Earlier 104-site pit sensitivity · 30 December 2026

Before the three Kana’a additions, with section SPS, Single changes from 0.675 to 0.665 km³ and Joint from 0.449 to 0.494. The small net Single change masks a shift in extrapolation from 0.183 to 0.368 km³. Only three complete sections constrain its scale. The two grouped residuals supply no independent thickness for UpperAsh or a given intervening fall.

Holding the other inputs and settings fixed, omitting the two residuals and treating SC006 and SC012 as partial gives 0.701 and 0.527 km³ respectively. Assuming intact roofs at SC001, SC014, SC028 and SC029 gives 0.692 and 0.462. Also forcing SC034 complete at the exposed base gives 0.678 and 0.453. The latter is a historical comparison contradicted by the log.

For the same three measured sections and current spatial blocks, mean absolute log error shifts from 0.737 to 0.591 for Single and 0.512 to 0.548 for Joint. For the 96 common minima the corresponding violations change from 0.174 to 0.151 and 2.014 to 1.946. The outer 21 common minima worsen for Single (0.087 to 0.131). The joint field still underpredicts many lower bounds. Do not use the change from eight measured sites to three as a measure of improvement.

## Earlier survey sensitivity · 27 December 2026

The three additional preserved minima lower the published Steered Phase Shapes estimate from 0.4325 to **0.4142 km³**. The field gives 2.81, 4.57 and 5.00 cm at NRCS-103, 104 and 115. The 3 cm minima enter the fit as points. The diagnostic estimate shifts from 0.4323 to 0.4140 km³. Omitting the three new pits individually gives 0.4145, 0.4186 and 0.4224 km³ in survey order.

[Measured geographic loss](../../../eruptions/sunset-crater-1085/results/steered-phase-shapes/README.md) improves from 1.053 to 1.032. Quadrant loss rises from 1.145 to 1.194 and distal loss from 0.783 to 0.843. Only eight sites give exact thicknesses.

Diagnostic refits use the same SPS policy and segmented thinning on 1,440 angles and 385 radii. They test sensitivity to field choices. Survey revisions can also change the holdout groups. Lower loss is better.

## Earlier 101-site survey with the first two soil profiles

The volume changes from 0.69798 to **0.69784 km³**. Exploratory regional-flanks fits omitting NRCS-29 and NRCS-30 in turn give 0.6993 and 0.6953 km³. Geographic measured loss increases from 0.688 to 0.909 across just eight beds. The new sites are minima. T05 joins the outer holdout, which retains five measurements.

## Sensitivity and holdouts

The following checks describe the earlier 97-site survey before the Appendix D and soil survey additions. The [current case](../../../eruptions/sunset-crater-1085/README.md) reports the 109-site fit.

[Diagnostic fits](sensitivity.csv) · [Fold scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/b792e3cea973597f99f1ccfe86d644686d669498/eruptions/sunset-crater-1085/results/angular-reach+gap-thinning/folds.csv) · [Station predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/b792e3cea973597f99f1ccfe86d644686d669498/eruptions/sunset-crater-1085/results/angular-reach+gap-thinning/sites.csv)

The median surface integrates to **0.6989 km³** of bulk airfall. The standard transport-trend and gap-thinning fits agree at the reported precision. The gap correction is inactive here and on every holdout. The smooth-narrow comparison integrates to 0.6007 km³. Pointwise quartile surfaces for the standard fit give 0.467 and 1.273 km³, without a joint volume interval.

All five displayed loops extend farthest at 105°. In the full view the 8 cm loop reaches 25.7 km. It encloses every site reporting at least 8 cm and misses only H36 and H38, both thinner. The archive probes predict 7.3–27.5 cm at seven pits with no recorded deposit. The outline therefore extends too readily into the western and northern gaps if those pits retained their original surface. Neither a field absence nor a numerical ceiling can be inferred after removal.

The intermediate 16, 32 and 64 cm lines miss 3 of 76, 6 of 43 and 11 of 23 eligible records respectively. At SC001 and SC006 the median gives 45 and 35 cm against about 89 and 70 cm. In the close view the 128 cm loop reaches 5.1 km and contains SC034 alone. At Amos H, T42 and T55 the median gives 102, 97 and 43 cm against minima of 300, 263 and 173 cm. Overall 43 of 89 minima exceed the interpolated median. The 230 cm peak 0.97 km from the vent lies inside the nearest station radius. A smooth surface cannot reproduce all the thick local accumulations. Use the higher resolution observation atlas to locate the stations on the cone and nearby ridges. The standard fit plates use coarser regional relief.

The 49.3° unsampled sector clockwise from 294.5° contributes 10.0% of bulk volume. Integrating the signed grid with `benchmarks.wrapped_angular.survey_extent.case_result` gives 64.1% outside the convex hull and 47.4% beyond the farthest station (23.44 km). The exponential, power-law and Weibull fits give 0.366, 14.743 and 0.402 km³. The extreme power-law tail has no distal field support. Alfano SM10 illustrates the effect of the chosen distal limit. Its total-deposit power law gives 0.82 to 2.27 km³ for limits from 60 to 500 km, while summing the separate unit models gives 0.74 to 2.68 km³. Those contours share field evidence with this study. The authors’ 0.24 km³ dense-rock tephra equivalent uses a different volume convention. Their estimate for the final intermittent deposits is below 0.01 km³ dense rock. Neither number was converted to local depth.

The geographic, quadrant and outer-distance tests have measured negative log scores of 0.891, 0.867 and 0.615 and minimum exceedance losses of 1.008, 0.881 and 1.059. All eight, eight and five held-out measurements fall inside nominal 95% intervals. In both four-fold designs a single fold contains seven of the eight measurements. Two folds contain only minima. Coverage therefore says little about other bearings. The tests are development comparisons with fixed splits across methods.

The 43 diagnostic runs vary the field interpretation without retuning the model. Start from the reported CSV, apply only the named change, rebuild point-at-minimum fitting bytes and refit the accelerated gap-thinning model. For the diagnostic integral use `sample_field(Median(fit), data, latitude, n_angles=60)` with 193 radii and `within_cells` at 1, 2 and 5 cm. The last five columns report direct medians at the vent and 1 km along each cardinal axis. The lower resolution reference is 0.6988 km³. All 43 fits pass their numerical checks. These perturbations test sensitivity. They do not define probability intervals.

* Using both disputed SM1 positions raises the estimate to 0.820 km³ and expands the 1 cm area from 8,490 to 10,933 km². Dropping the pair gives 0.701 km³. Locating every T site at its dot gives 0.698 km³. Dropping the eleven fitted T sites with shared rounded coordinates gives 0.686 km³.
* Omitting the H survey reduces the estimate to 0.552 km³. Omitting H36 and H38 together gives 0.656 km³, while removing all ten Amos readings gives 0.703 km³. Omitting the T series gives 0.744 km³. Removing the three largest minima together gives 0.690 km³. The thin northern sector has more leverage over volume than those extreme peaks.
* Withholding one SC profile at a time gives 0.674–0.710 km³. Dropping all eight gives 0.620 km³. Switching to equal horizontal and vertical map scales gives 0.697 km³. Using the metre tick gives 0.704 km³, and substituting the Figure 4a thickness differences gives 0.700 km³. Removing the interbeds gives 0.691 km³. Reclassifying all eight logs as minima leaves the point fit unchanged by design. With no measured sites left, measured holdout coverage would be undefined.
