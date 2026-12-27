# Ōruanui fallout across Aotearoa and the southwest Pacific

The [reconstruction](../../../eruptions/taupo-oruanui/README.md) uses **52 sections** from the Ōruanui supereruption of Taupō. It covers Wilson’s fall units 1–10 and the undivided distal Kawakawa Tephra (KOT). This is a separate event from the [232 CE eruption](../../../eruptions/taupo-232/README.md). New Zealand previously had only that younger catalogue entry.

**The 186.8 km³ estimate depends strongly on preservation.** Removing the 19 marine records gives 516.9 km³. The map also misses the thick eastern fall. Use this as a model of the preserved record. Wilson’s estimate of about 430 km³ incorporates restored sections. Neither quantity includes the volume of ground-hugging currents.

[Reported totals](../../inputs/taupo-oruanui-reported.csv) · [Fitting values](../../inputs/taupo-oruanui-fitting.csv) · [157 phase readings](../../inputs/taupo-oruanui-phases.csv) · [Checksums](provenance.json) · [77 fits](sensitivity.csv)

## Which deposits count?

[Wilson (2001)](https://doi.org/10.1016/S0377-0273%2801%2900239-6), pp. 136–149, describes ten explosive phases. We use his units, including the opening pumice, the complex early wet falls, the widespread late beds and the final fine ash. F10 includes ash lofted above pyroclastic currents and deposited through the air. Exclude the currents themselves, ignimbrite, the gravel-hosted reworked F1 at S18/940427 and mixed material where a fall thickness cannot be isolated. The older 26.5 ka title and the older marine radiocarbon age refer to the same marker. Use c. 25.6 cal ka BP following [Dunbar et al. (2017)](https://doi.org/10.1038/s41598-017-11758-0), p. 1 (25,580 ± 258 cal yr BP).

Each of the **31 complete** and **21 partial** sections contributes once. The reported input contains 28 point readings, two ranges, one ceiling and 21 minima. The fitting copy places minima at their preserved values. Holdout scoring retains the original qualifiers. A completed local bed can lack units deposited elsewhere. No absent or obscured unit receives a thickness. The late phase hiatus and frequent loss of F10 make a regional restoration especially uncertain.

## Land sections and contacts

[Section register](sections.csv) · [Pixel readings](contacts.csv)

Wilson’s Fig. 4, pp. 138–139, supplies 27 numbered sections, all represented here. The two arms a′ and a″ share 2054 and 1734. We call that stem a. Use the b log for 1288 and 2014 and the c log for 2655. The repeat depictions are checks only. For example 2014 spans 121 and 121.5 pixels in a″ and b. At 2655 the different scales give about 19 cm in both. These are explicit locality matches with **zero coordinate offset**. The section numbers determine identity without a map overlay. No thickness came from reading between contours, fitting the lines between columns or restoring the 9–10 contact to a fixed fraction.

* Read the native 938 × 1569 pixel image on PDF page 7, origin upper left, y increasing down. The register gives column centres and successive contact picks. Use each local bar in mm. For equivalent bars drawn at the same scale use a common length near the centre of the measured span, e.g. 37 px for 36–38 px bars marked 200 mm. Check the 20 mm bar at 2653 and the 500 mm bars at 1288 and 2623. A one-pixel error can mean about 1 to 11 mm. Contact rounding, line width and lateral changes make thin readings particularly approximate.
* For each retained interval take (base − top) × bar mm / bar pixels / 10. Combine repeated pieces of the same unit before rounding to 0.1 cm, then sum once per section. X marks grey ignimbrite, M marks excluded mixed or unresolved material. A question mark denotes a tentative correlation and an exclamation mark a minimum for that bed. A plus joins units measured together. Trace beds without a defensible internal width stay grouped. Uncertain ties remain in the total but cannot independently fix a phase map.
* F3 changes facies within about 30–40 km of the source (pp. 138–140). Omit the large proximal F3 intervals at 1288 and 2623, and the possible equivalent at 1996, even where drawn white. At 1288 the grey interval above F3 is consistent with the reported 65 cm of current deposits. At 2623 Fig. 5a documents loss of F2. The thin white interval tied to F4 is tentative given the eastern facies discussion on p. 144. At 1663 (47 km), keep the discrete F3 and lower white beds but stop within the banded upper succession.
* Infer a complete local sequence where the section spans the basal beds through a substantial F10 without an identified preservation break, including the South and Chatham Island sections described on pp. 140 and 149. The northern and eastern assignments are less secure. Use partial for mixed or interrupted stacks, selected views, sections ending before F10, and suspected upper truncation. At 1893, 2111, 2259 and 2653 the short cap over the thicker preceding bed supports a conservative minimum. The combined upper interval at 2694 has uncertain preservation. A thin cap alone does not prove erosion, especially in the northwest where F10 dispersal waned. The notes record these judgments.

### Five additional sections in Fig. 5

Use the printed bars, coin or tape on the same face. These widths have extra uncertainty from perspective and gradational contacts. To replay the pixel ledger, render the following rectangles in PDF points from the top left using PyMuPDF, with the listed linear scale. Crop offsets are pixels after rendering. For the horizontal tapes and coin assume locally equal horizontal and vertical scale.

| Panel and site | PDF page, rectangle, scale, offset | Reading and preservation |
|---|---|---|
| b · 2736 | 9, (45,273,268,460), 3.4× | 23 mm coin. Omit the bracketed influx of F3-like material at y 325–399. The two remaining F2 parts yield one minimum. |
| d · 2687 | 9, (55,465,236,672), 3.7× | 15 cm bar. Palaeosol to F8 bracket only. Read 3+4 together. |
| f · 2007 | 10, (49,79,251,354), 4×, resize to 637 × 861 | Use the tape pitch on the full view transferred to the labelled crop (about 468 pixels for 30 cm). The photograph cuts F8. |
| i · 1732 | 10, (82,81,490,634), 3.2×, offset (600,730) | Vertical metric tape. Palaeosol, trace 5, graded 9 and upper 10. Colour change near top approximate. |
| j · 2037 | Same as i | Ten inch divisions span about 582 px. Use the dotted contact and upper and lower peat boundaries near the F5 arrow. Group 5+9. The authors checked the subtle 9–10 break in the field. |

Panels a, g and h revisit 2623, 1210 and 2644. Use g and h to identify thin basal packages. Panel c shows the underside at 2147 and e a loose fragment from 1624. Neither brackets a bed thickness. The other photographs of currents and grain-size samples do not supply additional complete airfall widths.

### Positions

Use the virtual source T18/630660 from p. 136 and Fig. 1 (175.911212° E, 38.772994° S). Read the six-figure NZMS 260 references to 100 m. Follow [LINZ map reference conversion](https://github.com/linz/liblinz-geodetic-perl/blob/master/lib/LINZ/Geodetic/NZMS260MapRef.pm) to choose the nearest 100 km repeat to each sheet centre, then [the repository NZMG transform](../../../benchmarks/nz_airfall.py). Compare the order and bearings against the Figs. 4 and 5 insets. Retain numerical references when the small schematic differs.

* Fig. 4 gives V22/311394 at 1210. Fig. 5g prints W22 with the same digits. V22 places the section in its stated sheet and on the southeast transect, 144 km away. The caption says 163 km. Count one site and retain this discrepancy. The other southern controls give 236 km at 2644 and 473 km at 1732 as in Fig. 5.
* Interpret Chatham local references in the 300/600 km square of CI1979 / Chatham Islands Map Grid (EPSG 5519). The edition is inferred, so allow several hundred metres. The reported western site 2037 lies west of 2054 as required, 835 km from source versus about 820 km in the caption. The two are 9.5 km apart. Neither is the Waitaha monolith.
* At 2111 a coarse Natural Earth 1:10m land mask misses Tūhua entirely. The NZMG position falls at the south shore within grid precision on Esri World Imagery (z13, x8106, y5012) near [GVP 241021](https://volcano.si.edu/volcano.cfm?vn=241021). Retain the coastal fix. Coordinates in the CSV are for reproducibility, not metre-level accuracy.

## Receiving archives

[Carter, Nelson, Neil & Froggatt (1995)](https://doi.org/10.1080/00288306.1995.9514637) give 35 nonblank Kk entries in Table 1, p. 31. The [inventory](cores.csv) covers all 35. Read south as negative, east positive and west negative, adding decimal minutes divided by 60 to the unsigned degrees first. Compare station groups against Fig. 1 (p. 30) and the **sample dots** in Fig. 7D (p. 41). The latter labels report compacted cm. The circled contour numbers refer to an adjusted deposit. We use no contour values.

* Use 19 marine stations. Where two depths bound a discrete bed and agree with the sample label, subtract the shallower depth. S929 gives 51.5 − 46 = 5.5 cm, shown rounded to 6. U950 has a 6 cm log span against a plotted 7. Prefer the logged span, and keep nearby U951 separate. At S936 the ambiguous 55–62/66 depth notation gives way to the 2–4 cm station label. Preserve the range at S803 and the ceiling at S794. At S924 and Q585 the measured labels give widths independent of the single burial depths.
* The inventory describes buried ash layers with usually sharp contacts (pp. 33–34). The Chatham Rise flanks and rapidly buried Bounty beds have positive preservation evidence (pp. 35–38). Treat those discrete layers as complete local marine accumulations, including the southern Havre Trough records where the mapped range or cap describes the whole bed. The sub-centimetre Q585 layer is especially susceptible to mixing or loss. Count its surviving 0.5 cm as a partial minimum. Currents, benthic mixing and compaction can all change recovered width. Inverse grading alone does not diagnose redeposition, since the authors report similar changes on land. Preserve all as undifferentiated distal ash.
* Hold 16 entries. These include H213 (width conflict), S804 (conflicting presence), Hawke Bay slope intervals pending a facies check against [Lewis & Kohn (1973)](https://doi.org/10.1080/00288306.1973.10431370), and isolated depths, P (present) and D (dispersed) without recoverable thickness. For R11, Table 1 implies 810–823 cm but Table 4, p. 37, puts adjacent and internal peat samples around 0.8 m. Test both scales only. The 11 cm Chatham average of 33 measurements on p. 39 cannot supply a point at R11.
* [Miller (2026)](https://doi.org/10.26686/18gg-wsmv), FINAL APPENDICES, Supplementary File 1, §1.1, pp. 2–3, gives a separate WGS84 location and about 15 cm of KOT in Waitaha Quarry peat. Sharp base, upper peat and a monolith sampled across both contacts support a complete local reading. Grain size changes around 6 and 11 cm lack a demonstrated tie to Wilson’s phase contacts. Retain one undivided bed. The reported burial depth varies between text and caption. Neither supplies the width.

## Search record, 27 December 2026

Searched the paper collection and OpenAlex, Crossref and DataCite for “Kawakawa”, “Oruanui”, “Ōruanui”, “KOT”, “Wilson fall dataset thickness logs”, “Ōruanui Taupō pungarehu puia roto moana waipounamu kūkūwai” and “Pungarehu puia Taupō Wharekauri Rēkohu roto repo kūkūwai Ōruanui”. Followed source citations and receiving environments separately. The Māori queries did not yield another numerical station series. Carter’s older aliases include Aokautere Ash and Oruanui Ash. The coverage here is bounded by retrievable field evidence.

| Archive and follow-up | Result or next evidence needed |
|---|---|
| Taupō source and medial sections | [Allan’s thesis](https://doi.org/10.26686/wgtn.17005588) uses Wilson’s framework. Analytical sampling and composite logs add no independent thicknesses used here. Obtain Wilson’s unabridged field records for minor ties, unresolved currents and eroded upper beds. |
| Eastern Wairarapa, Nelson, Marlborough, North Canterbury and Grey River loess | [Campbell (1986)](https://doi.org/10.1080/00288306.1986.10422164) reports 22 South Island localities. The publisher and collection searches did not recover the station table or [Palmer’s Wairarapa logs](https://doi.org/10.1080/00288306.1982.10421494). Highest priority for the weak southwest sector. Recheck Graham Terrace against [the field description](https://doi.org/10.1080/00288306.1986.10422154) before using the variable 8 cm maximum in mixed loess. |
| Onepoto maar, Poukawa, Rotorua, Kaipo, lakes, bogs, peat, Chatham Island, Waitaha Quarry | Followed the [Onepoto pollen study](https://doi.org/10.1002/jqs.3506), the [revised dating study](https://doi.org/10.1016/j.quascirev.2012.11.006), Carter and Miller. No further verified station plus primary bed width recovered. Obtain the original 33-site Chatham inventory to distinguish runoff and repeat sites. |
| Havre Trough, S794, S936, S931, Bounty Trough, Hawke Bay F591, Hikurangi, marine cores and boreholes | Checked Carter’s full Kk column and maps. Searches for ODP 1123, MD97-2121 and IODP 372/375, [Clarke’s U1520D thesis](https://doi.org/10.26686/wgtn.24098442) and [Woodhouse et al.](https://doi.org/10.1080/00288306.2022.2099432) supplied no further verified KOT bed width. No drilling-program coordinates used. |
| Antarctica and Australia | WDC06A in Dunbar et al. records microscopic ash. Also found [Antarctic ice-core signals](https://doi.org/10.5194/egusphere-2026-3434) and [Australian cryptotephra](https://doi.org/10.1016/j.quascirev.2024.108856). Counts, sample windows and chemical peaks give no bed width here. |

Further searches of these indexes mostly returned repeated citations or age and glass data. Reopen for original section logs, core contact descriptions or hole-level reports. None of the empty searches supplies a field absence.

## What the fit can support

Before fitting, fixed the inputs, alternate readings, site and group omissions, three area checks (1, 16 and 64 cm), the standard [partitions](../../../eruptions/taupo-oruanui/results/steered-phase-shapes/partitions.json) and a 25% volume change flag. Compare the supported southeast reach and thick eastern fall with the station predictions, and examine geographic, quadrant and distal errors separately. No model or observation selection used these scores.

The [sensitivity table](sensitivity.csv) uses the standard single field on each variant, a 720 × 193 polar grid, and the segmented continuation for volume and enclosed areas. Its baseline matches publication. A zero area means that the fitted surface did not enclose the requested level. Each one-site omission retains the other 51 sites. Changing the scale of all graphical readings by ±10% and taking the corresponding endpoints for ranges is a stress test, not a confidence interval.

| Comparison | Bulk km³ | Implication |
|---|---:|---|
| All 52 | 186.8 | 135.4 in the mapped core plus 51.35 beyond 3.36 cm |
| Omit one site | 175.3–202.5 | Lowest without 1732, highest without S924 |
| Reading and range alternatives | 174.1–199.3 | The larger differences follow groups of sites |
| Keep only Fig. 4 | 461.1 | Removes the distal marine control as well as the extra photos and quarry |
| Omit the 19 seabed records | 516.9 | Much wider marine extrapolation. Also omitting the three Chatham records gives 515.3 |
| Double marine widths and bounds | 297.9 | Replays Carter’s conventional compaction factor only as a sensitivity |
| Omit six uncertain marine records | 236.0 | Even a smaller change to offshore support crosses the flag |
| Omit all partial sections | 254.4 | Removing the mixed and eroded sites changes both coverage and thickness |

[Geographic holdout](../../../eruptions/taupo-oruanui/results/steered-phase-shapes/folds.csv) misses S938 with a 3.84–339 cm interval for the measured 3 cm. The mean of fold coverages is 97.7%. All 12 outer measured beds fall inside their broad intervals. The 64 cm contour fails to enclose any of the three measurements that thick. Smooth contours mask this underprediction. The native median integral is 323.5 km³. The individual quartile surfaces integrate to 146.1 and 1,093 km³ and supply no joint volume interval.

The [joint view](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/Joint) resolves F3, F5, F6, F7, F8, F9 and F10. F1, F2 and F4 contribute to section sums but lack independent spatial support. The seven named fields sum to 274.2 km³. Adding 48.4 km³ of unassigned excess once yields about 322.5 km³ before rounding the components. Do not allocate that excess to particular phases. Complete undivided beds constrain totals, and the joint fit can extrapolate differently from the primary map. Only 60 of 110 measured package tests have matched block predictions. See [joint scores](../../../comparisons/joint-scores.csv) and [volumes](../../../comparisons/joint-volumes.csv).
