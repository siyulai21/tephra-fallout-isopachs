# Fallout checks for five revised registers · 1 January 2027 UTC

[Karimata and Sekiyama-nishi](kikai-akahoya/karimata.md) · [An-ei](sakurajima-anei/katsume.md) · [Fuji SU-6](fuji-su-6/README.md) · [Crowsnest Lake](Mazama/README.md)

The five registers gain **45 section readings**. The [master survey](../all-observations.csv) grows by 28 to 10,887. Kikai's 17 surviving Vb lenses enter the phase register only because the survey covers Unit A. The occurrence files add 17 further localities or grid cells without fitted thicknesses, plus a companion description of the single Crowsnest constraint. The eight corrected Beierle citations identify a master's thesis and do not change the observations.

## Bulk volume and held-out observations

Compare section SPS at 9fa5c43d3 and the registered inputs at 4ee9f4e1e. Volumes are km³. Scores are mean absolute log errors on measured sections, lower is better. The middle columns use each edition's published folds. The right columns use identical held-out readings from both editions. All components at a section move together. The matched check uses the revised four geographic blocks and outer-quartile test, masks the same section IDs in the earlier register, and scores only unchanged readings with both predictions available. The two test designs overlap.

| Field | Volume | Block | Distal | Matched block (n) | Matched distal (n) |
|---|---:|---:|---:|---:|---:|
| Sueyoshi single | 0.4635 → 0.4609 | 0.4597 → 0.4676 | 0.5448 → 0.5526 | 0.4598 → 0.4676 (53) | 0.5464 → 0.5526 (11) |
| An-ei single | 2.1220 → 2.2520 | 1.2399 → 1.2075 | 2.6339 → 2.6987 | 1.2097 → 1.2075 (82) | 2.6987 → 2.6987 (14) |
| Fuji SU-6 single | 0.012109 → 0.012829 | 0.6844 → 0.5614 | 0.5723 → 0.4438 | 0.7375 → 0.6490 (16) | 0.5723 → 0.4764 (4) |
| Kikai single | 111.2321 → 135.9603 | 1.4101 → 1.3918 | 1.2832 → 1.6982 | 1.3576 → 1.3918 (125) | 1.5377 → 1.6982 (81) |
| Kikai joint | 170.8929 → 165.8592 | 1.1693 → 1.1943 | 0.9698 → 0.9923 | 1.0376 → 1.1943 (125) | 0.9937 → 0.9923 (81) |
| Mazama single | 141.7122 → 141.5584 | 0.8513 → 0.8507 | 0.7735 → 0.7735 | 0.8513 → 0.8507 (97) | 0.7735 → 0.7735 (38) |
| Mazama joint | 139.8832 → 138.1140 | 1.1010 → 1.0997 | 0.7490 → 0.7490 | 1.1010 → 1.0997 (97) | 0.7490 → 0.7490 (38) |

**Bounds.** For Kikai the matched block error on 304 old minima falls from 0.1482 to 0.1335 in the single field and from 0.0246 to 0.0190 in the joint fit. On 36 ranges errors rise from 0.6673 to 0.6901 and 0.4418 to 0.5063. On five ceilings they change from 1.5380 to 1.5899 and 1.3177 to 1.5394. The improved aggregate compliance with minima therefore does not imply improved point prediction. The nine matched distal minima show a single-field deterioration from 1.2195 to 1.3562. For Sueyoshi the 28 matched block minima improve from 0.0160 to 0.0103 but the five ranges worsen from 0.1011 to 0.1170. The 14 An-ei block minima stay at 1.0012. Mazama’s 197 matched upper bounds give little change (joint block 0.0652 to 0.0650). Fuji has only measured sections.

## Sensitivity to the source decisions

Each comparison uses the same publication policy, with no change of vent or fitted method. Ratios compare predictions at the registered positions before moving or omitting sites. No tested treatment changed those values by a factor of two.

* **Kikai.** The single estimate rises 22.2% relative to the old fit. Its tail increases from 26.65 to 34.89 km³ and the thinning rate falls from 0.002006 to 0.001715 per km. Removing both excavations including their three older sections gives 136.73 single and 163.00 joint. Removing just the new readings and three earlier Tateyama Vb sections gives 111.47 and 170.72. Substituting explicit minima for the new partial intervals gives 111.80 and 172.80. Preserve the observed ranges and their justified partial status. East or west translation changes either volume by under 0.01 km³.
* **Exploratory Kikai check.** Removing just the new Karimata readings gives 111.71 and 172.37. Removing just the new Sekiyama-nishi readings gives 134.85 and 164.19. Keeping only G1 and F7 among the additions gives 111.24 and 170.96. Individual deletion of F7, H49 or G8 leaves the single estimate between 135.53 and 136.64. Reversing the new row order reproduces both estimates. The response depends on the combination of local constraints. No new ocean site supports an expanded distal footprint. The 111–137 km³ sensitivity span describes these tests only.
* **Sueyoshi.** Dropping both clusters gives 0.4651 km³. Treating all new profiles as minima raises the volume to 0.4963. West and east shifts give 0.4585 and 0.4634. The largest point change is a factor of 1.26 at P11-65.
* **An-ei.** Treating the three readings as minima gives 2.405 km³. Common shifts of 400 m give 2.232–2.274. The sites constrain local thickness more securely than the thin distal margin.
* **Fuji SU-6.** [All alternatives](fuji-su-6/koyama-checks.csv) follow the [registered design](fuji-su-6/design.json). Maximum 4, 8 and 16 cm reaches are from the segmented radial crossings. Treating 77 as a minimum has the largest effect, 0.014153 km³ and a factor of 1.11 at 124. Adding the tentative 9 cm at 58 yields 0.012580. Neither volume nor any of the three reaches changes by 20%.
* **Mazama.** Including both bands and clay under a 13.5 cm ceiling gives 141.67 single and 139.91 joint. Omitting the 1977 core returns 141.71 and 139.88. The largest prediction ratio is 1.07. The thickness and identity of the thinner underlying line remain open.

## Map decisions

All displayed paths closed and nested. All layer peaks lie at the vent. The full, regional and proximal views were inspected with and without stations for the five whole deposits and both joint sums. At full extent the legend can obscure the western edge of compact source areas. Check the proximal view for vent detail. Individual components and pooled fields were checked separately. Preserve all supported fields with the limits below. Coordinates of flagged turns are east and north in km. Percentages give chord lengths as fractions of loop perimeter.

At 289 radial by 480 angular nodes the Kikai turn is new. Checking 8–32 cm in 1/16 octave steps at 433 by 720 nodes gives the same 23.16° maximum at 16 cm within 1.1 km of the initial location. The joint and single fine-grid volumes are 165.88 and 135.95 km³. For Mazama the inherited lower-pumice junction also appears at 1 cm between the diagnostic and display levels. At quarter octaves and finer near 4 cm the strongest inward turn is 56.74° at 4.18 cm versus 56.60° at 4 cm previously. The outward tip reaches 94.20° near 76 cm. Both remain present at 433 by 720. The fine-grid volumes are 138.20 joint and 141.55 single. These tests examine contour stability, with no refitting decisions based on the holdouts.

### fuji-su-6

* **Single**. The 4–32 cm loops enclose the Subashiri flank along the east-facing dispersal axis. The inner 32 cm line is consistent with 70 cm at 097. The field misses the 34 cm at entrance 17 (26 cm fitted). The 4 cm line covers 19 of 20 positions and 58% of volume lies in the fitted tail.

### sakurajima-p11

* **Single**. The 8–256 cm nested loops open eastward from Kitadake. The inner field is compatible with 450 cm at P11-117. At H51 the fit gives 28 cm against a 43 cm minimum. That local discrepancy cannot establish another lobe. Three positions lie beyond the 8 cm loop.

### sakurajima-anei

* **Single**. The compact proximal loops include 330 cm at S2-H27. The three Karimata positions all predict about 6.8 cm, just below the 7 cm lower end at H58. The 2 cm loop stretches far to the northeast between sparse historical reports. The tail supplies 74% of volume, so the distal area remains uncertain.

### kikai-akahoya

* **Single**. The low contours extend well offshore both northeast and southwest of the islands. The north flank turns at 16 cm. The 27 cm G8 minimum exceeds the local 21 cm prediction. Dense minimum-only profiles change the broad footprint without adding offshore control.
* **Single / 16 cm**. 5% inward 23.2° (-0.3, 96.9). At 97 km north the new shallow inward turn lies west of KA-M78-KGR (10–15 cm), KA-M78-710-13 (15 cm) and KA-N22-2 (23 cm). The 16 cm edge is plausible between these thicknesses. The west side lacks a matching traverse. Retain it as interpolation only.
* **Subtotal**. The opening packages and D sum to 40.55 km³. The northeast closure below 1 cm is remote from the individually identified packages. This is an incomplete sum.
* **Joint**. Nested loops extend mainly east. The broad 2 cm footprint responds to distal measurements and the unassigned field. Its northeast reach remains weakly anchored beyond the last cores.
* **A4b**. A northeast-trending proximal core extends east between the Kagoshima cluster and the southern island chain. The 1 cm east end projects beyond the logged A4b beds.
* **A4a**. The thicker northeast axis crosses the opening pumice sites, while the 1 cm flank extends toward the east. Interpret only the inner bands as locally supported.
* **A1**. The steep northeast alignment follows the opening package controls. The 32 cm inner contour and 1 cm closure have sparse crosswind support.
* **D**. The two nearly rounded 8 and 16 cm loops reflect a weakly resolved ash maximum. The 25 cm D bed at KA-M78-62-5 slightly exceeds the modeled peak. No unassigned Vb lens independently fixes this lobe.
* **A3**. A single 2 cm loop bridges two groups close to the vent. Ten ambiguous A2 ceilings do not establish a separate A2 shape.
* **Unassigned**. The 125.31 km³ residual controls most of the joint volume. It extends into poorly sampled offshore sectors. New partial Vb readings supply neither a named D width nor a measured residual.

### mazama

* **Single**. The northeast axis follows the broad distal marker distribution. Crowsnest plots at 4.56 cm under its conditional ceiling. The 1 cm edge extends beyond northern control.
* **Subtotal**. The named 36.57 km³ subtotal follows the pumice sections. The sharp local relief of the two lower-pumice lobes diminishes under the upper pumice sum. Thin ash outside these units is missing.
* **Joint**. The 0.5 cm northeast extension depends heavily on the unassigned field. The new Alberta core constrains the total, with no individual pulse tie. The inner 4096 cm loop depends on very proximal extrapolation.
* **UPU**. The upper pumice core broadens northeast past the Young sections. Check the thin northern end as extrapolation. Preserve only the basal primary part of section 104.
* **ELPU**. The east to southeast lobe follows the eastern Young lower-pumice sections. Its distal edge is weakly constrained beyond the split transect.
* **NLPU**. The narrow northern lobe captures the thicker northern lower pumice. The 0.5 cm extension is far beyond the dense northern stations.
* **BAB**. The basal bed has a short southeast fan with little support across the north flank. Its thin margin should remain conditional on the proximal logs.
* **DAB**. The thin divider ash bends northeast across the measured columns. The 2 cm core has very few thickness levels above the 0.5 cm display floor.
* **Unassigned**. The 101.55 km³ residual extends northeast across the distal lake network. Many sites supply bounds and cannot identify the co-ignimbrite fraction.
* **LPU**. The two-lobed outline is the sum of the northern and eastern lower pumices. Young sections support both directions. A sharp junction is expected but its exact position remains interpolated.
* **LPU / 0.1 cm**. 1% inward 30.5° (123.7, 30.9), 2% inward 43.9° (123.2, 34.2), 5% inward 46.0° (123.3, 40.8). The two outer continuations meet far beyond A039 and A105. The fine-grid contributions near the notch are 0.021 and 0.079 cm. Retain as extrapolation only.
* **LPU / 0.25 cm**. 1% inward 34.2° (98.8, 34.5), 2% inward 46.5° (98.8, 34.5), 5% inward 51.3° (98.8, 37.1). The join is about 38 km from A039 (1 cm). Both lobes are projected beyond the thin measurements. No additional break in dispersal is required.
* **LPU / 0.5 cm**. 1% inward 28.4° (84.8, 31.1), 2% inward 44.5° (84.8, 31.1), 5% inward 52.6° (84.6, 33.3). Near A039 the two modeled contributions are 0.13 and 0.37 cm at the bend. A039 is 23 km away and cannot locate the notch.
* **LPU / 2 cm**. 1% inward 26.6° (56.1, 29.9), 2% inward 42.1° (55.7, 31.2), 5% inward 55.3° (55.7, 31.2). The fields contribute 0.47 and 1.54 cm. A051 has only 0.5 cm, so the bend follows the summed envelopes with a local overprediction.
* **LPU / 4 cm**. 1% inward 25.3° (44.2, 28.2), 2% inward 40.8° (44.2, 28.2), 5% inward 56.6° (43.9, 29.2). At the junction the components contribute 1.11 and 2.90 cm. A019 has 2 cm and is thinner than the nearby modeled band. The same transition persists at finer spacing.
* **LPU / 8 cm**. 1% inward 23.4° (34.8, 25.8), 2% inward 38.6° (34.8, 25.8), 5% inward 55.8° (34.8, 25.8). The east and north contributions are 2.34 and 5.66 cm. A095 records 3.5 cm. The transition is real in the sum but its sharpness has limited direct support.
* **LPU / 16 cm**. 1% inward 20.8° (27.4, 22.9), 2% inward 35.4° (27.4, 22.9), 5% inward 53.4° (27.1, 23.4). The contributions are 5.37 and 10.64 cm between lobes. The nearest 3.5 cm at A016 is substantially thinner. Keep a local mismatch warning.
* **LPU / 32 cm**. 2% inward 31.1° (21.2, 20.3), 5% inward 49.4° (21.2, 20.3), 5% outward 90.6° (12.8, 56.3). The components contribute 11.5 and 20.5 cm. A096 records 23 cm. The separate outward tip near A002 (53 cm) follows the northern axis.
* **LPU / 64 cm**. 2% inward 25.3° (16.3, 17.4), 5% inward 42.7° (16.3, 17.4), 5% outward 93.9° (8.6, 38.8). The inward transition combines 26 and 38 cm south of the narrow north lobe. A085 (300 cm) anchors the thicker interior. The outer nose near A088 (108 cm) lies farther north.
* **LPU / 128 cm**. 5% inward 32.5° (12.6, 13.9), 5% outward 90.9° (5.9, 26.1). Nearly equal contributions of 66 and 62 cm form the junction. The outward tip remains close to the thick A085 control. Both persist on refinement.
* **LPU / 256 cm**. 5% inward 20.0° (10.0, 9.8). The two contributions are 163 and 93 cm. A107 supplies a 245 cm minimum, compatible with a thick proximal field but a weak constraint on the detailed junction.
