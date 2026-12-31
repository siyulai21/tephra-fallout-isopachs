# Y-5 in the Lamont core logs

31 December 2026 UTC · [Positions and contacts](vema.csv) · [Other ash reports](other-ashes.csv) · [Source hashes](aegean398-provenance.json)

## Station identity

The Lamont Geological Observatory split descriptions at NOAA give degrees and decimal minutes on page 1. Compare expedition identifiers, station numbers, dates, positions and soundings with the PANGAEA [Vema 10](https://www.pangaea.de/expeditions/events/V10?format=textfile), [Vema 14](https://www.pangaea.de/expeditions/events/V14?format=textfile) and [Conrad 9](https://www.pangaea.de/expeditions/events/RC09?format=textfile) registers. Whole-minute positions lose fractional minutes on both ships. The ledger gives the printed minutes and earlier values for all 14 refinements. Use degrees plus minutes divided by 60, rounded to eight decimal places. WGS84 geodesic displacements range from 260.7 to 1,164.3 m. These are historical navigation fixes with unknown absolute accuracy. Retain the old positions as a sensitivity case.

Check the fixes against GEBCO 2020 and ETOPO1 using the OpenTopoData queries in the receipt. Elevations are metres relative to sea level. Neither grid determines the location.

| Core | GEBCO before → after | ETOPO1 before → after |
|---|---:|---:|
| V10-48 | −804 → −695 | −845 → −827 |
| V10-49 | −1280 → −1283 | −1202 → −1203 |
| V10-60 | −4122 → −4128 | −4123 → −4131 |
| V10-64 | −2053 → −2058 | −2052 → −2059 |
| V10-68 | −3544 → −3584 | −3543 → −3568 |
| V10-69 | −3185 → −3162 | −3154 → −3175 |
| V14-132 | −760 → −882 | −759 → −851 |

At V10-48 and V10-49 the corrected depths are 440 and 618 m. The recorder readings of 833 and 1,170 fathoms reappear with metre units in the register. Neither conversion resolves the discrepancy. V10-49 has the same date (4 August 1956), station and two distinct horizons as [Minoan K23-056](../../Minoan/occurrence-review/pos513-contacts.md). Use a common fix. At V14-132 both log and register give 2,750 m, far deeper than either grid. Test exclusion of this station and both disputed Vema 10 positions. The Conrad comparisons are closer, within 126 m at the revised positions.

## Recovery and correlation

The preliminary NOAA descriptions record material seen in the split core. Use [Engwell, Sparks & Carey, Table 1](https://doi.org/10.1144/SP398.7) for Y-5 identification and thickness, as transcribed in the [crosswalk](../second-review/engwell.csv). Depth below top varies with recovery and handling. A length of interbedded or mixed material cannot replace the specialist measurement. Retain the existing [phase decisions](grain-modes.md) including the evidence from [Sparks & Huang, Fig. 4](https://doi.org/10.1017/S0016756800028533).

- [V10-58, p. 2](https://www.ngdc.noaa.gov/mgg/curator/data/vema/vm10/058/vm10_058pc_description.pdf#page=2) resolves the apparent depth conflict. The split was 735 cm long. A 662–680 cm ash and lutite interval with ash lamination reaches exactly the 680 cm reported depth. The 603 cm recovery reported by [Downey (2011), p. 154](https://www.maajournal.com/index.php/maa/article/download/258/204/390) conflicts with the original length and cannot rule out this deeper recovery. Keep 10 cm. Neither the gross 18 cm nor multiplication by the ash percentages gives a primary thickness. Test omission if affected by transport. The shallow Z-2 layer is separate.
- [V10-26](https://www.ngdc.noaa.gov/mgg/curator/data/vema/vm10/026/vm10_026pc_description.pdf) and V10-60 lack a clear label at the later depths of 96 and 400 cm. Preserve 2 and 1.8 cm respectively. V10-48 preserves 4 cm above a sharp base. The 200–223 cm mixed interval at V10-49 becomes nearly pure ash below 218 cm. Preserve the later 10 cm at 220 cm.
- V10-64 records a sharp base at 84 cm and 4 cm of ash. The later base is at 94 cm. [V10-67](https://www.ngdc.noaa.gov/mgg/curator/data/vema/vm10/067/vm10_067pc_description.pdf) has 4.5 cm at 120–124.5 cm above a sharp base, well above the deep flow-in. The same thickness is reported later at 130 cm. V10-68 expressly relates the 175–184 cm bed to V10-64. Breakage in the liner compromised its upper part. Test 9 cm as a minimum or omit the bed. The 3.5 cm in V10-69 includes a gradational top. Preserve the later 3 cm. The ash-rich 101–106 cm at V14-132 cannot substantiate a larger Y-5 assignment than the reported 0.1 cm at 120 cm.
- RC9-179 retains a partially burrowed 1 cm layer at 141 cm. At 181 compare 101–102 cm to 1.5 cm at 103 cm. At 183, the tentative lower Santorini label at 120–123 cm predates the Y-5 assignment in Engwell no. 31. At 185, platy glass at 110–113 cm agrees with the later 3 cm.
- At 189 and 190 the logged intervals of 130–138 and 127–131 cm are close to the later 9 and 4.5 cm. Grading without internal bedding at 190 supplies no direct phase contact. At 191 the 311–315 cm layer agrees with 4 cm at 310 cm. Keep the 342–344 cm layer separate. The disputed 12–18 cm upper Santorini assignment is discussed in the [Minoan review](../../Minoan/occurrence-review/pos513-contacts.md).

The [60 associated reports](other-ashes.csv) include named horizons already accounted for, dispersed glass and possible ash, with page references. The Conrad search covered 179 through 192. No clear additional ash label was recovered at 180 or 182. The search gave no log for 193. At 184 the glass lacks a discrete depth, at 186 the ash includes sand, at 187 shortening limits interpretation, at 188 the shallow ash lacks an identification and at 192 repeated mixing complicates correlation. None provides a new Y-5 thickness or an absence constraint.

## Italian sections

Searches included “Ignimbrite campana spessore pomici ricaduta Rosi”, “Campanian Ignimbrite”, “Ignimbrite Campana”, Y-5 and individual stations in Crossref and the paper archive. Some OpenAlex requests were rate limited. [Scarpati & Perrotta (2016)](https://doi.org/10.1130/B31331.1) describe the basal pumice fall, its A–E succession and erosion. The 45 sections are already recorded. [Gallo et al. (2024)](https://doi.org/10.1130/GES02651.1) place this fall within a wider ignimbrite framework. No further independent thickness was verified. The original section information from [Rosi et al. (1999)](https://doi.org/10.1016/S0377-0273%2899%2900035-9) remains a priority for checking inherited Italian positions and incomplete falls. The publisher and archive searches did not yield the full paper.
