# Mazama ash on Deschutes County uplands

The [three soil logs](deschutes-soils.csv) add **three conditional upper limits** to the [342-site survey](OREGON-SOILS.md). In each National Cooperative Soil Survey description the *Remarks* assign the ash to Mount Mazama, the *Typical Pedon* describes the mineral horizons below surface litter, and the *Type Location* identifies the pit. Use the observed top and base at the pit. The series-wide range does not measure this section.

## How much fallout could each mantle contain?

| Series and observation | Measured horizons in inches | Ceiling |
|---|---|---:|
| [Fremkle](https://soilseries.sc.egov.usda.gov/OSD_Docs/F/FREMKLE.html), 13 August 1985 | On a nearly level plateau, pine and juniper litter ends at 1. A1 spans 1–4 and A2 spans 4–15. Each has 10% gravel. The base on fractured tuff is abrupt and smooth. | 14 × 2.54 = **35.56 cm** |
| [Wanoga](https://soilseries.sc.egov.usda.gov/OSD_Docs/W/WANOGA.html), 22 July 1986 | On a 10% northwest slope, pine litter overlies A1 at 1–3, A2 at 3–13 and Bw at 13–25. The last has 10% gravel. Its clear wavy boundary on weathered tuff marks the base. Exclude that tuff and the harder tuff at 35. | 24 × 2.54 = **60.96 cm** |
| [Sisters](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SISTERS.html), 5 November 1987 | The 1% woodland slope has pine litter above A1 at 2–4, A2 at 4–13 and Bw at 13–25. The survey explicitly identifies A and Bw as the ash mantle. Loose Bw with 40% sand-size pumiceous ash ends at a gradual wavy contact on buried sandy loam with 10%. | 23 × 2.54 = **58.42 cm** |

The [phase table](../../inputs/mazama-phases.csv) records each local mantle once as complete, undifferentiated and upper-censored. Cover and the lithologic break support recovery of the local mantle. Recovery of all primary fallout is **conditional**. Gravel, soil development or other tephra can enlarge the package. Compaction, export before burial or downward mixing could invalidate a ceiling on original fall if they outweigh these additions. At Fremkle ash may have entered rock fractures. Wanoga is the steepest and most vulnerable to slope loss. At Sisters the buried horizons also contain minor pumiceous ash, which could represent older deposits or downward transfer. Apply no percentage correction. Omit all three together to remove the retention assumption.

The field correlation does not date these pits independently. Both Fremkle and Sisters refer to Wanoga laboratory data for andic properties. No pit separates basal or divider ash, lower or upper pumice, or late co-ignimbrite ash. Retain unknown pulse attribution. Rechecking [Buckland et al. (2024) Table S1](../../sources/mazama/buckland2024-s1.xlsx), MZ18060–67 and MZ18086–88, supplies no link to these pits or additional measurement of the divider or late cap.

## Two ways of locating the sections

Use the published angular pairs, west negative, as regional proxies with unspecified original datum. Convert degrees plus minutes/60 plus seconds/3600. Reconstruct the independent land descriptions from the northwest corner of each [BLM Oregon section](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/4) by WGS84 geodesics due east then south using 0.3048 m per foot. The last column compares the stated elevation with [USGS 3DEP](https://epqs.nationalmap.gov/v1/json?x=-121.47&y=44.3541667&wkid=4326&units=Meters&includeDate=true) at the angular and offset positions.

| ID after NRCS- | Printed N, W | Section and offsets in feet E, S | Offset result N, W | Disagreement | Field / angular / offset (m) |
|---|---|---|---|---:|---:|
| FREMKLE | 44°22′28″, 121°27′00″ | T14S R11E §8, 200, 300 | 44.377804, 121.452289 | 415 m | 914 / 899 / 926 |
| WANOGA | 44°21′15″, 121°28′12″ | T14S R11E §19, 500, 500 | 44.348265, 121.471207 | 663 m | 884 / 911 / 942 |
| SISTERS | 44°06′14″, 121°29′58″ | T17S R10E §14, 300, 2000 | 44.104046, 121.504225 | 383 m | 1372 / 1349 / 1376 |

The angular pairs for Fremkle and Sisters fall in their stated sections. Wanoga plots about 500 m north of section 19. Its angular position better matches the approximate elevation, though neither control settles the location. Apply at least the indicated horizontal uncertainty to each pit. The closest earlier stations are Round Lake B2020-054 for the first two (27.9 and 27.1 km) and Tumalo Lake B2020-047 for Sisters (9.8 km). Each pit has a distinct date and profile. Neither the shared laboratory comparison nor the two locations per pit add observations.

## Search and replay, 27 December 2026 UTC

Followed geographically associated and competing soils from Shukash through Wanoga, Fremkle, Fryrear, Henkle and Sisters. Checked nearby Oregon series for "Mazama", "ash mantle", "pumice", "buried" and "air-fall". In the [Rainier](RAINIER.md) network the Williwakas reference to Mazama Ridge is a place name. Rechecking the Round Lake chronology in [Mark's sedimentology data](../../sources/mazama/mark2024-sedimentology.txt), line 117, finds an age tie at 606.5 cm. Keep the existing larger sediment package at M2024-ROUNDWA. It is a separate Washington lake.

* [Fryrear](https://soilseries.sc.egov.usda.gov/OSD_Docs/F/FRYREAR.html) and [Henkle](https://soilseries.sc.egov.usda.gov/OSD_Docs/H/HENKLE.html) mix ash and colluvium on 20% and 15% slopes. [Wuksi](https://soilseries.sc.egov.usda.gov/OSD_Docs/W/WUKSI.html) describes ash filling basalt voids. [Laidlaw](https://soilseries.sc.egov.usda.gov/OSD_Docs/L/LAIDLAW.html) continues in ashy alluvium below the first discontinuity. Neither export nor the transported fraction can be resolved in these profiles.
* [Cultus](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/CULTUS.html) and [Lundgren](https://soilseries.sc.egov.usda.gov/OSD_Docs/L/LUNDGREN.html) start at the mineral surface with no logged cover and continue into pumice-bearing or ashy substrate. Yapoah, Wickiup and Collier lack a recovered ash base. Regcrust, Chocknott, Sycan and Godowa describe alluvium or flood deposits. Reopen if a measured airfall bed can be separated at a located exposure.

SHA-256 of the USDA HTML in table order, followed by BLM JSON. Query layer 4 with `where=FRSTDIVID IN (...)`, the quoted identifiers in order below, `f=json`, `outFields=FRSTDIVID`, `returnGeometry=true`, `outSR=4326`. The three groups include the comparison locations screened above.

| Source | SHA-256 |
|---|---|
| Fremkle, April 2000 | `7882e9403411a92f47d2aaad50ef37ff36a8e620d329ba67ec7e23b45f1219af` |
| Wanoga, June 2011 | `f8e4505cabb205c7ae1a7fe65bcee9b7f6944da68630795eda152eaafe738046` |
| Sisters, June 2011 | `284a8f5b37748a8e8666543b79f33bd92b6c80ff86d1d014a73e5bbc6949b9f2` |
| OR330140S0110E0SN190, OR330190S0080E0SN350, OR330150S0090E0SN320 | `353812c436e015733c230b28b61cf4db35e723164ee3ed74b07bffa7f19383de` |
| OR330140S0110E0SN080, OR330140S0100E0SN240, OR330150S0100E0SN360 | `0466e842e1ad0d099b94c524ee21a5bb8b7f71d5dc7fa32822c9216585cf33c6` |
| OR330170S0100E0SN140, OR330170S0100E0SN090 | `cd2e9354b6531a01e96f6c77f84273698f422f373a3f25022d7ec8cfb8fbc462` |
