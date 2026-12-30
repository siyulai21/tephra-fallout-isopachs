# Western lakes and a buried ridge

**30 December 2026 UTC.** Add five [conditional ceilings](../../sources/mazama/western-lakes.csv) and revise two [existing records](../../sources/mazama/dismal.csv). These replace the earlier Dismal and Bolan readings in the current survey, retaining their IDs. The older ledgers document previous versions. The [receipt](rainier-guide-provenance.json) lists source URLs and SHA-256 digests.

## Four northern California lake cores

[Christy Briles (2008), University of Oregon](https://hdl.handle.net/1794/7486), pp. 22, 27–31, [56](https://scholarsbank.uoregon.edu/server/api/core/bitstreams/96356df4-caa8-43ab-82cd-d7056532d8e6/content#page=70), 61–62, 68–74. The author reports a Mazama tie in each of four long cores and assigns 6845 ± 50 radiocarbon years BP from Bacon. This is a shared correlation, with no independent local ash date. Use the closest dated host samples on opposite sides of each tie. Table 2.1 expresses depth below mud surface in metres. Tables 3.2–3.4 use centimetres.

| Section and recovery | Upper host sample | Mazama tie | Lower host sample | Maximum enclosing width |
|---|---|---|---|---|
| BRI2008-SAN, Sanger, 6.66 m, Table 2.1 | 3.75 m, wood CAMS 112971 | 3.96 m | 3.97 m, needles CAMS 119619 | (3.97 − 3.75) × 100 = 22 cm |
| BRI2008-CAM, Campbell, 5.20 m, Table 3.3 | 289.5 cm, wood CAMS 112963 | 317 cm | 324 cm, needle CAMS 119613 | 34.5 cm |
| BRI2008-TAY, Taylor, 5.86 m, Table 3.2 | 354 cm, needles CAMS 118768 | 367 cm | 391.5 cm, twig CAMS 112982 | 37.5 cm |
| BRI2008-CED, Cedar, 3.67 m, Table 3.4 | 186 cm, AA33635 | 234 cm | 263 cm, AA33636 | 77 cm |

* Sanger's prose places the lower needles just below the ash. Their conventional age (6430 ± 35) is younger than the assigned ash age, and the lab identifier also appears at 1.64 m. The physical bracket depends on the reported depths. The age model cannot resolve this discrepancy.
* Campbell's long core came from the northern sub-basin. The 288 cm needles lie above the closer wood. A magnetic susceptibility peak near the marker cannot supply contact depths. Taylor and Campbell have suspiciously old basal clay dates well below the respective brackets.
* Cedar's sample materials are unspecified. The 43 cm Little Glass Mountain horizon is younger. The Neotoma [16061](https://api.neotomadb.org/v2.0/data/downloads/16061) sequence ending at 197 cm and Sanger's surface sample give no second Mazama width. On p. 73 the other study lakes (Bluff, Crater in California and Mumbo) lack recognized Mazama ash. The author gives no calibrated visibility threshold.

Following the [review of sites lacking a thickness](THICKNESSLESS_SITES.md), count each as one complete inferred distal section of unknown phase attribution. Each width **includes intervening sediment**. It bounds the local primary deposit only if both samples lie outside the full bed, recovery is continuous and added sediment offsets any thinning from export, winnowing or compaction. Exclude a site if those conditions fail. No core depth, spike width, short-core sample spacing or individual glass concentration serves as an ash measurement.

## Hunt Point, Lake Washington

[Lister, Whetten and McKee (1967), pp. 152–153](https://hdl.handle.net/1773/16091), describe a 1.5 m gravity core from the submerged ridge extending from Hunts Point. Ash lies in a 0.7 m limnic peat unit resting on blue clay. **L1967-HUNT** uses that unit's 70 cm thickness as a conditional enclosure with the same preservation assumptions. The ridge's thin cover makes erosion a particular risk. Their Fig. 2 profiles the Sand Point–Houghton line. It gives no coring coordinates.

The authors revise an earlier Glacier Peak label to Mazama using the approximately 6700-year regional age. Their preceding 5 cm figure refers to [Gould and Budinger (1958), pp. 183, 190–191, Fig. 3](https://hdl.handle.net/1773/16017), whose generalized section describes about two inches of white ash. The new core lacks a reported ash width or independent date. [McManus (1963), pp. 68, 70–71 and Fig. 3](https://hdl.handle.net/1773/16036), describes an inch of glass in sedimentary peat at Union Bay under the older Glacier Peak name. That bridge transect lacks an unambiguous individual hole and secure revised identification. Neither publication adds another reading. The separate Leopold core B2020-118 lies 3.97 km from the cape proxy and has an 11 m enclosure. Do not pool these cores.

## Corrections and duplicate checks

* **HER2014-DIS.** [Herring (2014), pp. 51–53, 71, 73, 82](https://hdl.handle.net/1794/18509), summarizes Dismal Lake's 593–734 cm package as 141 cm. The detailed log on p. 71 separates the ash with organic sediment at 640–660 cm. A pollen sample from this interbed is discussed on p. 82. Use **(640 − 593) + (734 − 660) = 121 cm** as one conditional ceiling. Both ash spans may include slopewash or focused sediment. No separate eruptive phases can be securely assigned. Keep Glacier Peak at 908–932 cm and the [1980 marker at 7–8 cm](../mount-st-helens-1980/HERRING.md) separate. The linked review documents the move to GNIS 380616.
* **BRILES2005-BOLAN.** The earlier [Briles et al. (2005), pp. 45, 47–48](https://doi.org/10.1016/j.yqres.2005.03.001) reading of **0.5 cm** at 4.86 m agrees with the depth in Briles (2008) Table 2.2 between NSRL 12160 and 12161. [Neotoma 20757](https://api.neotomadb.org/v2.0/data/downloads/20757), control 41814, records the same 486 cm depth and 0.5 cm width. Dataset 20758 shares core 99A (1 September 1999, deepest point, 11.25 m water). Retain one bed. The location printed in 2005, 42°01′30″ N, 123°27′30″ W, is north of the lake (northernmost vertex 42.023178° N). Table 3.1 in 2008 gives an on-water replacement.

## Geographic checks

Treat printed coordinates as geographic degrees with unspecified datum and compare GNIS against 2024 TIGER/Line AREAWATER. Use the printed point where it lies within the lake, otherwise use the matching GNIS feature. Distances are rounded WGS84 geodesics. NAD83 datum differences are small relative to the lake-scale uncertainty.

| Lake | Table 3.1 latitude, longitude | GNIS / HYDROID | Printed point to GNIS | Selected point to farthest shore vertex |
|---|---|---|---|---|
| Bolan | 42.0225, −123.4583 | 1138391 / 110696941774 | 76 m, on water | 236 m |
| Sanger | 41.9021, −123.6465 | 265831 / 110758581011 | 77 m, on water | 210 m |
| Campbell | 41.5333, −123.1050 | 257913 / 1101917584818 | 45 m, on water | 360 m |
| Taylor | 41.3614, −122.9675 | 268107 / 1101917584768 | 106 m, off water | 307 m |
| Cedar | 41.2075, −122.4954 | 220786 / 1101917584718 | 117 m, off water | 160 m |

The four California additions are at least 20.7 km from any earlier phase location and over 100 km from the nearest Buckland compilation entry. At Hunt Point use GNIS cape 1510709 near Lake Washington (110855771295), avoiding settlement 1512315. The offshore displacement could be kilometres. All positions are lake or feature proxies.

## Search and exclusions

UW ResearchWorks, Oregon Scholars' Bank and Saskatchewan Harvest searches combined “Mazama” with “ash” or “tephra”. Follow-up terms included each lake name, “limnic peat”, “Hunts Point” and “Gould” with “Budinger”. Neotoma searches checked reuse of core names and controls. [Royse](https://hdl.handle.net/1773/16040) and the [later report](https://hdl.handle.net/1773/16094) describe Willapa material already reviewed under BB326-36. [Polster](https://hdl.handle.net/1773/45020) supplies ash percentages at CRLC22. [Khuat](https://hdl.handle.net/1773/36696) lacks individual locations for the replicated soil profiles. The [soil archive change check](../mount-st-helens-1980/HERRING.md#search-record) supplied no new identifiable Cascade pedon. Lake packages with an unresolved correlation or no defensible enclosure remain open leads.

## What the ceilings constrain

The [whole-deposit fit](../../../eruptions/mazama/README.md) gives 0.68, 0.85, 0.84 and 1.13 cm at Sanger, Campbell, Taylor and Cedar, 2.72 at Hunt Point and 7.60 at Dismal. All are far below their enclosures. The 1 cm line still extends about 1,859 km northeast of the vent. These western records say little about that lobe. Single moves from 147.21 to 147.30 km³ including 33.18 in the tail. Joint changes from 145.091 to 145.087 km³, with 107.87 unassigned.

Omitting the four California records together gives 147.23 km³ for Single, omitting Hunt Point gives 147.27 and restoring either earlier Dismal or Bolan record separately gives 147.30. All four joint checks lie between 145.08 and 145.10 km³. The weak bounds offer little leverage on phase allocation.

Mean absolute log error at held-out measurements changes from 1.157 to 1.158 in blocks and 0.924 to 0.897 in the outer quarter. Applying the current splits to both editions gives 1.210 to 1.160 on 60 unchanged block measurements and 0.895 to 0.897 on 29 outer measurements. Mean log excess above block ceilings falls from 0.068 to 0.066 as the count rises from 167 to 172. These comparisons include no new measured ash depths.
