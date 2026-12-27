# Mazama ash in Glacier National Park bogs

## Current reconstruction · 26 December 2026

The [revised survey](../../../eruptions/mazama/README.md) has 339 stations. Angular Reach with regional flanks gives a median-map bulk volume of **99.531 km³**, compared with [98.202 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/mazama/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/mazama/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/mazama/results/angular-reach+regional-flanks/report.json)

The eleven bogs contribute to the outer test in this edition. Eight earlier sites move into the training set for that split. The median field gives 3.72 cm at McGee and 3.65 cm at Numa Ridge against 60 and 15 cm logged. Nearby holes at Mount Cleveland each have a fitted median of 3.46 cm. The thinner of the two beds gives a 3 cm ceiling. The contrast across the bogs allows for local sediment focusing or loss that a regional fit cannot resolve.

The 1 cm outline encloses 312 of 339 sites. The broad southern arc crosses a 63° gap. **Measured loss rises in all three splits.** Quadrant coverage drops to 77.6% at nominal 95%. The outer band covers 19 of 21 measurements, down from 19 of 20. The earlier field excludes all eleven new logs and serves as a comparison for the effect of adding the group.

**Sensitivity to mixed ash.** For each comparison, refit the same regional-flank method with the indicated change to the reported kinds and matching fitting table. Integrate the median field on the WGS84 Earth domain and average the two independent scrambles of 4,096 points each. The adopted survey gives 99.513 km³ by that check. Using 15 and 60 cm as ceilings at Numa Ridge and McGee as well gives 96.008 km³. Separately, keeping both pale measurements and treating the 35 and 25 cm beds at East McGee and Chewing Blackbones as measurements gives 102.269 km³. These are exploratory estimates of sensitivity to the choice of qualifiers. They carry no probability level.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Added `C1989-BEN`, `C1989-BOW`, `C1989-CBB`, `C1989-CL1`, `C1989-CL4`, `C1989-EMG`, `C1989-GR7`, `C1989-MCG`, `C1989-MFK`, `C1989-NUM`, `C1989-SNY`. Removed `B2020-072`, `B2020-133`, `B2020-136`, `B2020-165`, `B2020-203`, `B2020-251`, `G1989-KOBAU`, `H1999-KILPOOLA-2`.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.970 (53) | 87.0% | 0.649 (131) | 0.315 (124) | 2.914 (31) |
| Quadrants | 2.379 (53) | 77.6% | 1.227 (131) | 0.104 (124) | 3.483 (31) |
| Outer distance band | 1.679 (21) | 90.5% | 0.203 (1) | 0.258 (55) | 2.676 (8) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.854 (51) | 88.7% | 0.666 (131) | 0.179 (115) | 2.880 (31) |
| Quadrants | 2.337 (51) | 78.3% | 1.223 (131) | 0.106 (115) | 3.461 (31) |
| Outer distance band | 1.507 (20) | 95.0% | 0.554 (2) | 0.221 (52) | 2.710 (8) |

[Station ledger](glacier-bogs.csv) · [Phase rows](../../inputs/mazama-phases.csv) · [Carrara (1989), USGS Bulletin 1902](https://doi.org/10.3133/b1902) · [NPS copy](https://irma.nps.gov/DataStore/Reference/Profile/659182)

## What the cores constrain

Carrara names a discrete Mazama bed at eleven holes in ten bogs. The [ledger](glacier-bogs.csv) pairs each thickness from the printed text with its section figure and both enclosing materials. Use one bed per hole. The older Glacier Peak G and Mount St. Helens Jy horizons are separate eruptions. The study distinguishes the ashes by stratigraphy, shards and chemistry (pp. 11–14, Tables 2–5). Use the author's logged identification even where the individual hole lacks a separate glass analysis. None of these cores resolves a climactic subunit. Each section spans the local visible layer and continues below it, with cover above. Thus the local section is complete and the phase scope is undifferentiated distal. This records the preserved bed only. No evidence partitions its thickness by plume, verifies all eruptive phases or excludes loss.

* Numa Ridge and McGee have light gray ash with a Munsell value of 7. Use the reported 15 and 60 cm as measurements of the preserved layer. Carrara associates thick light gray ash with relatively little organic matter (p. 11). No hole-specific enrichment correction is available. McGee is near the surface, enclosed in the organic silty clay in Fig. 11. Its text supplies the thickness only, so the top and base depths stay blank.
* For the nine brown to brownish-gray beds use bulk thickness as a conditional ceiling on the original primary component. Carrara describes browning with admixture (p. 11) and heavy detrital and organic contamination in bog samples before laboratory treatment (Appendix A, p. 60). Separating glass for identification does not purify a thickness. Color helps flag potential mixing but cannot quantify a sediment fraction. The two light brownish-gray beds at East McGee and Chewing Blackbones are less decisive than the darker layers. This conservative choice can be tested by treating these two as measurements. Use the written 135–170 cm at East McGee, which gives the explicit 35 cm even if scaling the drawn log suggests less. Ben Ryan is approximately 5 cm.
* The upper bound assumes retention of the primary bed. Both logged boundaries and the surrounding sequence support that interpretation. The text does not identify erosion of those horizons. Compaction or loss could defeat transfer to loose atmospheric fallout. Inwash or sediment focusing could inflate even the two pale beds. A sensitivity check can censor NUM and MCG too, or omit the entire C1989 group. The 3 versus 10 cm at Mount Cleveland alone illustrate the local variability. Holes 1 and 4 are about 100 m apart (pp. 36–37). Keep the two discrete observations separate and treat them as spatially dependent.

## Map readings and position replay

The five panels reproduce location maps drawn for the USGS bulletin. These federal figures are in the [public domain in the United States](https://www.law.cornell.edu/uscode/text/17/105). The colored marks, station cards and geographic registrations are our interpretations.

Read the printed narrative for thickness and the open circles only for location. The original USGS figures, marked copies and station cards below use the [NPS scan](https://irma.nps.gov/DataStore/FileSource/Get/659182?filename=Carrara_1989_LateQuaternaryGlacialandVegetativeHistoryoftheGlacierNationalParkRegionMontana.pdf), SHA-256 `221d76915d9b08a5f8d11f545ed0234fe8b60888701cf77f6e637cd9c3e4e705`. The PDF page number is the printed page plus ten. Render the full page at 144 dpi (1152 × 1566). The ledger uses full-page pixels from the top left, x increasing right and y down. Longitude is east positive. Use degrees in cosines. The digit count enables replay only. These are small-scale bog proxies with uncertainty of at least several hundred metres, potentially a kilometre or more.

| Figure and cards | Logged ash, cm, in card order | Local registration |
| --- | --- | --- |
| [6](../../sources/mazama/glacier-bogs/fig-6.png) | BOW 10, NUM 15 | Latitude = 48.875 + (334.5 − y)/(16.5 × 111.2). The −114.25° meridian follows x₀ = 810.5 − 5(y − 102)/414. Add (x − x₀)/(16.5 × 111.2 cos latitude) to that longitude. |
| [10](../../sources/mazama/glacier-bogs/fig-10.png) | MCG 60, EMG 35, GR7 20, BEN ~5, SNY 15 | Latitude = 48.75 + 0.25(372.5 − y)/649.5. Interpolate from −114 to −113.75° between x = 465.5 − 2q and 888.5 + 5q where q = (y − 94)/1256. The three McGee-area circles stay separate. |
| [13](../../sources/mazama/glacier-bogs/fig-13.png) | MFK 10 | Use the printed 0.5 km southeast of the Bear Creek mouth on the Middle Fork Flathead (p. 32). From GNIS 779513 (−113.5662122°, 48.2335716°) move 0.5/√2 km each east and south at 111.2 km per degree latitude, scaling longitude by cos latitude. The circle independently gives −113.56015°, 48.22740°, 0.35 km away, using lat = 48.5 + 0.5(270.5 − y)/531 and lon = −113.5 + 0.5(x − 312 + 3(y − 107)/694)/349.5. |
| [18](../../sources/mazama/glacier-bogs/fig-18.png) | CBB 25 | Use 31 px/km. Register (730,630.5) at −113.5°, **48.75°**. The printed 48°30′ puts Babb, St. Mary and Mount Gould about 28 km too far south. Add (630.5 − y)/(31 × 111.2) for latitude and (x − 730)/(31 × 111.2 cos latitude) for longitude. |
| [20](../../sources/mazama/glacier-bogs/fig-20.png) | CL1 3, CL4 10 | Latitude = 49 + 0.125(832 − y)/313.5. Longitude = −114 + (x − 786.5 + 4(y − 832)/526)/(22.4 × 111.2 cos latitude). The single bog symbol proxies hole 1. For hole 4 subtract 0.1/(111.2 cos latitude) from that longitude. |

Held-out landmarks use the [Montana GNIS extract](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_MT_Text.zip). Each entry gives GNIS feature ID, full-page (x, y) and approximate separation in km. The checks test map registration only.

| Figure | Checks |
| --- | --- |
| 6 | 777115 (985,345) 0.35, 774881 (915,282) 0.02 |
| 10 | 793105 (501,1031) 0.38, 777743 (545,198) 0.43 |
| 13 | 786843 (414,463) 0.32, 782929 (514,337) 0.77 |
| 18 | 802006 (876,245) 0.19, 776118 (894,648) 0.17, 771879 (236,659) 0.20 |
| 20 | 769931 (1039,1017) 0.30, 769275 (723,952) 0.22 |

2026-12-26 same-reader check. After visual placement, reread the open marks at enlargement. The centers of their white interiors (four-connected pixels above grayscale 200) in the same card order were (860,421), (884.5,345), (407.5,769.5), (426.5,781.5), (431.5,796.5), (520.5,1068.5), (676,811.5), (267.5,560.5), (977.5,392.5) and the shared (965.5,989). The largest difference from the ledger is 1.6 px at Bowman Lake, within the printed mark. Retain the initial center readings. The earlier phase register had no record within 12 km of these holes. The same named bog in an analytical table or photograph does not add another thickness.

## Sites without a distinct measured Mazama interval

Cabin Creek, Howe Lake, the Marias Pass exposure, Goat Lick and Guardipee have other markers or lack a comparable logged Mazama interval. Do not assign the older ashes to this eruption. Separate localities represented only by samples, such as Dry bog, Mud Lake and Mirror Pond, lack matched thicknesses here. Do not transfer an analytical locality to a nearby exposure, assign the regional soil thickness range to individual profiles or duplicate a bed at each radiocarbon sample.
