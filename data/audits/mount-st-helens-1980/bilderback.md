# Two forest stands in northern Idaho

[Bilderback and Carlson (1987), USDA Forest Service INT-380, p. 1](https://archive.org/download/effectsofpersist380bild/effectsofpersist380bild.pdf#page=5) give two local depths in the Methods section, bottom left to top right. These two stands extend the [269-site edition](cutler.md). The [current survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6fbcc53afae1814123b9690014b47303861fa506/data/inputs/mount-st-helens-1980-steward-reported.csv) also includes [two pumice minima](STEWARD.md), giving 183 measurements, six ranges, 83 minima and one upper bound. The [phase register](../../inputs/mount-st-helens-1980-phases.csv) now has 285 readings at 275 sections.

| Stand | Reported tephra | Interpretation |
|---|---:|---|
| MSH-BC87-S, 27.2 km south of Coeur d'Alene | about 1 cm | Approximate stand estimate. |
| MSH-BC87-NE, 11.2 km northeast of Coeur d'Alene | less than 0.01 cm | Retain the upper bound of 0.1 mm, including in fitting. |

The introduction, research summary and discussion attribute the sites' exposure to **18 May 1980**. Both estimates describe how much the stand received, with no indication of an interim reading, a specific layer or incomplete sampling. Infer complete local accumulation with unknown phase attribution. No separate A3, B, C or D contribution is resolved by the stand descriptions or [fall timing](reinspection/TIMING.md). The authors give no thickness instrument, precise observation date or rounding protocol. Treat canopy redistribution and the very thin plume margin estimate as uncertainties. The later September 1981 transects measured trees. The ten and six plots, masses per gram of needles and repeat observations of persistent ash provide no independent depths.

## Locating the stands

Both offsets refer to the Idaho city. Neither specifies a road or the starting point in town. Use [GNIS populated place 379485](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_ID_Text.zip) at 116.7804664° W, 47.6776832° N. A WGS84 projection at 180° lands on lake water at 647.1 m and 45° gives a high slope at 909.8 m. The paper describes south aspects, slopes of 0–40% and prints **658 km** elevation for both. That unit is impossible. Test 658 m as a rough clue. The southern stand's distance from the vent is about 435 km by geodesic, short of the authors' approximate 480 km. Prefer the more specific local offset.

The [crosswalk](bilderback.csv) gives **terrain proxies** with kilometre-scale uncertainty. To reproduce them use cell centres of [USGS 3DEP n48w117, 1 arc second](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n48w117/USGS_1_n48w117.tif), rows and columns starting at zero in the northwest. Approximate NAD83 as WGS84 at this scale.

1. Search within 3 km of each nominal projection and within 1 km of its stated radius from the city. These are screening choices. Use heights above 650 m and slopes of 5–40% with the downslope direction within 45° of south to avoid level lake surfaces. Estimate grades by centred differences at 20.9 m east–west, 30.9 m north–south spacing.
2. Widen the height tolerance about 658 m in 5 m steps. At the first nonempty band select the nearest eligible cell to the nominal point. Ash thickness plays no part. At ±5 m there are 33 southern candidates. Row 2076 column 797, 658.6 m, is 0.91 km from nominal at 28.11 km from town. Northeast requires **±25 m** to find 59 candidates. Row 904 column 1124, 682.8 m, is 1.10 km from nominal at 10.59 km from town. This second altitude mismatch remains unresolved. Other nearby positions and a road-distance interpretation are possible.
3. The nearest prior southern position, SK83-BB at 1.82 km, is a **deep lake profile**. The nearest prior land station is UA3165 at 10.45 km. SW400 is 11.04 km away. Near the control, SW431 at 9.54 km and SW440 at 11.57 km are separate Wood traverse stations. Their 3 and 1.2 mm exceed the new <0.1 mm estimate. Keep that contrast visible. Group nearby locations for spatial tests.

## Related leads · 27 December 2026 UTC

[Stark and Essig (1985), INT-338, pp. 1–3](https://archive.org/details/nutrientreleasef338star) discuss western Montana generally. Their 1, 2.5 and 5 cm treatments use fresh Moses Lake ash on soils from Lolo Pass, Coram and Lubrecht. [Theroux and Fellin (1982), INT-323, pp. 2–3](https://archive.org/details/recoveringwester323ther) infer 1.6–25.4 mm from a regional map and report residues on sticky traps after rain. Neither study supplies a new local field depth. [USGS PP1250 Table 5](../../sources/mount-st-helens-1980/reinspection/pp1250-p55.png) identifies where 50Ea and 75N started. [Page 66](../../sources/mount-st-helens-1980/reinspection/pp1250-p66.png) supplies no mapped deposit point and describes movement to camp at Rainier. Keep these as [early terrain checks](reinspection/OBSERVERS.md). The [forest plot review](reinspection/SEARCH.md#forest-and-resurvey-comparisons) still lacks a coordinate link for SP, SR, DP and DR.

[Ledger hashes](bilderback-provenance.json). SHA-256 for the INT-380 scan is `f9dcb966e652de7c2483171d0da202aac0b03d3cb26b8b162d3f4557717dcc9a`, GNIS ZIP `d07cdee5989d217bafd1b4b8cebe51e01ddf518895971905c9d13dc6b4311098` and 3DEP TIFF `04b38abcd6e55f1985eb6b0dea66abb2706200c1d89a4e01ac0dd3b12124b878`.

## Effect on the distal edge

The [published SPS estimate](../../../eruptions/mount-st-helens-1980/README.md) falls from 0.9353 to 0.9046 km³. Geographic measured log loss changes from 1.679 to 1.677 and distal loss increases from 2.500 to 2.588. The field gives 0.85 cm at the southern stand but 0.216 cm against the northeastern ceiling of 0.01. The northern fringe remains poorly predicted even though the control lies outside the displayed 0.5 cm contour.

Refitting the SPS median on the fitting observations and evaluating segmented volume at 1,440 azimuths by 385 radii gives 0.9049 km³. Omission of either stand gives 0.936 km³ and omitting both gives 0.935. Shift the two WGS84 proxies together across their reported directions, by 5 km on azimuth 90° at the southern stand and 2.1 km on 135° at the control. This gives 0.905 km³. Reversing both offsets gives 0.937. These are tests of positional leverage, including hypothetical displacements over unsuitable ground. Neither offset identifies another candidate stand.
