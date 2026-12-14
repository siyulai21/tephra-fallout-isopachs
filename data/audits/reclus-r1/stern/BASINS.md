# Does the mapped locality identify a Reclus core?

**The shared core code at Dumestre helps recover the basin, but the exact borehole remains unknown.** Three other S11 and PATICE pairs plausibly refer to the same small basin or an adjacent bog. Replacing each S11 position with the corresponding compilation point would introduce new errors.

[Bed audit](README.md) · [Protocols](../../../sources/reclus-r1/S11-BASINS.md) · [Inputs and terms](../../../sources/reclus-r1/stern/README.md) · [Position offsets](locations.csv) · [Label comparison](core-identity.csv) · [Position history](position-lineage.json)

## Are these individual survey points?

[Davies et al. (2020)](https://doi.org/10.1016/j.earscirev.2020.103152) describe checking published age locations against maps in ArcGIS, looking for original errors and excluding some uncertain positions (§3.2.1). Accurate location is among the criteria in Table 3. These are strong locality checks in a regional synthesis. We found no row-level statement guaranteeing an individual field GPS reading for the eleven basal samples in the selected part of [PATICE v2](https://doi.org/10.17632/rjnw46vbdw.2). Column F points back to the publication. A reliable age rating need not specify a drill hole to the nearest metre.

We cross-checked the selected workbook rows against the 903-point radiocarbon shapefile by identifiers, DBF fields and native geometry. The largest coordinate difference after projection into EPSG:32718 is about 3 × 10⁻⁸ m, an arithmetic check only. **Eleven samples collapse to six positions**, including two positions with demonstrably different first-listed run codes. All eleven stated altitudes equal the GDEM field. ArcGIS process history entries 271 and 272 calculate an altitude field from the GDEM field. There is no affected-row list. This supports concerns about dependency without proving a particular row was changed. The GDEM column is also a different data source from Copernicus GLO. We do not count a compilation-height match as independent confirmation of a measured elevation.

| Core group | Offset of PATICE from S11 | Identity test |
|---|---:|---|
| Arauco | 597 m | PS0602AT1 basal dates, PS0602ET1 ash |
| Dorotea | 2,238 m | G and F basal runs share one position, E runs supply the R1 analyses |
| Benítez | 164 m | PS0403 basal sample, PS0302 ash group. [Separate location and core test](../benitez/README.md) |
| Pintito | — | Included to complete the eleven-row sequence. No corresponding S11 core |
| Dumestre | 9,445 m | PS0607BT3 matches the R1 code exactly. PS0607AT4 is assigned the same point |
| Eberhard | 149 m | PS0301AT7 basal samples and PS0301AT6 R1 ash. The adjacent lake uses PS0401 |

PATICE Terrestrial rows 594–595 each use two designations (GT4/GTA, FT4/FTA). Row 596 uses AT2/AT3. No choice was made between the competing endings. At Eberhard one reported age, 13,745 ± 50, recurs for the basal group. The second value there, 13,960 ± 45, differs from the 13,690 ± 45 printed in S11. Transposed digits are possible. Different samples or cores could also explain the mismatch. Neither date was substituted.

## Pantano Dumestre

![Dumestre coastal context, map of eastern elevation posts and both reference tests](basins/dumestre.svg)

S11 Table 1 and §3.3.4 agree on easting 667387, northing 4257560, UTM zone 18S. The result is ocean in GSHHG. The nearest GLO-30 post and all neighbours in 100 m are 0 m. **All 14,728 WorldCover centres within 500 m are class 80 water in both years.** The authors describe a small bedrock-enclosed depression 10 km south of Puerto Natales, with surface elevation 77 m. A modern open fjord at the printed position is incompatible with that account.

The strongest alternative is a field-code link. PATICE Terrestrial row 599, CAMS 129006, reports wood from 382–383 cm in PS0607BT3 with 12,895 ± 45 conventional radiocarbon years BP. This is deeper than the S11 analytical window at 366–369 cm in PS0607BT3. S11 gives the age below the tephra as 12,875 ± 45. The 20-year difference and similar setting leave a plausible shared sample or nearby context. They do not establish identity. Row 600 concerns a different run, PS0607AT4, 418–419 cm. Both records have rating 1 and exactly the same plotted position. Treat that position as a **locality proxy only**. The coordinates cannot distinguish the actual BT3 and AT4 sites.

### Digit readings

We enumerated [all 58 easting edits](edits.csv), with 54 single digit replacements including leading zero and four swaps of unequal adjacent digits. We retained the northing. The 43 results within 20 km of the alternative were tested against both town references. [All pass and fail outcomes](dumestre.csv) are preserved. The nominal diagnostic requires 7–13 km, azimuth 150–210°, mapped land in both WorldCover editions and GLO-30 nearest elevation 67–87 m. The wider diagnostic doubles angular and height tolerances only. Decisions use unrounded values.

* E676387, an adjacent swap, passes both nominal checks. It is 448 m from the PATICE position and has GLO-30 elevation 79.64 m. No other digit edit passes either nominal check. The PATICE position itself fails narrowly from GeoNames (149.766°) but passes from INE (151.271°).
* The wider test admits three more edits from each reference. E677387 is near the eastern group, while E663387 and E663787 lie across the fjord. The other 39 in-range edits fail even the wider test at both references. No unique repair follows from the numeral exercise.
* [Route comparison](basins/crossings.csv) samples shortest ellipsoidal geodesics at equal midpoints with step ≤50 m and ≤10 m. The eastern three positions have no ocean midpoints. At the finer step the western two require a summed 3.05–3.67 km over mapped ocean depending on reference. The original point gives 6.36–6.40 km. A water crossing changes geographic interpretation but does not preclude field access.

### Local setting

For [terrain](basins/ridges.csv), the minimum elevation needed to reach the boundary of a ±2 km local square is found by binary search over native heights, connected to the nearest starting post. Four and eight neighbours are assessed independently. GLO-30 gives zero required rise for every dry candidate. GLO-90 gives zero except at E663787 (1.04 m using four neighbours, 0.04 m using eight). The test therefore fails to establish a uniquely enclosed depression at this scale. Low relief, a surface covered by vegetation, subpixel depressions, compaction and outlet channels complicate any comparison to a buried basin.

[Open ground](basins/open.csv) connects the eastern locations to the edge through grassland or herbaceous wetland. The western two positions have tree cover at their centres with no qualifying open component within 30 m. These results hold using either cover year, the containing cell or centre-based disk, four or eight neighbours and a wider definition adding shrubland and water. Empty edge flags signify no qualifying component. Modern land cover cannot show the vegetation at the time of R1.

**Decision.** Preserve S11 as printed, retain the 7 cm observation once, and hold it out of a fixed-coordinate set. A later geographic sensitivity could compare omission with the PATICE locality and the two eastern and two western readings. Those alternatives are mutually exclusive. A measured section register linking BT3 to a particular location could supersede them. The polar direction from the modern vent changes from 144.38° (printed) to 140.83° (PATICE), and distance from 119.41 to 125.05 km.

## Lake and bog alternatives

![WorldCover comparison of three pairs of source locations in two years](basins/lakes.svg)

[Connected-water results](basins/lakes.csv) use native class-80 cells with centres in a ±2.5 km azimuthal equidistant square around the arithmetic midpoint of each geographic coordinate pair. The nearest centre distances from the S11 point are geodesic. Centroids are local projected centre averages weighted by the exact WGS84 area between cell parallels and meridians. Areas include whole selected pixels. Width and height are the spans of centres along the local axes. Elongation is the square root of the ratio of major to minor eigenvalues of the area-weighted planar covariance matrix. No selected component reaches the boundary.

| Site | Nearest linked water from S11, 2020 / 2021 | Linked areas, km² | PATICE distance to centroid in equivalent radii |
|---|---:|---:|---:|
| Arauco | 13 / 41 m | 0.478 / 0.435 | 0.54 / 0.56 |
| Dorotea | 31 / 1,936 m | 1.919 / 0.307 | 1.37 / 0.24 |
| Eberhard | 58 / 57 m | 0.013 / 0.017 | 1.11 / 0.99 |

Each row above uses four neighbours. Eight-neighbour results give the same conclusions. The radius is that of a circle with the component's area. Every S11 point is within 58 m of some mapped water in both years, even though the containing cells are grassland at Arauco and Dorotea and tree cover at Eberhard. Every PATICE point is on mapped water. Neither exact centring nor exact duplication of the S11 positions explains this pattern. At Eberhard, basal PS0301 ages plotting in the water reinforce the need to distinguish the bog from the lake.

**Dorotea exception.** In 2021 the southern S11 point lies 35 m from water but nearly 2 km from the component containing the comparison point. A post hoc [minimum-gap check](basins/gaps.csv) repeatedly expands the reachable set by one cell in any cover class, then includes all water connected at no further cost. Just two changes would connect the components with either neighbourhood. The closest water centres are 27.81 m apart. In the [archived native window](../../../sources/reclus-r1/stern/basins.npz), column 558 rows 201–204 (zero-based) read 80, 60, 60, 80 in 2021 versus four water cells in 2020. Code 60 denotes bare or sparse vegetation. This could reflect classification differences, lake-level variation or another local change. A separate modern component in one edition cannot establish two different ancient lakes or choose a preferred drill location.

**Decision.** Keep the S11 group coordinates as locality proxies for LA, LD and SE with the alternatives preserved. Avoid moving ash measurements to the regional age points. Neither the coincidence of code prefixes nor the proximity of mapped water proves a shared sample, and there is no recovered register tying the R1 runs to individual coordinates.

[Native-window digests](basins/windows.csv) · [Methods, credits and upstream comparison](../../../sources/reclus-r1/stern/README.md)
