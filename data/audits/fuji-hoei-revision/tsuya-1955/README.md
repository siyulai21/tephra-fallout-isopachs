# Testing the 1955 measurements and volume calculation

[Tsuya (1955)](https://doi.org/10.15083/0000034019) gives **33 numbered records, including nine with both acidic and basaltic thicknesses**. The paper also gives an unusually testable calculation of total ejecta volume. Its local 1 m contour supports one important check on the arithmetic. The regional map leaves a larger ambiguity about where the calculation stopped.

**No record here isolates the thickness of Ho-Ia.** Retain these observations for the whole 1707 sequence and for checking the subdivision of its basal bed. Neither the original volume nor the tests below estimate the volume of A.

[Source ledger and reading conventions](../../../sources/fuji-hoei-revision/tsuya-1955/README.md) · [Survey](survey.csv) · [Geographic comparisons](neighbours.csv) · [Band calculation](bands.csv) · [Hōei review](../EVIDENCE.md)

## What was measured?

Table II, pp. 362–363, distinguishes acidic ejecta below and basaltic ejecta above. There are 22 numeric basaltic entries including a zero, 11 numeric acidic entries, 15 historical figures or ranges and no implied zeros for blank cells. In [the ledger](survey.csv), `measured_components_sum_cm` adds the listed numbers even when a layer is unmeasured or unlisted. `both_components_cm` requires two numbers. Even a paired sum describes the exposure as preserved. The old accounts are separate observations or alternatives.

Page 360 says that the historical estimates include both layers and argues that agreement with field observations supports their reliability. Seven records have a number in both the historical and field columns. Only four list both measured layers. At 14, 20 and 27 the paired sums of 205, 103 and 105 cm differ by at most 5 cm from 210, 100 and 110. At 10 the sum is 256 versus 400 cm, a 36% shortfall. At 16 the basaltic deposit alone exceeds the historical total by 50 cm. The unknown acidic layers at 24 and 26 prevent comparable tests there. Station identity, changing preservation and the derivation of historical values all matter before treating any account as calibrated.

### Can a daily account identify an opening thickness?

Tsuya's chronology draws mainly on *Ito Shimanokami Nikki* and *Motokiko-ki*, among other writings, according to note 9. Note 13 cautions that the later timing relies largely on events observed in Tokyo. The [21 entries](../../../sources/fuji-hoei-revision/tsuya-1955/chronology.csv) link by place to [24 comparisons](accounts.csv) with Table II. No exact measurement site or individual diary identity is established.

* Tokyo on 16 December, p. 347, had white to grey ash from about 13 h and sand from about 15 h. The account gives several centimetres by 20 h, followed later by black sand. This is a verbal cumulative depth with no section contact. On 19 December, p. 349, the reported 5–10 mm refers explicitly to drifting sand. Neither can be assigned exclusively to A, added to the other or substituted for the questionable 3 cm in Table II. A cloudy day with no description of ashfall differs from a day explicitly described as having no fall. Neither statement implies a zero total deposit.
* Subashiri on 20 December, p. 349, had 3–4 m of ash, sand and stone after five days. The upper endpoint equals the 400 cm historical value in Table II. The source of that value is unspecified. The eruption continued and there is no basis to count two measurements or to certify the earlier report as a final thickness.

### Which table and unit?

Several cross-references can send a reader to the wrong table. Table II cites Figure 2. The local fractions occupy **Figure 4**, p. 361, whose caption cites Table I. Page 364 refers to locality 6 in Table III and Figure 2. The number, unmeasured basalt and 100 cm acidic layer agree with **Table II and Figure 4**. Preserve the references as printed and use the actual marks. For 28 map labels the paired map and table readings agree where comparable, with one exception.

* **13** reads **0/2** in Table II and **0/20** in Figure 4. The zero describes the basalt alone. The prose on p. 364 gives less than 20 cm near the southern limit after rapid thinning. It does not identify that station. Keep both readings.
* **1 and 2** give 1000 cm of basaltic material at Hōei-san and 100 cm of acidic ejecta west of craters II and III. They describe different locations. The account of extensive cover and bare patches on p. 366 warns against extrapolating a point to the whole summit. **9** is `y/x`, both unmeasured. **18** has a doubtful `x?` below 50. **29–33** have only historical estimates in the regional area. Keep the stated ranges at Ōiso and Fujisawa and the question mark on Tokyo.
* The paper distinguishes two southern margins near the source on p. 360, merging toward Gotemba, and treats both materials together in Table III. Its acidic category includes pumice and obsidian. The discussion on pp. 373–377 describes variations in colour, banding and composition. Material on and near the craters may include older fragments, blocks and complex local emplacement. Figure 18 at Shishiga-hana illustrates a thin acidic bed and a much thicker scoriaceous cover. No measured subdivision within the pumice can be recovered there. White or silicic clasts alone cannot assign the full bed to A.
* The early second and third crater and later first crater interpretation on p. 365 is one historical hypothesis. Compare the [later proximal sections and opening event](../baba-2022/README.md). A surge or a bed incorporating recycled fragments presents a facies problem for a fallout reconstruction, even if the eruption is certain.

## Where were the stations?

Figure 4 shows no systematic station-point symbol separate from the fractions. Fraction centres are approximate map locations. The two `100/5` marks at 15 and 27 are distinguished by geography. Printed values alone cannot order the two historical 136 cm entries at 21 and 23. [The source picks](../../../sources/fuji-hoei-revision/tsuya-1955/fig4.csv) flag such assignments. Allow several hundred metres for symbol placement and transfer.

1. Seed the summit label at the [GSJ inner summit rim](../../../sources/fuji-holocene/README.md) centroid, the scale at 380 px per 4 km and the orientation from the inclined frame. Express offsets in east and south GSI tile cells using local WGS84 distances. For the lake control use the largest connected region with the exact elevation 980.5 m in 48 tiles, and the inner edge under four-neighbour erosion. Evaluate distance to that edge at 36 manual shoreline controls. A shore-only check fits those distances together with a twice-weighted summit offset.
2. Estimate alignment from the **orientations of lines**, allowing for position, scale, rotation and shear. Smooth the elevation mosaic at 0.95 cells and the ink at 0.9 px. Compute gradient outer products, normalized by squared gradient magnitude plus 0.4 for terrain or 2 for ink. Average the printed direction tensor over a 5 px Gaussian neighbourhood. Compare the corresponding terrain tensors after transforming them into the scale-adjusted print frame. The axial score is a contrast-weighted cosine of twice the angle difference. Opposite signs of the same gradient agree.
3. Sample 11,706 locations on a 17 px lattice, excluding margins and the southwestern scale-bar region. Roads, names and isopachs also contribute ink, so the score is weak and spatially correlated. Maximize the mean by L-BFGS-B with terrain tensor smoothing at 7, 2 and 0.5 cells successively. No later station, deposit thickness or measured elevation at a fraction enters the objective.
4. [Eleven transfers](alignments.csv) include four- and six-parameter terrain fits. The full affine fit yields a score of 0.03753 against 0.01265 for the initial frame. The similarity fit scores 0.03396. The mean distance from shoreline controls drops from 325 m in the frame to 39 m in the affine transfer. Masking the lake gives 36 m and moves no fraction by more than 7 m. The deletion tests start at the full solution, so they measure local sensitivity. Using the western part alone moves one station 337 m.
5. Retain the affine transform for [station comparisons](stations.csv). The implied 4 km bar is 4.11 km, the summit is offset by 153 m and the three crater labels lie 225–337 m from modern crater centroids. The initial frame alone moves some marks more than 600 m. The geocoder gives current district names. The number of decimal places reflects computational replay.

The [neighbour file](neighbours.csv) gives the closest later mark in each comparison, all others within 800 m and a named Dainichidō test. The 800 m screen flags possible overlap. It does not establish that pits coincide. The original strings in the later KML retain their disputed units. Consult [the unit checks](../magill-review/README.md) before comparison.

* **6**, the exceptional 100 cm acidic layer beneath unmeasured basalt, lies about 164 m from KML 88 (A numeral 35) and 139 m from the 1984 Ho-Ia mark B047 (47 cm). A+B, a lateral change of section, or different exposures remain possible. A direct reading of 100 cm for A would assume the answer.
* **9** lies 1.62 km from the later DND reference despite the common name. **16**, Ōmika, lies only 80 m from OMK05. Neither pair supplies a replicated, measured A bed.
* **20** lies in 水土野, about 149 m from KML 16 (Pond) and 378 m from [the 270 cm Midono exposure](../midono-1986/README.md). The paired total here is just 103 cm, versus a historic 100 cm. A location offset, differences in preservation or original spatial variation could matter. The sources give no basis to identify a particular cause or to pool these thicknesses.

## Do the mapped lines fit the mapped numbers?

Page 363 raises doubts about the 5 and 10 cm contours and expresses confidence in the larger ones. [Distances to the 1–5 m lines](contour-checks.csv) test that claim where both components were measured. Measure to each **traced arc** using the original 4 km bar. Use the sign of containment after straight-line closure, positive inside, flagging levels whose sign changes when closed through a crater. Test only strict contradictions for paired totals and, separately, old written accounts. A value exactly on a threshold counts as compatible on either side.

* Subashiri at **10** plots 1.71 km inside the 3 m line despite a 250 + 6 cm deposit. The historical 400 cm is compatible with that side.
* **20** plots 1.71 km inside the 2 m line. Both 103 and 100 cm fall short. The neighbouring 270 cm section shows why a smooth contour may miss an individual exposure.
* The historic 150 cm at **16** is about 550 m inside 2 m. The basaltic layer itself measures 200 cm. At **26** a nominal mismatch of under 4 m is smaller than a pixel.

These are internal discrepancies in the same map. They cannot provide independent prediction errors. The source may smooth highly variable deposits, refer to different nearby locations, or displace symbols. Preserve the measurements and keep contours out of the observational likelihood.

## The acidic percentage

[Table III](bands.csv) sums exactly as printed. Direct multiplication of each band area by its mean gives **0.8471808 km³** against the printed **0.847180 km³**. The 800 m³ difference comprises +500, +500 and −200 m³ in IV, VII and VIII. The calculation concerns combined ejecta volume. It supplies no dense-rock equivalent.

Page 364 assumes 10 cm of acidic material across the area enclosed by the 100 cm contour. Both the stated 7.645 million m³ and the stated share of a little over 6% are reproduced by **band V alone**, the 1–2 m band. Applying the same assumption to the entire stated area gives a different answer.

| [Support tested](acidic-volume.csv) | Area (km²) | All ejecta (km³) | Acidic (km³) | Share |
|---|---:|---:|---:|---:|
| V | 76.450 | 0.114675 | 0.0076450 | 6.67% |
| I–V | 168.191 | 0.457406 | 0.0168191 | 3.68% |

The second result already exceeds the rough ten million m³ expectation on p. 365 *including* outlying deposits. This is an internal inconsistency. Neither arithmetic choice justifies a uniform 10 cm bed or identifies the Ho-Ia contribution.

## Where did the outer volume stop?

The footnote to Table III defines VIII as the area **outside the 0.05 m contour, limited on the east by the meridian of Tokyo**. Its area is 4345.060 km². The cumulative I–VIII area is 6243.751 km². A second reader made separate coarse picks after learning of an apparent discrepancy.

1. For Figure 4, [four closures and five transfers](local-area.csv) give 159.7–175.0 km² inside 1 m, bracketing 168.191. The corresponding ranges for 2–5 m also bracket all four printed cumulative areas. The printed lines end near the craters. Join the tips directly or through each of the three crater symbols. Small crossings affect under 0.09% of the area of the next smaller polygon. Retain the areas without editing the lines into forced nesting.
2. For Figure 2, trace the outer northern and southern limits as a wedge, with a common proximal closure for the 5 and 10 cm lines. Treat the outer limits as extrapolations. A schematic boundary cannot locate measured zeros. Infer an [unlabelled degree grid](graticule.csv) from scale and geography. For each of four candidate lines find the strongest dark stroke in each of 11 strips using a Gaussian background with a 9 px width. Keep strokes within 5 px of a Theil–Sen line and fit a straight line by least squares. Interpolate between those lines in both dimensions and compute area on the Bessel ellipsoid. Two planar checks use 188 px between tick centres or 195 px across the full 20 km bar.
3. [The same 1 m level on Figure 2](regional-inset.csv) gives only 134–152 km² by graticule, depending on the closure of a short incompletely drawn arc. Up to 1.53% spills beyond the reconstructed 10 cm polygon at its proximal side. Conversely the graticule gives 873 and 2086 km² inside 10 and 5 cm against printed areas of 769 and 1899. A single change of scale cannot resolve these differences.
4. Test several interpretations of the meridian. The historical Tokyo geodetic origin at 139°44′40.502″ E is a reproducible reference. Its use by Tsuya is unconfirmed. The two ends of the printed word Tokyo span about 139.734–139.796° E. The eastern 140° line tests a substantially longer continuation.

| [Regional check](regional-area.csv) at the historical reference | First reading | Second reading |
|---|---:|---:|
| Inside 5 cm (km²) | 2086 | 2088 |
| Entire wedge (km²) | 4712 | 4747 |
| Wedge outside 5 cm (km²) | 2626 | 2659 |
| Meridian giving 6243.751 km² overall | 139.898° E | 139.894° E |
| Meridian giving 4345.060 km² overall | 139.705° E | 139.701° E |

The [second reader's simpler transfer](second-reader.csv) uses a vertical cap and the original crop scales. It gives similar results. Counting the inner area twice would explain why the reported VIII alone looks like a whole wedge extending to western Tokyo. A different eastern extent, another base map, different clipping or a drawing discrepancy might also contribute. The paper provides insufficient evidence to choose among them.

**How much does it matter?** Replacing only the outer extent, retaining the original inner areas and the 3 cm mean in VIII, gives 0.8012–0.8023 km³ at the historical reference with the graticule. Recomputing all eight band areas for the first regional reading and preserving the author's band means gives [60 combinations at that reference](volume-sensitivity.csv) spanning 0.7951–0.8745 km³. The published 0.8472 falls inside. Extending the wedge to 140° moves that diagnostic range to 0.8734–0.9588 km³. These are geometric sensitivities to an assumed boundary and assumed means. They provide neither an uncertainty interval nor a recommended corrected total.

## Chemical check on the basal assignment

[The five analyses](chemistry.csv) close to their printed totals. Remove the two listed water terms, convert Fe₂O₃ to FeO by 143.688/159.687, and normalize the remaining oxides to 100. SiO₂ on this basis is 51.25 wt% in the scoriaceous block, 64.26 and 64.79 in obsidian and 68.52 and 69.50 in pumice. The latter samples came from a bed roughly 4 km northeast of the second crater at 1800 m. The map transfer places 3, 4 and 7 at 3.25–4.58 km and 1753–1876 m. None is explicitly linked to these analyses. A choice by elevation alone would overstate the provenance.

[Two crystal analyses](crystals.csv) concern block constituents. With oxide molar masses of 56.077, 61.979 and 94.196 g/mol for CaO, Na₂O and K₂O, the molar Ca/(Ca+Na) proportion is 83.56%, versus approximately An85 in the paper. Adding K to the denominator gives 82.10%. Using 40.304 and 71.844 g/mol for MgO and FeO gives 75.64% Mg/(Mg+Fe²⁺), consistent with approximately Fo76. Including the reported ferric iron gives 73.64%. These are simple cation checks, with no correction for mineral impurities.

In [Table VIII](subtraction.csv) the author uses A for an obsidian composition, B for a calculated basaltic groundmass average and C for an inferred removed component. The letters have **no stratigraphic meaning** in this calculation. Retaining the eight listed oxides of Table VII analysis 1, including both iron terms, gives A within 0.052 percentage point for every oxide. The stated graphical subtraction of 57% is consistent with B = 0.43 A + 0.57 C to 0.066 percentage point. This checks the mass arithmetic alone. It supplies no unique petrogenetic model or thickness constraint.

## Reproduction

Run from the repository root in the project environment.

```sh
python -m benchmarks.pacific_hoei_tsuya --verify
python -m benchmarks.pacific_hoei_tsuya_area --verify
python -m pytest -q tests/test_pacific_hoei_tsuya.py
```

The [survey program](../../../../benchmarks/pacific_hoei_tsuya.py) uses the archived [terrain parameters](../../../sources/fuji-hoei-revision/tsuya-1955/terrain.json) and sparse interpolation neighbours offline. The [area program](../../../../benchmarks/pacific_hoei_tsuya_area.py) uses the archived vertices and graticule strokes. Both verify the receipts and exact output bytes. [Survey hashes](survey-provenance.json) · [Area hashes](area-provenance.json)

For a full [registration replay](../../../../benchmarks/pacific_hoei_tsuya_terrain.py), add `--article /path/ji0333008.pdf --tiles /path/to/tiles` to the survey command. Store each original GSI tile as `dem-13-X-Y.txt` for X = 7252–7259, Y = 3232–3237. Optional `--geocoder /path/to/replies` verifies raw `1.json` through `28.json`. Add `--article /path/ji0333008.pdf` to the area command to repeat the native scale and graticule checks. The numeric optimizer is checked with tolerances against the archived fits. Current online DEM or geocoder data may differ. Native checks identify a changed source, renderer or fit. Reading the original page is still required to judge a faint numeral, correlation or contour continuation.
