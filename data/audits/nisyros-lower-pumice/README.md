# Nisyros Lower Pumice

[Section register](../../inputs/nisyros-lower-pumice-phases.csv) · [Reported constraints](../../inputs/nisyros-lower-pumice-reported.csv) · [Replay table](../../inputs/nisyros-lower-pumice-fitting.csv) · [Source and input hashes](provenance.json)

## Target and decisions before fitting

Reconstruct primary fallout of the **Lower Nisyros Pumice** (Lower Pumice, LP, LNP, LPN, N4, CA14) across the southern Stavros and northeastern lobes, including undivided marine ash. This adds a second Kos–Yali–Nisyros eruption and a late Pleistocene case with opposing dispersal directions. The two lobes share an inferred eruptive sequence. Their relative order, wind history and vent geometry remain uncertain. Use the southern rim preferred by [Longchamp et al. (2011)](https://doi.org/10.1007/s00445-011-0469-9), Fig. 3b and discussion. Do not assign the marine beds to either lobe.

[Limburg & Varekamp (1991)](https://doi.org/10.1007/BF00278207), pp. 69–70, 72–76, place both units above the mafic succession and below the Nikia lava. The authors found no shared contact, but similar chemistry, crystals, lithic types and mafic clasts favor one eruption. [Dietrich (2018)](https://doi.org/10.1007/978-3-319-55460-0_3), Appendix 3.3 §3.3.4.1, includes both in the first cycle, Unit 28. Keep the southern fall (3), northeastern fall (4) and subsequent Upper Pumice (5) distinct. Exclude the intermediate N3 and N2 beds, older Kyra, Yali, lag breccia, avalanche debris, surges, density currents and reworked ash. The local chronology at Ghrana divides Unit 3 only there.

The register holds 97 separate positions. The 92 unqualified measurements, four minima and one component ceiling give 96 constraints on whole sections. A partial section cannot give a finite upper bound on the total. Keep the ceiling in the phase register only. No sites are summed.

## Fixed comparisons

Expect thick southern and northeastern sectors, with much weaker offshore control southwest and southeast. Check the whole field against both sectors, the joint maps against their parent sections and both against the cores. Review vent-connected contours, the fraction enclosed, relief and the mapped core versus continuation at all three scales. Use the standard four geographic blocks (24, 24, 24, 25 readings) and distal quarter (25), reselecting packages inside training folds. Score measurements and bounds separately. Retain missing scores.

Compare omitting each site, lobe, survey, the marine pair, minima, Ghrana, Akrotiri, eastern cluster, sampled rings and eight close cross-survey pairs one side at a time. Compare the other vent, the GVP location, alternative control sets, translated panel, four 280 m shifts of the Longchamp survey, a 200 m westward shift at Ghrana, sample coordinates, competing core readings alone and together, the historical Trident assignment, partial exposures and one undivided land fall. Flag changes over 20% in volume or longest 1 or 2 cm reach, and changes by a factor of two at any original site. These are diagnostics. Keep the principal evidence and model fixed irrespective of performance.

## Identification and age

Use the **75.8 ± 3.0 ka** interpolation of Kutterolf et al. [Part 2](https://doi.org/10.1029/2021GC010011), Table 1 and §5.2. Core 39 brackets CA14 between the ~81 and ~54 ka markers US1 and US2. This is a marine age model. The old ~35 ka estimate depends on the identity of a different bed. Follow the tabulated sequence and chemical matches in [Part 1](https://doi.org/10.1029/2021GC010010) §6.3.6. N3 (~68.9 ka), N2 (~63.1 ka) and [Upper Pumice N1](../nisyros-upper-pumice/README.md) (~57.1 ka) are younger. The isolated use of Nisyros-4 with 57 ka in Part 2 conflicts with this order.

## Island surveys

I checked the survey papers and appendices, associated data records and precursor studies for coordinates and thickness tables before using the figures. No station table was recoverable for these two island surveys. The search record below lists outstanding leads. The marine records use tabulated values throughout.

### Limburg and Varekamp

[Original station maps](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5) · [Numbered labels with local crop centres](labels.csv) · [Independent registration of each inset](landmarks.csv)

![Numbered southern and northeastern labels, readings in metres and two rejected annotations](stations.png)

The 1991 maps on p. 72 give the thickness of coarse primary fallout in metres. Fig. 6a has **39** Unit 3 stations. The large 8 and 2 at the upper edge label dashed contours (C8 and C2, about 35 px tall against ~23 px for station numerals). A nearby stroke does not turn C2 into 12. Keep the small 10 intersecting the dispersal axis. Fig. 7a has **41** Unit 4 stations, including three closely spaced 3 m labels near Pali (x = 64, 62, 105 px, checked the lower hook of the third) and 12 m at U4-34. Panels 6b and 7b measure lithic size. Fig. 8 and the assumed 8 m vent and 7 cm at 120 km refer to Unit 5. The reported maxima of 15 and 12 m for Units 3 and 4 do not supply additional sites.

I interpret the 80 unqualified mapped thicknesses as complete **local** fall sections. The authors map coherent Plinian beds, distinguish lenses and small localized secondary deposits, and describe soil over Unit 4 (pp. 69–70). They supply neither truncation symbols at those points nor paired contacts for each label. This judgment allows the other lobe to be absent locally. Erosion and interbedded fines could affect the estimates. No minor lenses have additional located thicknesses. The nearest U3 and U4 labels are 2.57 km apart. The two insets give no basis to combine any measurements.

**Replay.** The papers and map supplements stay with the publishers. The drawings here use my picks and a public shoreline. For close inspection centre a window extending 70 px each way on each ledger pair. Use the unrotated scan (page 5, 597.28 × 785 pt, embedded raster 2490 × 3270). Coordinates start at the upper left, x right and y down. Render PyMuPDF clips (305,54,554,213) at 4.8 px/pt and (305,436,425,581) at 6.6 px/pt for 6a and 7a. Use raster indices after clip rounding. Labels stand in for positions where there is no dot. I reread the figures on 29 December 2026 with Poppler, independently of the first rendering. In `pdftoppm` use `-f 5 -singlefile -png` with `-r 432 -x 1830 -y 324 -W 1494 -H 954` or `-r 576 -x 2440 -y 3488 -W 960 -H 1160` respectively. The ledger preserves both readings. This was a self-check.

Use page 1 of Dietrich ESM2, `Nisyros_Map_WGS84_160916.pdf`, as the common grid. Points (u,v) on that page give WGS84 UTM 35N metres by E = 511000 + (u−500.56)/0.188747 and N = 4053000 − (v−290.24)/0.18898. For the landmark columns U,V take (730+U,970+V) in Unit 3 and (1150+U/1.6,245+V/1.6) in Unit 4. Fit E+iN = m(x−iy)+t by least squares to the five designated landmarks per inset. Hold out the other four. The kilometre bars span about 250 and 204 px. Transform EPSG:32635 to 4326, longitude first. Coefficients below are rounded for inspection.

| Unit | m | t | Fit RMS / max (m) | Check RMS / max (m) |
|---|---|---|---:|---:|
| 3 | 3.94589522−0.04863779i | 511726.845+4048249.078i | 38 / 57 | 32 / 54 |
| 4 | 4.46886055+0.07641359i | 514863.848+4053369.348i | 60 / 90 | 119 / 201 |

U3-01 at (403,68) gives (513313.7,4047961.1) m and (27.148812,36.577014)°. U4-01 at (64,134) gives (515160.1,4052775.4) m and (27.169545,36.620387)°. Allow roughly 100–250 m for position given 23–30 px numerals and control errors. Decimal places preserve the transform. U3-39 at Avlaki plots about 20 m seaward on full-resolution GSHHG. Retain the original estimate without snapping.

### Longchamp and colleagues

[Original Fig. 3a–b, p. 1341](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5) · [Paired symbols, readings and offsets](outcrops.csv) · [Control points](controls.csv)

![Island registration and the two projections of the same 13 Lower Pumice sites under alternative vent hypotheses](contacts.png)

Each panel shows the **same 13 stations** under different vent assumptions. The 11 crosses and two grain-size sampling rings each carry one black thickness. The red 2.5 labels a contour. The discussion counts 14 points for Figs. 3 and 4 but no fourteenth thickness symbol is identifiable. Fig. 4 shows clast sizes. Use the metre readings in panel a once, multiply by 100 and assign them to Unit 4 from their northeastern location and LP stratigraphy. LP09 (>3 m) and LP13 (>6 m) are partial. The other 11 lack a limit sign and the Pali reference succession shows LP between the underlying breccia and the soil below UP. Treat these as complete locally, subject to possible erosion (Dietrich, Fig. 3.81). The survey provides no individual contacts for most points.

On the unrotated 595.276 × 790.866 pt page use PyMuPDF raw character boxes with tops between 82 and 170 pt. For + and ° use the x midpoint and the baseline minus 1.53 or 5.41 pt respectively. Check each site's label and neighbours in the other panel. My Poppler reread used 720 dpi, x = 1410 and 3878, y = 815, width 1280, height 885 px. Subtract 246.756 pt from b's x to align the coast. Offsets range from 0 to 133.4 m (LP13). Both panels agree on the readings. LP12 and LP13 have distinct marks even where the ring shifts. No thickness is added across panels.

The four identical coastline paths (28, 57, 86, 115) allow reuse of the [2011 survey registration](../nisyros-upper-pumice/README.md). Translate a down by 240.949 pt. Use X = 4(x−54), Y = 4(y+240.949−310). Convert reference pixels to (u,v) = ((MapX+322)/0.7,(MapY+184)/0.7) in ESM2. The nine fit controls give E ≈ 510552.421 + 8.895908X + 0.149574Y, N ≈ 4053317.96 + 0.165499X − 9.332346Y. Fit RMS/max are 117/230 m, eight withheld checks 154/279 m. LP01 (155.821,109.751) gives (514199.9,4051866) m and (27.158790,36.612204)°. Red triangle centroids at 20 px/pt give the preferred southern vent in b (401.647,217.038 before translation) at **27.159064° E, 36.576093° N** and the northern alternative in a (199.597,148.731) at 27.176440° E, 36.599323° N.

Eight 2011 points (LP04, 06, 07, 08, 09, 10, 11, 13) fall within 150 m of 1991 U4-17, 12, 08, 05, 06, 23, 26, 36 respectively (69, 66, 71, 41, 46, 34, 19, 78 m). These are separate campaigns reporting the **same** stratigraphic unit. There are no common section identifiers. Retain both surveys, never sum them, and test possible repeated exposures by dropping either side of the eight pairs.

### Close-ups from the source pages

Each link targets the original PDF at the listed station. The second number is the reading in metres. C8 and C2 are excluded. If a reader ignores the zoom fragment, use page 5 with the ledger centres and clips above. These links keep the published images at source.

<details>
<summary>Limburg and Varekamp, Fig. 6a</summary>

[U3-01 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,358,47) | [U3-02 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,367,52) | [U3-03 · 6](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,379,56) | [U3-04 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,362,59) | [U3-05 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,374,62)

[U3-06 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,384,62) | [U3-07 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,373,69) | [U3-08 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,463,69) | [U3-09 · 2.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,345,71) | [U3-10 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,422,73)

[U3-11 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,397,75) | [U3-12 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,407,75) | [U3-13 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,418,80) | [U3-14 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,426,81) | [U3-15 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,441,81)

[U3-16 · 7](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,406,83) | [U3-17 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,355,84) | [U3-18 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,388,86) | [U3-19 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,405,90) | [U3-20 · 2.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,351,94)

[U3-21 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,469,94) | [U3-22 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,408,98) | [U3-23 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,472,101) | [U3-24 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,440,103) | [U3-25 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,399,107)

[U3-26 · 0.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,332,110) | [U3-27 · 1](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,465,110) | [U3-28 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,437,110) | [U3-29 · 6](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,420,113) | [U3-30 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,471,113)

[U3-31 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,428,115) | [U3-32 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,442,118) | [U3-33 · 10](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,433,124) | [U3-34 · 1.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,494,127) | [U3-35 · 7](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,444,136)

[U3-36 · 1.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,493,137) | [U3-37 · 0.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,480,142) | [U3-38 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,453,149) | [U3-39 · 0.5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,487,153) | [C8 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,411,43)

[C2 · 2](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,476,42)

</details>

<details>
<summary>Limburg and Varekamp, Fig. 7a</summary>

[U4-01 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,284,435) | [U4-02 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,283,442) | [U4-03 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,290,445) | [U4-04 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,326,443) | [U4-05 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,332,443)

[U4-06 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,337,442) | [U4-07 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,341,443) | [U4-08 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,328,448) | [U4-09 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,336,448) | [U4-10 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,342,448)

[U4-11 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,319,450) | [U4-12 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,325,454) | [U4-13 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,338,455) | [U4-14 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,346,456) | [U4-15 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,288,457)

[U4-16 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,334,459) | [U4-17 · 1](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,304,461) | [U4-18 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,352,464) | [U4-19 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,332,464) | [U4-20 · 1](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,291,466)

[U4-21 · 6](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,348,467) | [U4-22 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,311,469) | [U4-23 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,357,472) | [U4-24 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,300,475) | [U4-25 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,321,477)

[U4-26 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,357,477) | [U4-27 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,354,480) | [U4-28 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,371,497) | [U4-29 · 5](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,374,508) | [U4-30 · 7](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,366,509)

[U4-31 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,378,513) | [U4-32 · 7](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,366,516) | [U4-33 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,368,520) | [U4-34 · 12](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,383,522) | [U4-35 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,374,528)

[U4-36 · 8](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,380,528) | [U4-37 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,334,541) | [U4-38 · 7](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,379,541) | [U4-39 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,348,546) | [U4-40 · 4](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,382,551)

[U4-41 · 3](https://link.springer.com/content/pdf/10.1007/BF00278207.pdf#page=5&zoom=900,354,553)

</details>

<details>
<summary>Longchamp et al., Fig. 3a</summary>

[LP01 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,125,89) | [LP02 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,149,75) | [LP03 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,167,78) | [LP04 · 1.9](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,170,87) | [LP05 · 5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,176,74)

[LP06 · 1.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,185,81) | [LP07 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,190,76) | [LP08 · 2](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,192,70) | [LP09 · >3](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,197,71) | [LP10 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,212,94)

[LP11 · 3](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,214,98) | [LP12 · 8](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,223,137) | [LP13 · >6](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,230,138)

</details>

<details>
<summary>Longchamp et al., Fig. 3b</summary>

[LP01 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,371,88) | [LP02 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,396,76) | [LP03 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,413,78) | [LP04 · 1.9](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,416,86) | [LP05 · 5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,423,74)

[LP06 · 1.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,432,81) | [LP07 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,437,76) | [LP08 · 2](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,439,70) | [LP09 · >3](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,445,72) | [LP10 · 2.5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,459,94)

[LP11 · 3](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,461,98) | [LP12 · 8](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,469,136) | [LP13 · >6](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5&zoom=900,474,140)

</details>

### Local contacts at Ghrana

Dietrich ESM1 §3.3.4.1, Figs. 3.73–85, resolves fallout on either side of a debris avalanche. **U3a and U3b are local bookkeeping names** for pre- and post-avalanche fall. The numbers 28a–c vary across the figure captions. Neither the names nor the map of the combined package imply two demonstrable pulses at every southern section. All 39 unsplit Unit 3 measurements refer to the package once.

- GH-b in Fig. 3.75b has a 10 cm pumice bed above earlier pumice and below a sharp avalanche base. It sets a minimum on the basal fall and hence the local total.
- GH-c in Fig. 3.75c caps the avalanche with **up to 2 m** of fall. This limits that component alone. Retain it in the phase table, with no inferred bound on the total and no extrapolation to b.

The red and white arrows in the southwest-to-northeast view of Fig. 3.75a point to different exposures along at least 500 m of cliff. Use shoreline sector estimates 359 m apart. For ESM2 at 3 px/pt, crop (1300,1530,1560,1685) pt. The picks (506,207) and (708,231) give u = 1300 + x/3 and v = 1530 + y/3. Allow 200–500 m uncertainty. The two points fall about 50 and 5 m offshore on GSHHG. Apart from these proxies and U3-39 the island positions plot on land.

The 12–15 m succession below Arfana includes other facies. At Lefkos the 50–80 cm lag, 5–7 cm surge and 3.5 m flow fail the airfall criterion. At Plomos the origin of the 0.5 m unit f in Figs. 3.79–80 remains unclear. At Helandi, Fig. 3.84 shows minor pumice fall without a separate thickness. Keep these sites as contextual evidence only. The later Nikia obsidian fallout belongs to a different event.

## Marine sections

[Thickness table and station labels](../../sources/minoan/pangaea_937486.tsv) · [PANGAEA.937486](https://doi.org/10.1594/PANGAEA.937486) · [Cruise events](https://www.pangaea.de/expeditions/events/POS513?format=textfile) · [Deployment audit](stations.csv)

Join the 159 entries to ship deployments by event, including the cast suffix. Of 60 coring deployments (57 gravity, three box, excluding 12 multibeam events), 11 lack rows and 47 have rows without CA14. Neither group supplies a zero or upper bound. Use the precise event fixes for the remaining two. The expedition list rounds them within 1 m. Sample table offsets are 2.1 and 2.5 m. The nearest symbols in Part 1 Fig. 1b are 1.47 and 0.47 km away at map scale, using the [POS513 registration](../milos-firiplaka/README.md). The POS513-51 coordinate conflict belongs to the younger eruption.

Check [glass means](https://doi.org/10.1594/PANGAEA.937662), [shards](https://doi.org/10.1594/PANGAEA.937655), [chronology](https://doi.org/10.1594/PANGAEA.937494), the study text and sections. Both beds are undifferentiated. Glass supports attribution to this eruption but cannot establish a particular lobe or prove arrival of every phase.

| Event | Accepted constraint and basis | Competing reading tested |
|---|---|---|
| POS513_39-2, 79.46 km SW | **8 cm**, complete internal bed at 450–458 cm in the thickness table, Part 1 Table 1 and glass mean ID. The internal interval supports both contacts. | Part 2 Fig. 4a gives 455–459 cm and the text gives 4 cm. Retain this conflict. |
| POS513_52-1, 13.42 km ESE | **>21 cm**, partial. Sample 52_CC reaches the catcher. Table 3 reports the limit, Part 1 §6.3.6 and the glass mean give 279–300 cm, Part 2 reports >20 cm. The bottom of the recovery truncates the layer. | Part 1 Table 1 has 297–300 cm. Test a weaker 3 cm minimum. The tabulated zero depth is a placeholder and the 291 cm age sample does not locate a contact. |

### Search extent and open leads

On 29 December 2026 I searched Crossref, DataCite, OpenAlex, OpenAIRE, publisher and university records, accessible paper holdings, PANGAEA, RESET and drilling supplements. I paired the aliases above with Pali, Stavros, Nikia, Avlaki, core IDs, sapropels, lake, peat and borehole terms. Searches included Νίσυρος, κατώτερη κίσσηρη, κατώτερη ελαφρόπετρα, τέφρα, θαλάσσια ιζήματα, γεωτρήσεις, λίμνη, τύρφη and Λέσβος, plus İncirli, Nisiros, alt pomza, tefra, deniz, Marmara, gölü, sondaj, karot and turba. Followed the primary papers' field references and checked regional records including Lesvos Megali Limni, Tenaghi Philippon, Theopetra, LC21, Marmara MAR03 and Vinci MC27. ML-4 and other Upper Pumice evidence cannot be reassigned by name alone.

- No usable outcrop register surfaced from author and title searches for Lodise (1987), Limburg (1986) or Vroon (1986). Some archive routes failed or timed out, including Wesleyan. These remain leads for the fourteenth point, shared exposures, exact positions and contacts. [Tomlinson et al. (2012), RESET](https://intchron.org/doi/10.1016/j.jvolgeores.2012.07.004) includes LP glasses (NYS48, 110, 100, 112, 6 and 59) without additional bed thicknesses. The [Datça dataset](https://doi.org/10.17632/hgvpwt37dy.1) concerns Kyra.
- The [Hardiman (1999) abstract](https://doi.org/10.1144/GSL.SP.1999.161.01.06) gives 1–7 m isopachs. I could not verify an additional station table in the full paper. The 0.3 cm layer at 133.1–133.4 cm in TR172-26, once assigned to LP, may be Firiplaka (Part 1 §6.3.1, Part 2 §6.1). CA7 at ~36 ka conflicts with the CA14 brackets. Test the old assignment only. The [Trident report](https://web.uri.edu/wp-content/uploads/sites/916/TR172.pdf), Table 1 p. 3, gives 36°00.8′ N, 26°44.5′ E, 1240 m water and 460 cm recovery.
- As a lead screen, compare [IODP 398, Tables S3–16](https://doi.org/10.14379/iodp.proc.398.206supp.2026) glass means to Part 1 Table 1 CA14. Round to tenths. Require K₂O, SiO₂ and CaO in 3.9–4.2, 75.2–76.4 and 0.9–1.0 wt% (V,N,T), then Ba/Ce, Zr/Nb and Ce/Gd in 13.4–13.6, 9.5–11.9 and 22.9–24.7 (AK/AM, AH/AI, AM/AR). Of 1,395 numeric means, 1,009 have all six. Only two pass the three major elements. 1592A-1H-1W-15-18-AV lacks ratios and U1599B_7H-3_89-91 av2 has Ba/Ce 11.21 and Zr/Nb 5.68. No simultaneous match supports a new correlation. No drilling positions enter the register. Different analytical protocols or missing data could hide candidates.

I stopped where additional results supplied only glass, generic pumice, other eruptions, regional estimates or no retrievable section. The most informative new records would be a measured southwestern transect and original contact logs from 39-2 and 52-1.

## Geological review and sensitivity

[Case and scores](../../../eruptions/nisyros-lower-pumice/README.md) · [Section predictions](../../../docs/sections/nisyros-lower-pumice.json) · [Phase maps](../../../docs/phases/nisyros-lower-pumice.json) · [All 131 runs](sensitivity.csv)

**Interpretation.** The island supports two directions of fallout. Offshore extent is poorly constrained. The single field gives **2.497 km³ bulk**, only 0.522 km³ to the 215 cm join. The segmented continuation contributes 1.974 km³ (79.1%). Joint gives **1.583 km³** (84.3% beyond the component joins), of which 1.552 is Unit 4 and 0.0313 the southern package. Treat that split with particular caution. A source near the southern exposures allows a very short southern reach while the northeastern field extends across unsampled sea. The resulting asymmetry could reflect source geometry, preservation and sampling as well as transport. Longchamp et al. give 0.2–2.7 km³ across methods. Part 2 Table 1 gives 2.3 km³ bulk (1.4 km³ dense-rock equivalent), using the smaller southwestern reading. Shared observations preclude independent validation by agreement.

I inspected the three relief scales, labels, site positions, closed paths and the vent inside each plotted level. At island scale the thickest single contour misses much of the eastern cluster. At intermediate scale the long northeastern axis dominates. At regional scale the island network collapses visually and both offshore sites lie outside the first displayed total contour. Use the site lookup there. The long 1 and 2 cm reaches below are extrapolation diagnostics.

| Field | Levels (cm) | Inside first / eligible | Longest first-level reach and bearing |
|---|---|---:|---:|
| Single | 128, 256, 512 | 94 / 96 | 27.3 km at 51° |
| Joint | 128, 256, 512 | 93 / 96 | 21.3 km at 53° |
| Southern package | 64, 128, 256, 512 | 39 / 39 | 3.36 km at 171° |
| Northeastern fall | 256 | 52 / 54 | 11.7 km at 53° |

**Largest mismatch.** At P39-2 Single predicts 0.008 cm and Joint 0.00015 cm against 8 cm. Even the alternative 4 cm leaves a large discrepancy. At P52-1 Single gives 53.6 cm and Joint 14.9 cm against >21 cm. At LP13 both miss the >600 cm minimum (490 and 433 cm). At U4-34 the estimates are about 487 and 427 cm against 1200 cm. Sparse southwestern coverage, possible additional transport directions and marine preservation all warrant investigation. Retain the original constraints. A model residual alone cannot decide between published readings.

**Held-out evidence.** For measured sections, mean absolute log error on the segmented map is 0.613 Single versus 0.583 Joint across spatial blocks (92/92), and 0.797 versus 0.895 in the outer quarter (23/23). For minima the corresponding distances to the allowed range are 0.545 versus 0.299 (4/4) and 0.688 versus 0.398 (2/2). Joint scores 91/91 measured packages in blocks and 22/22 in the outer quarter, but only 2/3 block minima and 0/1 block ceilings. Neither Ghrana component can be mapped separately. The fit improves the mean measured block score while worsening distal error. These development comparisons leave the individual phase volumes uncertain.

**Replay of alternatives.** Use the registered phase table and the same `joint_sps.evidence.reconstruct` defaults for every variant. Omit exactly the section IDs listed in the CSV, with `no-U4` referring to the 1991 U4 survey alone. `alternate-controls` swaps fit and check sets in 2011 including the vent, `alternate-U3` and `alternate-U4` do so for the named 1991 panels, `both-controls` swaps all three. `alternate-panel` moves only LP sites to b. Nudges move the LP sites 280 m and `GH-shift` moves both proxies 200 m at 280°. `partial-LP` weakens all LP logs and `partial-east` weakens LP10–13 and U4-23, 26, 27, 34–36. `one-fall` treats all unsplit land readings as a single package, preserving Ghrana and the two cores. `sample-table` uses sample coordinates. `older39`, `short52` and `both-cores` substitute the alternative thicknesses above. `trident` adds the historical assignment only in that run.

For Single use the segmented outer crossings for maximum reach in km (1 and 2 cm) and compare the total at all original positions, including omitted ones, in the trial vent's equal-area projection. `Largest_factor` takes the greater of prediction ratio and reciprocal. The flags apply the thresholds above. The sensitivity runs vary the available evidence and assumptions. They give no statistical confidence interval.

- Of 97 individual omissions, only P39-2 crosses a flag threshold. Its removal gives 1.429 km³ Single and reduces the 1 cm reach from 168 to 131 km. Removing both cores gives **0.706 km³** and 86 km. Substituting 4 cm at 39 gives 2.041 km³, weakening 52 to >3 cm gives 1.531 km³, and changing both gives 1.364 km³. The historical TR172-26 assignment gives 1.649 km³.
- Moving to Fig. 3a gives **0.491 km³** Single and 0.608 km³ Joint. The [GVP location](https://volcano.si.edu/volcano.cfm?vn=212050) (27.1553,36.5888) gives 1.271 and 0.980. Registration alternatives, LP shifts, either close-pair deletion, the two preservation tests and shifting or removing Ghrana stay below the flags.
- Without the southern or northeastern sector, Single gives 55.64 or 0.052 km³ respectively. Dropping all 1991 points gives 40.53 km³. These extreme results show how poorly one sector alone constrains a shared field. Dropping just the 2011 survey raises Joint to 2.069 km³. Pooling land falls reduces Joint to 0.912 km³. Dropping minima or the eastern cluster reduces Single to 1.989 or 1.928 km³.

The [Atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#nisyros-lower-pumice) exposes 97 cited readings and 96 whole-section constraints. The replay CSV retains the reported minimum field when using point equivalents. The section publisher uses the actual bounds. I checked site lookup, qualifiers, source rows, CSV downloads and prediction grids. Integrated volumes match the published totals within 0.000001 km³ and grid queries at the 96 section locations agree with archived field predictions within 0.025%.
