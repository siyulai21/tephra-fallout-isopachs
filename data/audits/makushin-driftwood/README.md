# Driftwood Pumice at Makushin, Unalaska Island

[Reconstruction and holdouts](../../../eruptions/makushin-driftwood/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood) · [Reported](../../inputs/makushin-driftwood-reported.csv) · [Fitting](../../inputs/makushin-driftwood-fitting.csv) · [Phase readings](../../inputs/makushin-driftwood-phases.csv) · [Checksums](provenance.json)

The 66 sections constrain the whole explosive fall. Only 17 appear to preserve the full local bed. The three thickest readings are **minima** in northern valleys. Losing the northern group cuts the bulk estimate by two thirds. There is no measured offshore limit on that lobe.

## Which fall?

Use the stratigraphic marker and its position above the older valley deposits. Follow [Lerner (2010), pp. 348–351, Figs. 1–2](https://avo.alaska.edu/pdfs/cit5032.pdf) from fine tan, inversely graded basal pumice (PL) through coarse main pumice (PM), mixed pumice, scoria and lithics (PU), to the dark vitric ash (Mcap). Ash fills voids in the lapilli and the top is often reworked. Count only separately measurable primary beds. Exclude subjacent yellow and other earlier ashes, Makushin Valley pyroclastic currents, younger black ashes, fluvial sediment, soil and redeposited material. Keep Nateekin separate given its Akutan correlation in Larsen et al., p. 4. Use the [AVO summit](https://avo.alaska.edu/volcano/makushin) at 53.88707° N, 166.93202° W as a common proxy within the roughly 3 km caldera.

**Age is unresolved.** The catalogue uses the approximate 7,900 cal yr BP label of [Larsen et al. (2026), p. 1](https://doi.org/10.14509/32059). [Bean (1999), §5.1, Figs. 4.11 and 4.15 and Table 6.1](https://avo.alaska.edu/pdfs/Makushin.pdf) places 96MAK41-08 peat (7,740 ± 60 radiocarbon yr BP) under pumice 09. The text uses younger peat at 96MAK28-14 (5,070 ± 160) above the marker as a limiting date. The table calls this a maximum for thick pyroclastic deposits. [AVO's event record](https://avo.alaska.edu/eruption/makushin-driftwood-pumice) heads the event 6400 BCE and also gives bounds of 6,400 ± 20 and 5,070 ± 160 radiocarbon yr BP (7,417–7,271 and 6,498–6,215 cal yr BP). These dates and the published ~7.7 and ~8.5 ka descriptions cannot all be read as the same calendar age. No averaging or recalibration here.

## Field logs, 2011–24

Credit Larsen, Schaefer, Dietterich, Vallance, Rosenkrans, Van Eaton, Wallace, Kleiner and Hatfield, State of Alaska DNR, Division of Geological & Geophysical Surveys, RDF 2026-12, pp. 1–4. See the [workbooks, edition and use conditions](../../sources/unalaska-holocene/README.md) and [sample identity audit](../unalaska-holocene/identities/README.md). The ZIP and report downloaded 27 December 2026 match the archived hashes. Replay the twelve workbooks with `python -S -m benchmarks.unalaska_holocene_sources --archive PATH_TO_ZIP`.

The [layer ledger](layers.csv) uses worksheet row numbers including the heading. Of 2,344 layers, 75 in 44 sections name Driftwood in the attribution field. Searching descriptions as well for “drift” without case distinction gives 110 rows in 66 sections. Row 1274 adds a described ash contact. Of these 111 rows, 75 contribute to 45 totals. The other 36 have explicit dispositions. Join section headers to the 164 GPS stations, carrying the station through its own log only. Read both logging directions. Of 528 sample descriptions, 56 mention Driftwood. Additional leads include 11MKJFL011/014/017, 12MKJFL010, 15MKJFL007/009/010, 18MKJRS007, 18MAKJV155, 23MKJFL559/571A and MAKJV16-63. A specimen or repeat analysis alone supplies no new bed width.

Use handheld NAD83 coordinates as WGS84 proxies at survey precision. The seven decimals permit replay. Check against red symbols in Fig. 2, p. 3, with
`pdftoppm -scale-to 1450 -f 5 -l 5 -singlefile -png -y 265 -H 500 -x 126 -W 880 rdf2026_012.pdf map2`.
Pixel axes go right and down from the crop's top left. For u = longitude + 167 and v = latitude − 54 the fitted pixel is (161.6823 + 510.3670u + 164.0586v, 153.9417 + 97.4537u − 861.2134v). The following 17 station picks constrain the affine fit.

```text
15MKJRS508 177 191   11MKJFL032 319 195   12MKJFL038 148 213
18MKJRS010 136 237   12MKJFL006 439 281   23MKJFL572 518 279
24MKJFL592 594 241   23MKJFL579 567 377   11MKJFL021 227 310
23MKJFL574 267 340   12MKJFL019 151 313   12MKJFL018 144 304
23MKJFL573 495 325   23MKJFL570 438 317   23MKJFL571 487 298
13MKJRS315 221 333   24MKJFL586 656 166
```

Overprinting leaves 84 groups for 109 reported sections (four-connected areas of at least four pixels, red > green and blue by >50 each, centres at half pixels). D0150 projects to (186.58, 208.43), 0.47 px from a red centre. Every retained station lies within 2.7 px of a group, roughly one symbol radius or 0.13 km. This checks plotting consistency only. The two conspicuous misses, 23MKJFL566 and 575, supply no accepted thickness. No phase requires a separate map registration.

## Sums, bounds and returns

A section shares one coordinate across its disjoint readings. `PL+PM+PU` denotes the local pumice and scoria package when its internal contacts cannot be parsed. A pinch-out within it is possible. Use `undifferentiated` for an unresolved ash or mixed bed and `ALL` only for the explicit graded aggregate at D0150. A question mark in the log or an uncertain unit association carries through as ambiguous. A complete measured component can still sit in a partial section.

Classify a discrete local fall as complete where soil, an unrelated unit, documented contacts or internal succession indicate both limits. This includes thin intact distal markers with no separately recognizable cap. For example D0951 has a described basal transition and 28 cm of soil above. D0250 is an inference from five successive tagged beds through the fine top at the log edge. Truncation, unresolved continuation, an isolated component or doubtful preservation gives a partial section. See the individual decisions in the ledger and CSV citations. The 82 readings comprise 25 from complete sections and 57 from partial ones. Preserve both endpoints of local ranges. A partial section transfers only its low endpoint as a minimum on the event. Fit all 49 minima at their stated values and score them separately as exceedances. The other 17 totals are 13 measurements and four ranges.

| Section | Arithmetic in cm and decision |
|---|---|
| D0077 | Layers 80 through 77 give 2 + 12 + 11 + 11 = 36. Test the possibility that the basal tan ash precedes PL. |
| D0150 | The basal 15 grades into 85 ending in dark ash. Keep 100 once. |
| D0530 | Missing base. At least 50 + 0.5 + 0.5 + 0.5 + 1.5 + 4 = 57. Omit fill 531 within the pumice. |
| D1275 | Add only the basal centimetre of dark ash in 1274 to 2 of pumice. Test overlap. |
| D1517 | 6.5 + 0.5 of pumice and 1 + 2 + 0.2 + 1.5 of dark ash give at least 11.7. Exclude reworked 1516 and 1520. |
| D1654 | Waterfall Valley. Convert 2 m and 0.5 m, retain intervening 15 cm of black scoria. At least 200 + 15 + 50 = 265 up to reworking. Stop before cobbly 1657. Test without spattery material and cap. |
| D1687 | 1.5–2 beneath a separate 0.3 of ash gives 1.8–2.3. |

Rows 241 and 1982 contain placeholders. Rows 971, 1360, 1623 and 2195 lack a usable width. At 1625 the placeholder concerns grain size and the stated 16 cm minimum survives. The flooded excavation at 1483 supplies no second measurement. D1377 keeps only the possible fall between two currents. At D0822 row 825 gives a 7 cm total for its internally banded bed. Count that bed once and add the separately logged 1, 2 and 2 cm units 824–822 above it. Soil separates the lower candidate 829.

Prefer the distinct return log D0876 to scattered pumice in 46 and 50, and D1275 to 61 within 13 m. Use D0510 once across JV051 and 13MKJRS307, D0653 (4 cm) over the tentative 3 cm revisit at 13MKJRS323, and D1687 once for JV155 and 23MKJFL555. Proximity alone cannot combine exposures. D0951 is explicitly 100 ft farther up the road from station 13MKJRS301 (D0876). The GPS points differ by only 11 m. Keep the two logged cuts separate. In the upper valley the description for D0530 says it is by 96MAK32 (B05). Their positions differ by about 91 m and the newer section lacks its base.

Other close pairs include D0077/D2255 (38 m), D0097/D1009 (30 m), D0301/D1826 (28 m), D0349/D1773 (75 m), D0437/D2213 (16 m), D0479/B10 (45 m) and D1303/B15 (65 m). The survey years, differing bed descriptions or station locations leave their identity uncertain. Keep their own measurements separate and check the effect of removing one from each pair together with B05. Potential dependence may make apparent prediction skill optimistic.

All 66 coordinates fall on land in the full-resolution GSHHG mask. Shoreline simplification puts B17 in water at high resolution and D1275, B12 and B13 in water at intermediate resolution. Compare Hog Island and the harbour at the closest atlas scale. Keep the original GPS positions and the standard shoreline.

## Earlier field survey, 1996–97

[Bean, University of Alaska Fairbanks thesis, AVO 655](https://avo.alaska.edu/pdfs/Makushin.pdf) gives GPS positions in Table 2.1, site maps in Figs. 4.8, 4.10, 4.14 and 4.16, columns in chapter 4 and a correlation map in Fig. 5.2a. I found no station thickness table there. Table 7.1 is chemical data. The [reading ledger](bean.csv) covers 20 free-standing cm values on the map and two further logs. It links each to the chosen GPS row. These older measurements resolve the pumice marker only. Treat the 21 retained sections as partial. Do not add labels on contours, derive thickness from a line, extend a regional description to an extra site or combine neighbouring coordinates.

![Numbered reading centres and candidate GPS ties with enlargements of the valleys, Lava Ramp and harbour](stations.png)

The figure above replots the numeric ties. To check the original marks use the linked thesis and the pixel windows below. The thesis plates and crops remain outside this repository. I reread the marks on 27 December 2026, including an enlargement of the harbour. This was a self-check. The overlapping twos remain the least secure count.

* [Fig. 5.2a, page 64](https://avo.alaska.edu/pdfs/Makushin.pdf#page=64). Render the unrotated 612 × 792 pt page with PyMuPDF, matrix (3, 3), clip (105, 108, 545, 385). The 1320 × 831 crop has its origin at upper left. For a detail view use ±30 px around LabelX, LabelY. Crosses (260,155), (905,176), (242,701) and (890,723) give respectively 167° W and 166°30′ W at 54° N, then the same pair at 53°45′ N. Least squares on [x,y,1] gives longitude ≈ 0.0007726153x + 0.0000233251y − 167.203908 and latitude ≈ 0.0000151986x − 0.0004569974y + 54.066780. Assume the GPS datum on this panel. Four fitted residuals are under 41 m at about 51 m/px. There are no further independent grid checks. Western B01–02 and eastern B19–20 lie beyond the control quadrilateral.
* Read table entries as minutes and seconds following 53° N and 166° W, carrying the extra degree in 10508 to 167°05′08″. Normalize the repeated degree symbol at B10 and 50′60″ at B19. B06 uses the second column for 96MAK31. Apply PROJ NAD27 to WGS 84 (21), EPSG 4267 to 4326, longitude first. For example B01 at (143,351) reads 4 cm and plots at 167.08524° W, 53.90855° N in NAD27, 32 m from 96MAK29. Its GPS position converts to 167.08782° W, 53.90732° N. Store the converted GPS positions. Label-to-station displacements of 32–523 m reflect placement and uncertain associations.
* B03–04 (70, 100) and B05–06 (210, 250) follow the north–south order in each pair. The southern 250 plots almost equally near both stations. Keep the two logs separate and test a swap. The northwestern 70 at 96MAK16 is within 5 m of D0150 after datum conversion. Retain only D0150 there. B11 and B14 are provisional nearest matches. B12–13 and B15–16 are two pairs of 2 cm labels. Test thinning out the harbour cluster. Printed 100 at B04 and 20 at B08 exceed the apparent log widths. Prefer the explicit cm readings and check the thinner alternative. Do not measure across the scale break at 96MAK31.
* [Fig. 4.15, page 47](https://avo.alaska.edu/pdfs/Makushin.pdf#page=47). Render the 792 × 612 pt page at (2.3, 2.3), clip (68,112,615,250), giving 1259 × 318 px. On the unbroken parts of the columns, 1 m spans y ≈ 32–205. The A beds at 96MAK41 (x ≈ 941, y ≈ 245–263) and 96MAK06B (x ≈ 381, y ≈ 109–118) give 18 and 9 px, about 10.4 and 5.2 cm. Allowing about two pixels on the widths and rounding out gives 8–12 and 3–7 cm. Transfer only 8 and 3 as event floors.

## Search and limits, 27 December 2026

I checked the [AVO bibliography](https://avo.alaska.edu/volcano/bibliography/makushin), references 655, 5032, 13521 and 15121, DGGS, Google Drive, OpenAlex and Crossref. Queries included “Makushin Driftwood pumice”, “Unalaska Holocene tephra”, “11MKJFL007”, “15MKJFL012”, “Unangam Tunuu Unalax̂ska volcano ash”, “Уналашка вулкан пемза Макушинская сопка пеплопады” and “вулкан Макушина Уналашка пепел тефра озера Берингово море”. Some queries were rate limited. The [2020 chronology](https://doi.org/10.1007/s00445-020-01412-5) and [DGGS MP 164](https://doi.org/10.14509/29847) lead back to earlier correlations and mapped extents. The distribution database reproduces Bean contours.

Lerner's Keck column is idealized. The study used interpolated points and omitted the cap from the volume calculation. AVO summarizes [Lerner et al. (2018)](https://doi.org/10.1016/j.jvolgeores.2018.05.006) as roughly 0.3–1.6 km³ of pumice and scoria. Their full paper and supplements were unavailable for station reconciliation. Do not transfer the summary as a constraint. The Lerner field register and Vallance continuation logs are the priorities for checking repeats, basal ash, cap thickness and disturbance.

Receiving searches included Dutch Harbor, Amaknak and [Margaret Bay archaeology](https://doi.org/10.1353/hub.2010.a408129) (metadata), Akutan, Unalaska peat, bogs and lake cores, Umnak Plateau ash, Bering Sea cruises and boreholes. Wilbur's [Sanak Island dissertation](https://rave.ohiolink.edu/etdc/view?acc_num=antioch1395927847) describes Peak Lake beds including a thick basal lapilli deposit without a secure Driftwood tie. I could not retrieve the [Expedition 323](https://publications.iodp.org/proceedings/323/101/101_.htm) U1339–42 chapters. The [U1341B abstract](https://openalex.org/W7234644958) allows multiple sources. No additional attributable measured section emerged, so no offshore station or absence enters the fit.

## Influence and prediction

I fixed the sections, nine standard splits and sensitivity choices before fitting. The following 92 local screens including the reference used accelerated Steered Phase Shapes with 720 bearings and 193 radii. The last two columns give maximum distances to the displayed contours over all bearings. The comparison uses the same anchored segmented exponential procedure throughout. It tests evidence choices separately from the [published holdouts and thinning laws](../../../eruptions/makushin-driftwood/README.md).

| Input change | Bulk km³ | 8 cm km | 32 cm km |
|---|---:|---:|---:|
| Reference | 0.635 | 45.6 | 22.5 |
| Omit Bean | 0.347 | 37.6 | 15.9 |
| Omit DGGS | 0.357 | 45.4 | 18.2 |
| Omit all minima | 0.149 | 19.8 | 7.4 |
| Omit D0150, D0530, D1654 and B04–06 | 0.206 | 24.9 | 1.4 |
| Omit western B01–02, D0822, D1377 | 0.472 | 38.4 | 19.6 |
| Omit D1086, D1143, D1275, D1517, D1377 for disturbance or association | 0.779 | 55.7 | 26.6 |
| Omit possible repeats D1009, D0301, D0437, D2255, D1773, B05, B10, B15 | 0.630 | 52.0 | 24.2 |
| Use 45, 3, 8 and 3 cm floors at B04, B08, B21 and B22 | 0.622 | 51.1 | 22.7 |
| Exchange B05 and B06 readings | 0.636 | 45.7 | 22.6 |
| Reduce D0097, D0530, D1517, D1654, D1687, D1730 and D1275 to floors of 5, 50, 6.5, 215, 1.5, 1 and 2 cm | 0.619 | 45.0 | 22.4 |

Single omissions span 0.488 (D1654) to 0.718 km³ (D1143). Using the 200 cm pumice alone at D1654 gives 0.618. Removing the 2 cm basal candidate at D0077 gives 0.635. Substituting floors of 5, 3, 4, 13 and 70 at D0822, D0653, D0876, D0510 and D0150 gives 0.561. Including possible additional ash at D0121, D0479, D0721 and D0510 gives 0.627. Omitting the 19 sites east of 166.60° W gives 0.416. Moving all Bean positions 500 m per axis NE or SW gives 0.622–0.653. Moving the vent 1 km along each cardinal direction gives 0.500–0.632. Artificially doubling every minimum gives 1.279 km³. This last stress test illustrates missing-section risk and supplies no correction factor.

The 128 cm loop encloses the high valley readings. The thin lobe runs far beyond the island. In the withheld northern block the median at D0077 is 9.17 cm (95% limits 2.56–32.77) against 36 measured. At D1654 it is 8.72 cm against at least 265. The field misses the sharp northern maximum without those logs. The primary estimate places 39.3% beyond the anchor. Power and Weibull extrapolations each give about 4.54 km³. These are substantial uncertainties even though the mapped trend toward the harbour agrees with the field gradient.

Only PL+PM+PU has sufficient direct support for a pooled map (45 readings). The joint fit assigns 0.6744 km³ to that package and 0.03372 km³ to unassigned fallout, informed by ten positive differences among 17 complete sections. The excess cannot identify Mcap alone. On common withheld measurements, joint mean absolute log error increases from 0.626 to 1.203 for spatial blocks and from 0.334 to 0.892 distally. Retain the single-field estimate as primary.

Replay the disjoint phase sums with `python -m benchmarks.verify_sources --case makushin-driftwood` and check the layer, station and sum ties with `python -m pytest -q tests/test_phases_schema.py -k driftwood`.
