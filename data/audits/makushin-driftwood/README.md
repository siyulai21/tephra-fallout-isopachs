# Driftwood Pumice at Makushin, Unalaska Island

[Reconstruction and holdouts](../../../eruptions/makushin-driftwood/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood) · [Reported](../../inputs/makushin-driftwood-lerner-reported.csv) · [Fitting](../../inputs/makushin-driftwood-lerner-fitting.csv) · [Phase readings](../../inputs/makushin-driftwood-lerner-phases.csv) · [Checksums](lerner-provenance.json)

The **85 sections** combine 45 from Alaska DGGS, 21 from Bean and 19 from Lerner. They provide 137 disjoint measurements or bounds. After the [contact review](#overland-drive-and-adjacent-beds), 28 sections appear to preserve the whole local fall. The three thickest readings are northern **minima**. No offshore survey defines the limit of that lobe.

The [earlier edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/815f20d49435d62e877b513f346eacced81519de/data/audits/makushin-driftwood) had 66 sites and 82 phase rows. This revision adds 56 components (12 PL, 19 PM, 14 PU and 11 Mcap) and corrects one previously fitted section, D1517. The [original layer decisions](layers.csv) and [earlier checksums](provenance.json) preserve the 11.7 cm interpretation. The [sensitivity comparison](#influence-and-prediction) separates that change from the new coverage.

## Which fall?

Use the stratigraphic marker and its position above the older valley deposits. Follow [Lerner (2010), pp. 348–351, Figs. 1–2](https://avo.alaska.edu/pdfs/cit5032.pdf) from fine tan, inversely graded basal pumice (PL) through coarse main pumice (PM), mixed pumice, scoria and lithics (PU), to the dark vitric ash (Mcap). Ash fills voids in the lapilli and the top is often reworked. Count only separately measurable primary beds. Exclude subjacent yellow and other earlier ashes, Makushin Valley pyroclastic currents, younger black ashes, fluvial sediment, soil and redeposited material. Keep Nateekin separate given its Akutan correlation in Larsen et al., p. 4. Use the [AVO summit](https://avo.alaska.edu/volcano/makushin) at 53.88707° N, 166.93202° W as a common proxy within the roughly 3 km caldera.

**Age is unresolved.** The catalogue uses the approximate 7,900 cal yr BP label of [Larsen et al. (2026), p. 1](https://doi.org/10.14509/32059). [Bean (1999), §5.1, Figs. 4.11 and 4.15 and Table 6.1](https://avo.alaska.edu/pdfs/Makushin.pdf) places 96MAK41-08 peat (7,740 ± 60 radiocarbon yr BP) under pumice 09. The text uses younger peat at 96MAK28-14 (5,070 ± 160) above the marker as a limiting date. The table calls this a maximum for thick pyroclastic deposits. [AVO's event record](https://avo.alaska.edu/eruption/makushin-driftwood-pumice) heads the event 6400 BCE and also gives bounds of 6,400 ± 20 and 5,070 ± 160 radiocarbon yr BP (7,417–7,271 and 6,498–6,215 cal yr BP). These dates and the published ~7.7 and ~8.5 ka descriptions cannot all be read as the same calendar age. No averaging or recalibration here.

## Field logs, 2011–24

Credit Larsen, Schaefer, Dietterich, Vallance, Rosenkrans, Van Eaton, Wallace, Kleiner and Hatfield, State of Alaska DNR, Division of Geological & Geophysical Surveys, RDF 2026-12, pp. 1–4. See the [workbooks, edition and use conditions](../../sources/unalaska-holocene/README.md) and [sample identity audit](../unalaska-holocene/identities/README.md). The ZIP and report downloaded 27 December 2026 match the archived hashes. Replay the twelve workbooks with `python -S -m benchmarks.unalaska_holocene_sources --archive PATH_TO_ZIP`.

The [layer ledger](lerner-layers.csv) uses worksheet row numbers including the heading. Of 2,344 layers, 75 in 44 sections name Driftwood in the attribution field. Searching descriptions as well for “drift” without case distinction gives 110 rows in 66 sections. Row 1274 adds a described ash contact. Of these 111 rows, 70 contribute to 45 totals. The other 41 have explicit dispositions. Join section headers to the 164 GPS stations, carrying the station through its own log only. Read both logging directions. Of 528 sample descriptions, 56 mention Driftwood. Additional leads include 11MKJFL011/014/017, 12MKJFL010, 15MKJFL007/009/010, 18MKJRS007, 18MAKJV155, 23MKJFL559/571A and MAKJV16-63. A specimen or repeat analysis alone supplies no new bed width.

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

Classify a discrete local fall as complete where soil, an unrelated unit, documented contacts or internal succession indicate both limits. This includes thin intact distal markers with no separately recognizable cap. For example D0951 has a described basal transition and 28 cm of soil above. D0250 is an inference from five successive tagged beds through the fine top at the log edge. Truncation, unresolved continuation, an isolated component or doubtful preservation gives a partial section. See the individual decisions in the ledger and CSV citations. The 137 readings comprise 59 from complete sections and 78 from partial ones. Preserve both endpoints of local ranges. A partial section transfers only its low endpoint as a minimum on the event. The comparison survey fits 57 minima at their stated values and scores them separately as exceedances. The other 28 totals are 24 measurements and four ranges.

| Section | Arithmetic in cm and decision |
|---|---|
| D0077 | Layers 80 through 77 give 2 + 12 + 11 + 11 = 36. Test the possibility that the basal tan ash precedes PL. |
| D0150 | The basal 15 grades into 85 ending in dark ash. Keep 100 once. |
| D0530 | Missing base. At least 50 + 0.5 + 0.5 + 0.5 + 1.5 + 4 = 57. Omit fill 531 within the pumice. |
| D1275 | Add only the basal centimetre of dark ash in 1274 to 2 of pumice. Test overlap. |
| D1517 | **≥6.5** from 1523 alone. The older sum included 0.5 of pumice and 1 + 2 + 0.2 + 1.5 of ash within likely reworked material. |
| D1654 | Waterfall Valley. Convert 2 m and 0.5 m, retain intervening 15 cm of black scoria. At least 200 + 15 + 50 = 265 up to reworking. Stop before cobbly 1657. Test without spattery material and cap. |
| D1687 | 1.5–2 beneath a separate 0.3 of ash gives 1.8–2.3. |

**Why D1517 changed.** At 15MKJRS506, [Samples](../../sources/unalaska-holocene/samples.csv) 313 (506s) describes probable reworking down to the top of the large pumice layer. Rows 314–315 (506t–u) identify mixing and likely reworking within that interval, including ash 1519. In [Layers](../../sources/unalaska-holocene/layers.csv), pumices 1516 and 1520 have reworked contacts. A planar contact or good sorting inside this interval cannot establish a primary cap. Retain only the yellow lapilli bed on soil (1523, 506v, sample 316). It is the thickest pumice below 506s and the one identified as probable direct fall. Withhold 1517–1519 and 1521–1522 together, preserving their widths in the earlier edition. Use the original section ID for continuity.

Rows 241 and 1982 contain placeholders. Rows 971, 1360, 1623 and 2195 lack a usable width. At 1625 the placeholder concerns grain size and the stated 16 cm minimum survives. The flooded excavation at 1483 supplies no second measurement. D1377 keeps only the possible fall between two currents. At D0822 row 825 gives a 7 cm total for its internally banded bed. Count that bed once and add the separately logged 1, 2 and 2 cm units 824–822 above it. Soil separates the lower candidate 829.

Prefer the distinct return log D0876 to scattered pumice in 46 and 50, and D1275 to 61 within 13 m. Use D0510 once across JV051 and 13MKJRS307, D0653 (4 cm) over the tentative 3 cm revisit at 13MKJRS323, and D1687 once for JV155 and 23MKJFL555. Proximity alone cannot combine exposures. D0951 is explicitly 100 ft farther up the road from station 13MKJRS301 (D0876). The GPS points differ by only 11 m. Keep the two logged cuts separate. In the upper valley the description for D0530 says it is by 96MAK32 (B05). Their positions differ by about 91 m and the newer section lacks its base.

Other close pairs include D0077/D2255 (38 m), D0097/D1009 (30 m), D0301/D1826 (28 m), D0349/D1773 (75 m), D0437/D2213 (16 m), D0479/B10 (45 m) and D1303/B15 (65 m). The survey years, differing bed descriptions or station locations leave their identity uncertain. Keep their own measurements separate and check the effect of removing one from each pair together with B05. Potential dependence may make apparent prediction skill optimistic.

All 85 coordinates fall on land in the full-resolution GSHHG mask. Shoreline simplification puts B17 in water at high resolution and D1275, B12 and B13 in water at intermediate resolution. Compare Hog Island and the harbour at the closest atlas scale. Keep the original GPS positions and the standard shoreline.

## Earlier field survey, 1996–97

[Bean, University of Alaska Fairbanks thesis, AVO 655](https://avo.alaska.edu/pdfs/Makushin.pdf) gives GPS positions in Table 2.1, site maps in Figs. 4.8, 4.10, 4.14 and 4.16, columns in chapter 4 and a correlation map in Fig. 5.2a. I found no station thickness table there. Table 7.1 is chemical data. The [reading ledger](bean.csv) covers 20 free-standing cm values on the map and two further logs. It links each to the chosen GPS row. These older measurements resolve the pumice marker only. Treat the 21 retained sections as partial. Do not add labels on contours, derive thickness from a line, extend a regional description to an extra site or combine neighbouring coordinates.

![Numbered reading centres and candidate GPS ties with enlargements of the valleys, Lava Ramp and harbour](stations.png)

The figure above replots the numeric ties. To check the original marks use the linked thesis and the pixel windows below. The thesis plates and crops remain outside this repository. I reread the marks on 27 December 2026, including an enlargement of the harbour. This was a self-check. The overlapping twos remain the least secure count.

* [Fig. 5.2a, page 64](https://avo.alaska.edu/pdfs/Makushin.pdf#page=64). Render the unrotated 612 × 792 pt page with PyMuPDF, matrix (3, 3), clip (105, 108, 545, 385). The 1320 × 831 crop has its origin at upper left. For a detail view use ±30 px around LabelX, LabelY. Crosses (260,155), (905,176), (242,701) and (890,723) give respectively 167° W and 166°30′ W at 54° N, then the same pair at 53°45′ N. Least squares on [x,y,1] gives longitude ≈ 0.0007726153x + 0.0000233251y − 167.203908 and latitude ≈ 0.0000151986x − 0.0004569974y + 54.066780. Assume the GPS datum on this panel. Four fitted residuals are under 41 m at about 51 m/px. There are no further independent grid checks. Western B01–02 and eastern B19–20 lie beyond the control quadrilateral.
* Read table entries as minutes and seconds following 53° N and 166° W, carrying the extra degree in 10508 to 167°05′08″. Normalize the repeated degree symbol at B10 and 50′60″ at B19. B06 uses the second column for 96MAK31. Apply PROJ NAD27 to WGS 84 (21), EPSG 4267 to 4326, longitude first. For example B01 at (143,351) reads 4 cm and plots at 167.08524° W, 53.90855° N in NAD27, 32 m from 96MAK29. Its GPS position converts to 167.08782° W, 53.90732° N. Store the converted GPS positions. Label-to-station displacements of 32–523 m reflect placement and uncertain associations.
* B03–04 (70, 100) and B05–06 (210, 250) follow the north–south order in each pair. The southern 250 plots almost equally near both stations. Keep the two logs separate and test a swap. The northwestern 70 at 96MAK16 is within 5 m of D0150 after datum conversion. Retain only D0150 there. B11 and B14 are provisional nearest matches. B12–13 and B15–16 are two pairs of 2 cm labels. Test thinning out the harbour cluster. Printed 100 at B04 and 20 at B08 exceed the apparent log widths. Prefer the explicit cm readings and check the thinner alternative. Do not measure across the scale break at 96MAK31.
* [Fig. 4.15, page 47](https://avo.alaska.edu/pdfs/Makushin.pdf#page=47). Render the 792 × 612 pt page at (2.3, 2.3), clip (68,112,615,250), giving 1259 × 318 px. On the unbroken parts of the columns, 1 m spans y ≈ 32–205. The A beds at 96MAK41 (x ≈ 941, y ≈ 245–263) and 96MAK06B (x ≈ 381, y ≈ 109–118) give 18 and 9 px, about 10.4 and 5.2 cm. Allowing about two pixels on the widths and rounding out gives 8–12 and 3–7 cm. Transfer only 8 and 3 as event floors.

## Lerner field sections, 2009

[Lerner, Crowley, Nicolaysen and Hazlett (2018), pp. 362–377](https://doi.org/10.1016/j.jvolgeores.2018.05.006) · [Table A1 workbook](https://ars.els-cdn.com/content/image/1-s2.0-S0377027317305711-mmc2.xlsx) · [Appendix 3, Figs. A1–A2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027317305711-mmc1.docx) · [Row and site ledger](lerner.csv)

On 27 December 2026 I located the two publisher supplements by the Crossref article identifier S0377027317305711. I checked all six sheets, the appendix captions, both original transects and the numbered station insets. The article body was unavailable. The ledger gives the numeric observations and our decisions. Use the publisher copies for the underlying analyses and graphics.

### How to read the table

Use worksheet `1_Sites,thickness,componentry`. Table A1 rows 4–171 give **19 AL09 stations**. Headers in A–D identify the site, UTM metres and elevation. Columns E–G give specimen, bed and thickness in **cm**. J is sample mass in grams. Use the bed label in F even if a specimen ID is absent. Each header starts a fresh log. Read from the base up within the Driftwood package. Exclude underlying mafic and silicic ashes, soils, the surge at row 23 and younger ashes, including the second overlying mafic ash at 121. No sum crosses a site boundary.

The ledger lists every component row in native order. A dash repeats a missing thickness. An empty phase column has no separately listed bed. Neither contributes a zero. Keep numeric G values at the workbook's one-decimal precision (format 164, `0.0`). Add these components as decimal numbers. The G header checks the sum and contributes no additional thickness. Four displayed sums differ from the displayed header by 0.1 cm. For 02, 09, 10 and 13 the sums are 79.5, 61.9, 73.9 and 91.2 against 79.6, 61.8, 73.8 and 91.3 cm. The unrounded sums and headers differ by less than 0.06 cm throughout. Using the four headers in a separate fit checks the rounding choice.

**Ten whole local sequences.** At 03, 04, 07, 09, 15 and 16 the logs cover PL through Mcap. At 14, PM rests above the older ash and PU and Mcap follow. At 11, 12 and 19, PM (total) and Mcap span the designated deposit. Fig. A2 explicitly finds no identifiable PL or PU at 12 and 19. For 11, 17 and 18 retain the PM label with ambiguous phase attribution because an unresolved pumice package is possible. Completeness follows the local succession between the preceding ash and the separately recorded cap. Intact preservation remains an inference except where the surrounding units also establish both contacts.

**Nine partial sequences.** Fig. A1 records caps at 01, 02, 05 and 06 without tabulated widths. The stream bank at 05 may account for unusually thin fall. The subtotal at 01 reads 120.50 cm on both transects but the three table components sum to 116.4 cm. Use the tabulated value as a floor. At 08 the PL sample has mass 29.09 g, a glass analysis in Tables A4–A5 and a dash for thickness in G70. Fig. A2 shows PL and labels the pumice 89.41 cm. PM and PU alone sum to 87.0 cm. Adding the documented 10.5 cm cap to those two units already reproduces G65 (97.5 cm). Keep ≥97.5. A PL thickness by subtraction would assume the conflicting plot and table used the same correction.

At 10, 13 and 18 the Mcap cells G92, G116 and G164 carry dashes. At 17 only PM is listed. Retain floors at all four. Fig. A2 shows a cap at 10, but that panel also draws about 2 cm at 19 where the table explicitly gives 3, and the 08 subtotal disagrees with the table. Treat those marks as stratigraphic evidence. No thickness is taken from a drawn bar, contour or interpolation.

Rows 175–183 are **nine repeat Bean sites**, identified by the note in A173. The [ledger](lerner.csv) crosswalk follows the local groups, labels and north–south order, including B03 represented by D0150. The matching of the three southeastern 20 cm labels to B08, B11 and B10 is provisional. Use Bean's station fixes in preference to estimated map positions. The third-party redraw adds no new locations.

### Positions and nearby exposures

Interpret UTM 03U as northern zone 3 with latitude band U. The sheet does not specify a datum. Assume WGS84, EPSG 32603 to 4326 with easting first. For example (398927, 5972522) at 19 gives 166.5379848° W, 53.8912836° N. Keep seven decimal places for replay. All 19 lie on land at the full, high and intermediate GSHHG tiers. AL09-11 and 12, the closest new pair, are 177 m apart. The nearest older accepted survey point to either is D0183, 76 and 101 m away. That later pumice alone measures ≥60 cm and its mottled overlying ash lacks attribution. Keep the three cuts distinct given their positions and different logs. Likewise 16, with 129 cm, is 210 m from D1654 (≥265 cm).

Check the transect labels against the GPS register with [vent_ranges](../../../benchmarks/vent_ranges.py). The 13 unique printed distances, in km for 01–06, 08–10, 12, 15–16 and 19 respectively, are 9.62, 10.19, 8.60, 8.23, 9.76, 9.96, 9.94, 9.75, 10.30, 10.19, 9.54, 8.76 and 25.91. With ±0.005 km rounding only, 06 and 01 differ by at least 330 m across a 324 m separation. A 10 m allowance per fix removes that sole pair conflict. This checks compatibility, without estimating GPS precision. Relative to the catalogue summit the distances differ by less than 0.07 km. Bearings on the northern panels run several degrees clockwise from geodesic bearings. Retain the tabulated fixes.

### Thick eastern beds

At **AL09-18** G153 and G163 both store 14.9999988… cm. This is 15 cm of PM (total) above a separate 0.5 cm silicic ash. The 80.32 g in J163 is a sample weight. At **AL09-19** G165 gives 19 cm, with 15.9999987… and 2.9999998… in G168–169 between unrelated ashes. Fig. A2 prints 16.00 cm of pumice before the cap and describes substantial eastward transport. Both PM samples have their largest mass fraction in the 0.25–0.125 mm class (52.7% and 38.3%, column T). The column headings, independent component sums and grain sizes support the authors' thicknesses. The supplement has no matching glass analyses for these sites. A named bed can still be miscorrelated or locally concentrated.

Compare the 2 cm Bean markers B17 and B16, respectively 384 m and 1.11 km away. The Dora Street section 13MKJRS302, 140 m from 19, has a 3 cm weathered pumice above older units (DGGS Layers 884) and a separate 6 cm mixed zone (881). At Haystack, 13MKJRS305, sparse pumice in 5 cm of soil (925) overlies candidates for Nateekin (930–933). The nearby Agnes Beach record 23MKJFL567 concerns cultural deposits (Samples 424). None identifies the same physical section or establishes an alternative thickness of the target at 18 or 19. Preserve the published ties provisionally. A dated or chemically identified repeat at the actual coordinates could resolve these contrasts.

## Search and limits, 27 December 2026

I checked the [AVO bibliography](https://avo.alaska.edu/volcano/bibliography/makushin), references 655, 5032, 13521 and 15121, DGGS, Google Drive, OpenAlex and Crossref. Queries included “Makushin Driftwood pumice”, “Unalaska Holocene tephra”, “11MKJFL007”, “15MKJFL012”, “Unangam Tunuu Unalax̂ska volcano ash”, “Уналашка вулкан пемза Макушинская сопка пеплопады” and “вулкан Макушина Уналашка пепел тефра озера Берингово море”. Some queries were rate limited. The [2020 chronology](https://doi.org/10.1007/s00445-020-01412-5) and [DGGS MP 164](https://doi.org/10.14509/29847) lead back to earlier correlations and mapped extents. The distribution database reproduces Bean contours.

Lerner's Keck column is idealized. The study used interpolated points and omitted the cap from the volume calculation. AVO summarizes [Lerner et al. (2018)](https://doi.org/10.1016/j.jvolgeores.2018.05.006) as roughly 0.3–1.6 km³ of pumice and scoria. The later [Table A1](#lerner-field-sections-2009) resolves the station data. Do not transfer a regional volume or idealized column as a site constraint. DataCite queries for “AL09-08 Makushin” and “Makushin Driftwood” yielded no independent register. Crossref searches for AL09-18/19 and the Dora Street–Haystack sites were rate limited. Seek the original AL09 notes on slope correction and the Vallance continuation logs for contacts and disturbance.

I also inspected [Plank, Rasmussen, Stelling and Roman (2020), version 1.0](https://doi.org/10.26022/IEDA/111584), file 1584-8, pp. 1–12 (CC BY-SA 4.0). MV15tap02, Table Top, documents ≥1 m of upward-fining black scoria. MV15tap01 and 03–06 cover thin dark layers, surface lags and another soil–scoria succession. The Sugarloaf and Winslow collections 67–69 are side-cone samples. No Driftwood correlation is supplied. Do not convert local cone deposits into thick distal markers.

Receiving searches included Dutch Harbor, Amaknak and [Margaret Bay archaeology](https://doi.org/10.1353/hub.2010.a408129) (metadata), Akutan, Unalaska peat, bogs and lake cores, Umnak Plateau ash, Bering Sea cruises and boreholes. Wilbur's [Sanak Island dissertation](https://rave.ohiolink.edu/etdc/view?acc_num=antioch1395927847) describes Peak Lake beds including a thick basal lapilli deposit without a secure Driftwood tie. The first search could not retrieve the [Expedition 323](https://publications.iodp.org/proceedings/323/101/101_.htm) U1339–42 chapters. The [U1341B abstract](https://openalex.org/W7234644958) allows multiple sources. No additional attributable measured section emerged, so no offshore station or absence enters the fit.

## Two possible additional beds, 28 December 2026

The [DGGS tables](../../sources/unalaska-holocene/README.md) contain two unlabelled pumice falls near references to Driftwood. The following widths describe local beds only. Neither enters the 85-section register.

**Eider Point, 18MKJRS004.** Stations 108 (53.95951° N, 166.60397° W) gives a Fig. 2 residual of 0.60 px. In the downward log, Samples 353 (004b) identifies the first distinguishable ash above Driftwood at 40 cm. Its 2 cm width and depth match Layers 1774–1775. Samples 352 (004a) describes the 1.5 cm concentration at 1777. The prose and widths agree across the sheets, but the sample IDs in the final column of 1775 and 1777 are reversed. Both specimens come from above or at the top of the 90 cm sediment at 1778, which contains dispersed Driftwood and Wide Bay Cone material.

Immediately below that sediment, layer **1779** records **13 cm** of pumice mixed with dark coarse ash, classified as fall, poorly sorted, with planar contacts above clay 1780. The log distinguishes this bed from the overlying sediment. Neither sample identifies the source of 1779. The clay marks a time break. The mixed fall described by [Lerner (2010), p. 349](https://avo.alaska.edu/pdfs/cit5032.pdf) is compatible with poor sorting, but the local presence of two volcanic sources limits a lithologic match. At 12MKJFL028 about 110 m away, layer 668 describes 0.5–8 cm of partly reworked Driftwood. It cannot establish the identity or preservation of 1779. A field correlation or glass analysis tied to 1779 could justify a partial section if the bed is primary. Do not transfer 13 cm as a bound while its identity remains unresolved.

**Upper valley, 15MKJRS507.** Stations 102 (53.87763° N, 166.79375° W, Fig. 2 residual 0.26 px) explicitly links 15MKJFL010, about 9 m away at Stations 91. Schaefer describes logging above Driftwood and refers the lower section to Larsen and Vallance. Samples 243–244 identify basal and upper Driftwood at 010 without widths. The 507 log ends with a well sorted **4–5 cm** pumice fall at 1553, a 0.3 cm bed with the same description but fine ash grain size at 1554 and 3 cm of orange ash at 1555. Another pumice fall, 3–6.5 cm at 1544 (Samples 320), is separated by silt, clay and bedded sand. Neither fall is tied explicitly to 010C or 010D. The missing lower log could identify the overlap. Leave these beds separate and unassigned.

DataCite and Crossref station searches and [StraboField](https://strabospot.org/strabosearch/) keyword searches for 18MKJRS004 and 15MKJRS507 yielded no independent assignments. No EPMA rows were identified for these samples in the released workbook. The [Vallance and offshore follow-up](../makushin-valley/README.md#northwest-and-offshore-checks-28-december-2026) covers the restricted radiocarbon report and the retrieved lithostratigraphy of seven Bering Sea sites. None supplies a measured bed tied to Driftwood.

## Overland Drive and adjacent beds

Rechecked all 45 DGGS logs against the [original release](https://doi.org/10.14509/32059) on 29 December 2026 UTC. The archived checksum matched. The six source sheets replayed with `benchmarks.unalaska_holocene_sources`. Numbers after Layers and Samples in the [ledger](lerner-layers.csv) are worksheet rows. Read [Layers](../../sources/unalaska-holocene/layers.csv) in the recorded direction, including upward sections 12MKJFL011, 013, 017, 027 and 031. Use [Samples](../../sources/unalaska-holocene/samples.csv) to check components and station identity. A sample interval alone gives no additional thickness.

At **D0896**, 13MKJRS303, Layers 895–896 show 28 cm of clayey soil over 2 cm of massive coarse Driftwood pumice. Both interfaces of 896 are planar and parallel. The reference to separate work down-section concerns the underlying succession. No cut, unresolved adjacent ash or missing contact is described. Count one complete local marker at 2 cm, consistent with D0876 and D0951. Keep the unsplit PL+PM+PU interpretation. A distinct fine cap is possible elsewhere. The earlier minimum is the weaker sensitivity case. Layer 876 is orange in the field colour column. At 301 the logger questions fines depletion.

Planar codes alone do not settle coverage. Layer 97 explicitly continues upwards. Layers 397 and 1869 start their logs without an independent upper bracket. At 2165 the overlying mottled ash could still belong. Retain partial coverage in all four. At 1086 both interfaces are bioturbated. Layer 1142 describes a cut into 1143 despite the planar codes there. At D0510 the upward succession and Samples 67–68 confirm 13 + 7 cm, but the bounding grey ashes cannot yet be assigned. These and other neighbouring-bed qualifications refine the site records without expanding the fall totals.

With the registered SPS settings, Single changes from 0.8994 to 0.8582 km³. Omitting D0896 gives 0.8833. Treating the three uncertain edges D0397, D1869 and D2165 as complete as well gives 0.7912. The corresponding joint estimates are 0.3045, 0.3017, 0.3036 and 0.2928 km³. The segmented field predicts 2.23 cm at D0896. The spatial-block mean absolute log error for measurements rises from 0.559 to 0.581 with one more eligible section. No extra Mcap width is inferred.

## Influence and prediction

The comparison survey fits the same 2 cm and retains the 0.647 km³ estimate to three decimals. The following sensitivity table predates the contact revision. Its **0.647 km³** estimate for 85 sections was close to the original 0.635 km³, but the two new groups have opposing effects. Dropping the 16 northern Lerner sections raises the estimate to 0.866 km³. Dropping the three eastern sections instead lowers it to 0.512 km³. The thin offshore limits remain extrapolated. [Published predictions, coverage and alternative thinning laws](../../../eruptions/makushin-driftwood/README.md) describe the full reconstruction.

For these local influence checks, keep the accepted register fixed apart from the indicated change. Refit accelerated single-field SPS, sample the median on 720 bearings and 193 radii, reselect the supported ranks and apply the anchored segmented exponential. The last two columns give the maximum mapped radii in km. A dash means no crossing. These are development checks, with additional eastern and preservation checks after inspecting the source disagreements. They do not select the preferred field reading.

| Change | Bulk km³ | 8 cm | 32 cm |
|---|---:|---:|---:|
| Before contact review | 0.647 | 42.1 | 20.1 |
| Earlier 66 sites and 11.7 cm at D1517 | 0.635 | 45.6 | 22.5 |
| Omit all AL09, retaining the D1517 correction | 0.653 | 46.6 | 22.8 |
| Omit AL09-01 through 16 | 0.866 | 54.9 | 24.4 |
| Omit AL09-17 through 19 | 0.512 | 38.5 | 19.4 |
| Omit only AL09-18 and 19 | 0.556 | 39.5 | 19.6 |
| Omit the nine incomplete AL09 sites | 0.587 | 42.1 | 20.6 |
| Omit Bean | 0.837 | 53.1 | 22.9 |
| Omit DGGS | 0.414 | 49.1 | 22.8 |
| Omit all minima | 0.405 | 40.7 | 20.1 |
| Omit D0150, D0530, D1654 and B04–06 | 0.786 | 53.7 | 23.9 |
| Omit those six and AL09-01 through 16 | 0.222 | 24.2 | — |
| Omit western B01–02, D0822 and D1377 | 0.612 | 39.9 | 18.3 |
| Omit D1086, D1143, D1275, D1517 and D1377 for disturbance or uncertain association | 0.870 | 52.5 | 24.4 |
| Omit D1009, D0301, D0437, D2255, D1773, B05, B10, B15 and D0183 for possible dependence | 0.665 | 52.6 | 24.5 |
| Restore the 11.7 cm floor at D1517 | 0.636 | 41.3 | 19.7 |
| Use 120.5 and 99.9 cm floors at AL09-01 and 08 from the competing plot labels and the 08 cap | 0.648 | 42.2 | 20.1 |
| Omit all measured AL09 caps, treating residual sums as minima | 0.618 | 40.9 | 19.5 |

Single omissions across all 85 sites span 0.536 km³ (D0397) to 0.802 km³ (AL09-09). The former is an open-topped log. The latter has a thin PL and a cap beneath soil, and is the westernmost new northern section. Omitting AL09-05, 18 or 19 alone gives 0.660, 0.609 or 0.588 km³ respectively. Substituting ≥16 cm at 19 gives 0.641. Omitting D0183 or the AL09-11/12 pair gives 0.642 or 0.674. Omitting D1654 together with 16 gives 0.699. Replacing the four rounded AL09 sums by their table totals gives 0.64654, compared with 0.64661 using the sum rule.

At D1517 a less restrictive reading retaining 1521–1523 gives ≥8 cm and 0.643 km³. Using 45 and 3 cm at B04 and B08 gives 0.801. Exchanging B05 and B06 gives 0.648. Reducing D0097, D0530, D1654, D1687, D1730 and D1275 to minima of 5, 50, 215, 1.5, 1 and 2 cm gives 0.576. Removing the basal 2 cm at D0077 gives 0.648. Using 200 cm alone at D1654 gives 0.647. Dropping all 22 sites east of 166.60° W gives 0.405. Artificially doubling all minima yields 1.008. This last stress test supplies no correction factor.

Replay the disjoint phase sums with `python -m benchmarks.verify_sources --case makushin-driftwood` and check the layer, station and sum ties with `python -m pytest -q tests/test_phases_schema.py -k driftwood`.

### Predictions at the same sites

Use the [85-site training and test assignments](../../../eruptions/makushin-driftwood/results/steered-phase-shapes/partitions.json) for both fits. For the earlier fit, retain only its rows 2–67 in each training complement and use the original D1517 floor when present. For the revised fit, keep the full training complement. Compare forecasts on the 65 unchanged sites by intersecting each test set with rows 2–67 and omitting D1517. Refit the native SPS model in both arms and average each metric over populated folds with equal weights. This exploratory comparison fixes the geographic partitions. The older published splits differ.

| Withheld region | Measurements / minima / ranges | Mean absolute log error, old → revised | Measured loss | Minimum loss | Range loss |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 13 / 48 / 4 | 0.450 → 0.424 | 1.030 → 1.033 | 1.051 → 0.944 | 2.171 → 2.187 |
| Quadrants | 13 / 48 / 4 | 0.574 → 0.396 | 1.172 → 1.154 | 1.098 → 0.953 | 2.200 → 2.424 |
| Outer band | 5 / 11 / 3 | 0.305 → 0.312 | 0.875 → 0.863 | 0.697 → 0.698 | 2.181 → 2.175 |

Both fits cover all unchanged measurements in their 95% predictive intervals. The revised fit has a smaller mean absolute log error on the geographic and quadrant tests, but range loss increases in both. On the **full revised survey** the outer band covers five of six measurements. Both geographic block 3 and the outer band give 2.07 cm at AL09-19 (95% interval 0.43–9.96 cm), missing the 19 cm bed. At AL09-18 both predict 1.89 cm with the 97.5th percentile at 9.94 cm against ≥15 cm. This latter miss contributes to exceedance loss only.

On the full, intermediate and proximal maps the 2 cm loop extends 109 km NNE, the narrow eastern shoulder underpredicts the harbour beds and the 128 cm loop misses both 151 cm at 04 and 129 cm at 16. The 42% extrapolated volume share and the [spread of other thinning laws](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c998c758d1f1bb2876f2b1452c56118117e54d53/eruptions/makushin-driftwood/README.md#how-much-depends-on-the-thinning-law) limit the apparent precision of the integrated estimate.
