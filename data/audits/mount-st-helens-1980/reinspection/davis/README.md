# Did Davis collect ash at the two trace sites?

[1980 field audit](../../README.md) · [206-site reinspection](../README.md) · [Source register](../../../../sources/mount-st-helens-1980/reinspection/survey-sources.csv) · [Replay](../../../../../benchmarks/helens_davis.py)

**The archive strongly supports ash recovery at or near both positions.** The northern mark means *light dusting* in one primary field map. Later workers analyzed archived material for both numbered localities. Keep the positive thicknesses as given, with explicit sensitivity to dropping either or both. The record lacks an areal recovery factor, local compaction correction and documented thickness resolution at either trace. Neither a continuous bed of the specified depth nor a quantified detection limit follows from these observations. This study changes no input.

## What was actually recorded?

| 1980 [station file](../../../../sources/mount-st-helens-1980/MSH80_location-thickness.txt) | MM | [Later sheet](../../../../sources/mount-st-helens-1980/Cutler-thickness.xlsx) | Analyzed sample | Coarsest fitted mode | Register gap |
| --- | ---: | --- | --- | ---: | ---: |
| JD1, line 103 | 0.03 | F89 = 0 | DAVIS1b | 0.064 mm | 0.151 km |
| JD21, line 122 | 0.01 | F90 = 0 | DAVIS21 | 0.040 mm | 0.565 km |

The first two numbers correspond to **0.003 and 0.001 cm**. Both mass columns display 0.0 kg/m². For example, multiplying by the assumed density of 0.45 g/cm³ gives just 0.0135 and 0.0045 kg/m². The displayed variable density of 0.6 g/cm³ would give 0.018 and 0.006 kg/m². One decimal place in the mass fields hides all four products. The displayed densities themselves have limited precision. For JD11 the displayed 0.6 times 70 mm would give 42 kg/m² against a listed 38.5. There is no unique inversion.

[Durant et al. (2009)](https://doi.org/10.1029/2008JB005756), [institutional PDF](https://digitalcommons.uri.edu/gsofacpubs/457/), section 3.1 and Table 5 (printed p. 5, PDF p. 7), describe the 21–22 May campaign, sample splits from the USGS Menlo Park archive, scanning of original field maps, recovery of thicknesses from those maps and later geolocation. This makes the field maps, digital locations and analytical samples dependent evidence. The opening line of the station file literally reads “From Adam et al. 2009”. The geometry links it to the Durant study even though the file gives no specimen-by-specimen archive accession.

Their Fig. 8 (p. 12, PDF p. 14) shows particle-size distributions under both names. Tables 7–8 (p. 16, PDF p. 18) give fitted modes 2, 3 and 4 of **64, 27, 4 μm** at DAVIS1b and **40, 20, 3 μm** at DAVIS21. The coarsest modes exceed the listed depths by factors 2.13 and 4.00. At the other six Davis sites analyzed the corresponding ratio is at most 0.035. A laser-derived size mode is neither the vertical dimension of each particle nor a requirement for complete cover. Fines, sparse larger grains and partial coverage could coexist. Collecting enough grains from a surface to measure a size distribution is quite compatible with reporting a small equivalent depth. It does not show how any individual depth was obtained, or that a split came from the same area used to measure loading.

## Can the suffixes be trusted?

Read the [33 labels and Davis modes](labels.csv) against [Fig. 1 ticks and symbols](vectors.csv), p. 2, PDF p. 4. The ordinal follows PDF path order. Keep suffixes on DAVIS1b, DAVIS7f, DAVIS17b and BATE24b, and half-number labels on WOOD424.5 and WOOD463.5. Test the integer component against the corresponding survey family. No suffix has been interpreted as a unique date, replicate, grain fraction or separate field site.

Fit latitude and longitude separately to the five and nine printed degree ticks by linear least squares. Use the printed axes, since longitude and latitude take almost equal page space per degree. Compute spherical distances with radius 6,371 km to all 235 station rows, including missing depths and doubtful zeros. The [33 nearest positions](sample-links.csv) all match their proposed IDs within 0.848 km. The next candidate for DAVIS1b is JD2 at 12.954 km. For DAVIS21 it is ZERO32 at 6.709 km. That label belongs to the 48 uncertain records, so it cannot supply a confirmed local absence. The circle diameters themselves are about 3.37 points, nearly 0.07° across. Subkilometre agreement of centers tests internal consistency rather than true field accuracy.

Two side checks matter elsewhere. WOOD328 falls 0.202 km from SW328, reinforcing the published numbering but leaving the [Moscow discrepancy](../wood/README.md) unresolved. BATE34 falls 0.340 km from TB34, a separate 0.05 mm equivalent whose two mass fields also display zero. See the [Montana audit](../loading/README.md) before treating that transect as direct measurements.

The team endpoints in Table 5 describe wider coverage. In the [Washington place extract](places.csv) and [distance check](place-links.csv), the primary point for Louie Creek lies 2.948 km from **JD_UNKNOWN2**, a 0.0 mm row, and 40.355 km from JD21. The Bridge Creek mouth within the Louie Creek map area lies 0.769 km from JD_UNKNOWN2. Tucannon settlement is 3.237 km from JD2 and 9.995 km from JD1. Whetstone in the Tucannon map area is 2.954 km from JD1. Stream points represent mouths, not entire channels. These names cannot uniquely locate stations or define the analyzed subset.

## What do the original surveys show?

| Plate | JD1 mark, x y | JD21 mark, x y | JD1 / JD21 gap in km |
| --- | --- | --- | ---: |
| [OFR 80-1078 Fig. 1](../../../../sources/mount-st-helens-1980/reinspection/wood/ofr80-1078-pdf9.png), thickness | dot 2328 1506 | dot 2200 494 | 0.434 / 1.199 |
| [OFR Fig. 2](../../../../sources/mount-st-helens-1980/reinspection/wood/ofr80-1078-pdf10.png), mass | circle 2347 1530 | circle 2232 510 | 1.290 / 0.671 |
| [PP 1250 Fig. 336](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png), thickness | circle 1329 1253 | **+** 1298 783 | 0.736 / 1.029 |
| [PP 1250 Fig. 338](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p585.png), mass | circle 1354 2615 | circle 1323 2139 | 0.819 / 0.971 |

Coordinates in this table are the [manual readings](readings.csv), pixel column and row from the top left of each full image, with the top left pixel numbered 0, 0. In Fig. 336, + means light dusting, × means no ash observed and circles mark observation sites. The Fig. 338 caption describes collection on measured areas, drying for 12 hours at 60°C and weighing. Neither symbol supplies a numerical station thickness. OFR and PP are editions of the same underlying survey.

The papers omit station numbers on these maps. Use north-to-south order along the principal Ritzville traverse, with JD21 through JD1 and no JD5 in the digital table. The four additional western numbers JD22–24 and JD_UNKNOWN1, other JD_UNKNOWN rows and neighboring transects remain possible competitors wherever they have zone 11 coordinates. Do not align by ash amount. Exclude JD1, JD21 and the two crowded positions JD10 and JD11 near Ritzville from registration. In particular the putative OFR Fig. 1 JD11 disk merges with surrounding ink and remains unresolved.

For each plate, fit a planar similarity from the other 16 marks to the station file's UTM zone 11 easting and northing. Use kilometers and a vertical axis directed up. The [plate checks](plate-links.csv) use the manual marks for geometry and report separate strongest-stroke centers from the [Wood templates](../../../../../benchmarks/helens_wood.py) within four pixels. Each control is also held out in turn. All 64 held controls keep the same nearest ID, at gaps up to 2.688 km. Both traces stay nearest the same ID across all 16 deletions per panel, with gaps up to 1.698 km. The other candidates for the end marks are JD2 and ZERO32. The latter lies down to 5.047 km from a mapped center. Even the printed plus spans roughly 11 km, so its physical ink cannot distinguish every neighboring location. Agreement under this registration supports the order hypothesis. Shared source material, graphic displacement and possible missing stations limit any interpretation of these checks as independent validation.

The two mass contours bordering each end mark on OFR Fig. 2 read **0.001 and 0.01 g/cm²**, or 10–100 g/m². The northern product using 0.6 g/cm³ would fall below that range. The 2009 Fig. 1 redraw places the DAVIS21 center between roughly 0.05 and 0.1 g/cm², close to the 0.05 line, and DAVIS1b between 0.1 and 0.5 g/cm². Its caption cautions “not exactly to scale”. These discrepancies demonstrate why neither set of contours can substitute for observations.

The [1980 field account](../../../../sources/mount-st-helens-1980/USGS-OFR-80-1078.pdf), PDF pp. 2–4, describes lower thicknesses after rain began during the Davis traverse. [PP 1250 p. 581](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p581.png) describes reconstruction from mass values and neighboring pre-rain traverses. Adjusted initial thicknesses averaged twice the post-rain measurements. The later Fig. 336 explicitly depicts adjusted values. The published station file does not identify the affected records individually or clearly state which stage it represents. Applying a common factor could double the correction. No specific correction, trace threshold, density conversion or point move is justified here.

## Why did two zeros appear later?

The [raw workbook](../../../../sources/mount-st-helens-1980/Cutler-thickness.xlsx) in [Cutler's data release](https://doi.org/10.17632/xczg45yfh9.1) supplies 55 reused 1980 records. Compare [the original survey review](../../cutler-review.csv) and [the fresh check](zero-check.csv), including every reused ID, every depth at most 0.1 mm and every printed zero mass. Each reused ID resolves within 0.1 m, including the shortened JD_U02 and DZ20_U02. The set exactly equals the 53 zero depths plus the two strictly positive depths below 0.05 mm. Rounding to tenths with half up and then selecting zeros would yield that set. This coincidence does not establish Cutler's procedure. Selecting on zero printed fixed-density mass would also pick up TB33 and TB34. The variable-density column shows zero for eight positive Montana rows.

The conflicting zero entries therefore supply no independent evidence of an ash-free surface. The strongest concern with ordinary point likelihoods remains the meaning and precision of the two very small depths. A test on whether to include them addresses sensitivity to that choice. It cannot verify a measurement law. The priority for resolving it is the original Davis field maps, collector sheets with sampled areas and loadings, wetting times, and documentation tying the digital depths to the raw or adjusted survey.

## Reproduce

Use the project environment. The default run checks all local readings, official scans and derived tables by hash or exact regeneration. The optional original checks need the [registered PDF and Washington ZIP](../../../../sources/mount-st-helens-1980/reinspection/survey-sources.csv) at the specified local paths.

```sh
python -m benchmarks.helens_davis
python -m pytest -q tests/test_helens_davis.py
python -m benchmarks.helens_davis --durant /path/to/durant.pdf --washington /path/to/DomesticNames_WA_Text.zip
```

The PDF check expands object 18 of that signed copy. It reads 14 strokes of width 0.967 and the 33 filled four-curve symbols 3.2–3.6 points wide within map height. It uses the sole page translation and 792-point page height to convert to top-left coordinates. Check text and table readings visually against the page numbers above. The GNIS check selects five feature IDs from `Text/DomesticNames_WA.txt`. The [plate register](../../../../sources/mount-st-helens-1980/reinspection/wood/plates.csv) pins the four local images. Their existing Wood corridor boundaries apply only to the earlier Idaho investigation.
