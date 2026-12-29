# Santa María, Guatemala · the fall that began on 24 October 1902

## Local section coverage

**santa-maria-1902** · Of the previously undecided sections, 42 were judged complete and 0 partial. The historical station depths are taken to describe local accumulation from the eruption. The P through A logs span basal pumice to terminal ash even where intermediate correlations differ. Keep each alternative attached to its own section.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

[Reported cm](../../inputs/santa-maria-1902-reported.csv) · [Fitting input](../../inputs/santa-maria-1902-fitting.csv) · [Phase register](../../inputs/santa-maria-1902-phases.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#santa-maria-1902) · [Source hashes and arithmetic](provenance.json)

The 73 localities include 35 reported depths, 32 minima, four upper limits and two ranges. Distal observations in Mexico carry much of the information on area. The northern flank survey constrains pumice exceptionally well, but says little about the thickness of later ash. The eruption-wide map combines records of different ages and preservation. It cannot recover an uncompacted deposit everywhere.

## What the profiles measure

Sapper followed the opening sand on the night of 24–25 October, the climactic pumice and the intermittent fallout on 26, 27 and 30 October, 1 November and the night of 6–7 November. Subsequent ash emissions were slight. See [Sapper 1904, pp. 58–63 and 66–68](https://www.zobodat.at/pdf/Neues-Jb-Min-Geol-Palae_1904_0039-0090.pdf), [the 1905 field account](https://archive.org/details/indenvulcangebie00sappuoft/page/8/mode/2up), [Michigan Tech's stratigraphy](https://www.geo.mtu.edu/volcanoes/santamaria/airfall.html) and [Berry, Cashman & Williams](https://doi.org/10.1016/j.jvolgeores.2020.107167). Include primary ash of the ensuing months where inseparable within this episode. There is no measured site series for each of those dates. Exclude the later Santiaguito episode beginning in 1922, debris flows, pyroclastic currents, displaced material and individual projectiles.

The register uses **P** for basal pumice including unresolved opening sand, **S** for separately logged mixed pumice and dark sand, **R** for repeated sand and ash alternations and **A** for the upper fine or wet ash. These are field packages. The three alternations at Las Mercedes and eight at Helvetia cannot be synchronized bed by bed. Sapper (1904, p. 68) describes mud and mud balls falling with rain at Helvetia and Chuipache. Count the primary wet ash in the logged fall succession. Exclude wash in gullies and buildings. No regional average is added to a local column.

Each row below comes from a single exposure. All numbers are cm from base to roof. A dash means no separate reading. Braces in the original table give one combined upper thickness.

| Section | P | S | R | A | Local thickness and use |
|---|---:|---:|---:|---:|---|
| GA, Los Ángeles | 2.5 | — | — | 0.5 | 3 on 31 October, Sapper 1905 p. 8 |
| GL02, Las Mercedes | 23 | 10 | 9 | 3.5 | 45.5 from components, retained only in the phase register |
| GL03, Las Mercedes | 23 | 7 | 8 | 2 | 40 on the hilltop in October 1903 |
| GH, Helvetia | 97 | — | 28 | 33 | 158 |
| GN, El Nil Tienda | 152 | — | 58 combined R+A | — | 210 |
| GE, Pensamiento | 56 | — | 25 combined R+A | — | 81, sum cell blank |
| X01, Xecarocoj | ~90 | — | — | ~10 | ~100 in the sm23 caption. Basal residual obtained by subtraction |

[The paired observations on p. 141](https://archive.org/details/indenvulcangebie00sappuoft/page/141/mode/2up) explicitly describe different spots. The fresh estimate of 75 cm predates the first profile by about two weeks. The printed November total of 47½ cm exceeds the sum by 2 cm. Keep the four literal readings without forcing agreement. GL03 covers the entire preserved stack through the later activity and reconciles arithmetically. The same estate coordinate serves both section IDs. Only GL03 enters the spatial fit. Keep GL02 separate in any joint analysis and withhold both together for spatial evaluation. The difference cannot measure compaction alone.

The other 1903 columns come from [p. 142](https://archive.org/details/indenvulcangebie00sappuoft/page/142/mode/2up). Two more sites lack a secure position. **Belize** has 73 + 28 = 101 cm and **La Playa** 147 + 76 = 223 cm. Neither the country of Belize nor a modern bridge is an estate identification. San José Belice and several La Playa names cannot establish the historical exposure. Retain both sums here pending a farm map. At Caballo Blanco the October 1903 return gives 3 cm without separable layers. Use the earlier roughly 5 cm of pumice and ash by the Ocosito (GB, p. 21, also Berry table 2 #2). Never add successive visits.

The 86 phase readings cover 74 section IDs. The 26 W and two J observations measure the exposed P unit only. Each gives a minimum for the eruption. All three Mexican terrace caps are preserved minima. GP is an explicit minimum. A witnessed blanket is the reported local accumulation at the time of observation. It cannot prove completeness through the end of the episode. For early blanket accounts the alternatives distinguish plausible local packages, without assigning a specific late pulse. Individual P and A readings at X01 are dependent through the subtraction. Use the single total for bulk work. The dark cap could include younger ash, so compare subtraction and omission.

For a strict phase analysis, use `design(table, ["P", "S", "R", "A"], undifferentiated_as_total=False)`. That leaves 31 undifferentiated records unresolved and provides 55 operators, including both Las Mercedes profiles. Do not recode undivided distal ash as verified `ALL`. The bulk calculation fits every reported minimum at its measured value and scores its one-sided event separately. There are no assumed zeroes, site error estimates or density conversions.

### Near-crater exclusions

Sapper (1904, pp. 66–67) warns that reliable measurements are missing here. The 150 m gorge at El Edén records redistribution. San Antonio's inferred 14 m uses a chimney top. La Sabina's 15–20 m are wall heights. Burial estimates of at least 25 m farther up the slope and 30 m at the crater depend on exposed tree crowns or missing vegetation. Neither original surface levels nor intact primary airfall contacts can be established. These observations cannot establish a point thickness or a minimum for fallout alone.

## Station maps

![Numbered stations and three enlargements on the original inset coordinate grid](stations.png)

[Unmarked plate](https://www.geo.mtu.edu/volcanoes/santamaria/scan/jane7.gif) · [MTU caption](https://www.geo.mtu.edu/volcanoes/santamaria/eruption.html) · [Williams & Self (1983)](https://doi.org/10.1016/0377-0273%2883%2990083-5) · [Inset marks](marks.csv) · [Regional screen](regional.csv) · [Registration and unit checks](../../../tests/test_minimum_fitting.py)

MTU credits Williams & Self for the Plinian map. [JICA, Fig. 2.3.3-7, p. 2-136](https://openjicareport.jica.go.jp/pdf/11740859_08.pdf) reproduces the inset with a Sapper attribution. This is a second image of the same marks. No second set of sites is implied. Sapper's municipal totals cannot replace the individual inset measurements. No matching station table surfaced in the sources below.

* The GIF is 900 × 841 px. Use x right and y down. The scale from (65,809) to (117,809) spans 2 km. Put the summit triangle (232,746) at 14.75709° N, 91.55171° W. A local GLO-30 maximum at 14.757222° N, 91.551667° W is within 16 m. Treat the frame as north-up. Original datum and printing distortion are unknown. One pixel is about 38 m. Printed symbol diameters alone span several pixels.
* W01 at (225.5,612) gives east −6.5/26 and north 134/26 km. Project the resulting azimuth and distance from the summit on WGS84 to 14.803669° N, 91.554032° W. The open vent circle (182,787) projects to 14.742837° N, 91.569570° W, about 79 m from the modern Santiaguito gazetteer point. That check establishes the flank, not the 1902 crater centre to metre accuracy. Use the circle for the common vent. Rerun the full transformation under changes of scale and orientation.
* On 23 December 2026 a second visual pass on the enlarged GIF and JICA inset recovered the same 26 numerical labels. This is a self-check. W20 and W21 touch. Keep 112 on the upper right and 103 on the lower left, testing reversal, omission and another possible reading of the joined mark. W07 and W11 are separate 110s. The 125 and 200 on curves have no measurement symbol. The main panel screen records 105 small connected features plus 19 areas of touching print to inspect. It intentionally includes line fragments. None supplies a paired site and numerical depth. No thickness comes from a contour or a blank area.
* The sm23 photograph places Xecarocoj 3 km NW of Santa María. Use 315° from the summit, with uncertainty over the named starting point. The modern Xecaracoj village is north of the summit. No shared ID proves coincidence with any W site. A narrative 125 cm at 2.7 km NW of the vent lacks a station tie within that dense cluster. Retain it as a check only. Similarly, the regional 4–5 cm transition, 2–10 cm alternations and extremes near the crater cannot be distributed over the inset. Thick upper accumulations include post-1922 material in some places.

For a private visual replay, compare the linked GIF with its SHA-256 in the source receipt. On a duplicate of the full plate centre an open ring at each listed pixel and label it with its W or R identifier. For the reading cards, crop 95 × 75 px about each rounded coordinate. Enlarge the original and marked versions side by side at 7× nearest-neighbour scale. The published drawing preserves the numbered station key without redistributing the plate.

```sh
python -m pytest -q tests/test_minimum_fitting.py -k santa_maria
python -m benchmarks.minimum_fit_inputs --bed-sums santa-maria-1902
python -m benchmarks.verify_sources --case santa-maria-1902
```

## Historical localities

[Place matches and original fields](places.csv) use [GeoNames](https://download.geonames.org/export/dump/) Guatemala and Mexico extracts retrieved 23 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Town and plantation positions represent named localities. They can differ by kilometres from the roof, plot or observer. Check them against the travel order, reported altitude, [Quetzaltenango community register](https://tse.org.gt/images/direlec/comunidades/09%20Quetzaltenango.pdf), Berry Fig. 1 for the outer reports and [modern relief](terrain.json). Six decimals preserve a reproducible projection, with no implication of survey accuracy.

* Follow the 31 October route from San Francisco Zapotitlán to San Felipe to distinguish Los Ángeles from namesakes to the west. GF (p. 9) is a 20–25 cm pumice and ash blanket. GP, Los Pyreneos on the Samalá ascent (p. 11), is now Los Pirineos. Coffee plants buried at least a metre in pumice with little ash provide a rough lower bound. On p. 15 Quezaltenango (GQ) gives about 5 cm, Concepción at 2580 m (GC) 40 cm and San Martín Chile Verde, now San Martín Sacatepéquez (GM), a variable village mean of 1½ m. Retain the early cover including the opening sand where present.
* El Tránsito (GT, p. 19) has 1 m on coffee patios. The nearby engine house filled again in rain, so exclude its fill. The proxy has a modern elevation of 1077 m against 1120 m reported. Las Mercedes west of Colomba is at 993 m against 1000 m reported. Use Finca Pensamiento beside Comunidad Agraria Pensamiento Palmira, distinct from Finca El Pensamiento farther west. El Nil Tienda uses the El Nil estate.
* Sapper (1904, pp. 59 and 68) gives GH, GQ, GL03 and the Tapachula area as roughly 6 km SW, 15 NNE, 21 W and 75 km away. Their proxies give 10.08, 12.32, 21.40 and 77.07 km. With literal radii `benchmarks.vent_ranges.audit` finds the GH–GL03 distance 1.24 km too short for their difference and GH–GQ 0.91 km too long for their sum. With a 5 km locality allowance both conflicts disappear. Keep the named places, test the historical bearings separately and do not infer an exact vent from the distances.
* [JICA, p. 2-248 and Photo 2.3.7-21](https://openjicareport.jica.go.jp/pdf/11740859_12.PDF) describes ~30 cm between Nimá I and II at 1200 m (J01, approximate 1182 m terrain point, embedded bombs) and ~20 cm above the succession at Nimá II by La Florida (J02, estate proxy). Count pumice bed depth only. The latter section also has about 6 m of debris and 1 m of ash below the pumice without secure event attribution. The ~50 cm southeast of Siete Orejas describes several unnamed sites. No extra station or thickness for individual bombs.
* [J. G. Cassel, letter dated 31 October, Central American Bulletin, January 1903, pp. 10–11](https://www.caminoglobal.org/Files/Bulletins/1903/Central%20American%20Bulletin%20-%20Vol.%209%20-%20No.%201%20-%20January%201903.pdf) gives San Marcos (C01) white sand, finer dark dust and a 6–7 inch total. Multiply each endpoint by 2.54. The regional six-inch figures elsewhere in the bulletin are not additional exact sites. Use the contemporaneous account given later evidence of wash around San Marcos.

## Mexican returns and receiving sites

[Sapper 1904, facing pp. 86–87](https://www.zobodat.at/pdf/Neues-Jb-Min-Geol-Palae_1904_0039-0090.pdf) prints the Observatorio Meteorológico Central series for 25–28 October. Compare Sapper 1905 pp. 124–125. O01–33 count down the aligned rows, including blanks. The depth column is in **mm**, ditto signs repeat the unit, and 1½ and 2½ are fractions. The adjacent intensity is volume per square kilometre per hour. One m³/km² is 0.001 mm. [Berry et al., Data in Brief 35, 106734](https://doi.org/10.1016/j.dib.2021.106734), tables 2 and 3, collates additional accounts. Its category endpoints are interpretive when the original is qualitative. Use the printed local field or meteorological reading once.

| Case | Evidence and decision |
|---|---|
| O01, O14, O22 | Comitán 37 mm matches 661 × 56 h within rounding. Berry's 3 cm and a separate 26 mm roof report are alternatives. Macuspana 1 mm and San Cristóbal de Las Casas 5 mm supersede qualitative 1–10 cm classes. |
| O04 Laguna | The return pairs 31 g/m² with `0,025 m`. That implies 1.24 kg/m³. Rate 1.04 × 34 h implies 0.03536 mm, also incompatible with 25 mm. Berry adopts 2.5 cm. Keep the occurrence without a likelihood. Test the printed value, a thousandfold unit shift and the rate product separately. |
| O06, O11, O15, O17, O26–28 | Empty accumulation fields. Remarks include sound and shaking. Retain in the [archive inventory](archive-sites.json) without a numerical value. O12 and O20 say `unbedeutend` with no detection threshold. None constitutes a measured absence. |
| O24 Campeche | `1 cbcm pro qm = 0,001 mm` is 1 cm³ per m² or 0.0001 cm. The rate 0.03 × 30 h is consistent at this precision. This is a volume-equivalent depth, not a continuous bed measured to a micrometre. Keep as printed and test removal. |
| O29–33 | Tapachula 229 mm, Motocintla 400, Chicharras 420, Mapastepec 200 and Pijijiapam 60. These sizeable depths are printed in the same ditto-unit column. Tapachula's rate of 2181 over 72 h gives 157 mm instead. Motocintla's 11429 over 35 h confirms 400 mm. Sapper p. 66 reports Böse's later 21 cm there. Compare these values separately. |
| Mexican station proxies | San Juan Bautista is now Villahermosa, Montecristo is Emiliano Zapata and Laguna is Ciudad del Carmen. Use Tonalá in Chiapas, Motozintla for Motocintla, and Pijijiapan for Pijijiapam. The southern station grouping suggests Cantón Chicharras near Tapachula. Test the northern Chicharras locality in La Grandeza independently. The observatory table gives no building coordinates. |
| B03 | Berry table 2 #3 quotes the Abbeville Press and Banner. Half an inch over roofs at Champerico gives 1.27 cm, subject to roof loss or collection. |
| B04, B06, B26, B28 | The German quotation from Sapper (1903), `mit weniger als 1 cm Absatz`, describes accumulation despite “diameter” in translation. At Patulul, Zacualpa, Acapulco and Colima retain the <1 cm ceiling without imposing 0.1 cm as a floor. Test these regional endpoints by removal. |
| Remaining Berry localities | #1, 5, 7–13, 15–16, 20, 25 and 27 retain reports in the inventory. The 26 mm roof applies to Comitán, with comparisons along the road. Ash in the river at Chiapa de Corzo cannot give a primary depth. No ash “today” at Salina Cruz is time-limited. #2, 14 and 24 recur as GB, O15 and O28. #17–19 and 21–22 name districts of Yautepec, Pochutla, Miahuatlán, Tlacolula and Ocotlán. #23 San Bartolo lacks a secure identification. #29 Luxor reports ≥8 inches on deck between San Benito and San Francisco, #30 Vigilancia ash between Progreso and Veracruz. A ship track supplies no fixed collection point. Table 3 #29–53 overlaps the observatory series and newspaper accounts. |

### Independent sections near Motozintla

[Sánchez Núñez (2013), UNAM dissertation](https://tesiunamdocumentos.dgb.unam.mx/ptd2013/julio/0697571/0697571.pdf), table 13 and Figs. 35–38, locates three distinct Xelajú profiles. Use metres in UTM 15N converted to WGS84 longitude and latitude. The station map checks their order. The specific log labels govern over the approximate 5 cm in the overview and 10 cm average on p. 114.

| Section | East | North | Cap read from the section | Check |
|---|---:|---:|---|---|
| M64 | 583181 | 1700382 | Fig. 36, 0.05 m | Text assigns the cap on DFE-3 to Santa María despite calling it DCC-13 |
| M23 | 582187 | 1699969 | Fig. 37, 0.06 m | Same profile coordinates at multiple dated horizons |
| M26 | 582768 | 1700500 | Fig. 38, 0.08 m | DCC-14 above DFE-13 |

The 165 ± 60 and 355 ± 65 yr BP dates refer to associated paleosols, not direct dates of the ash. Use the field correlation and preserve possible erosion as minima. Exclude all debris and hyperconcentrated deposits. The [earlier IPN report, p. 22](https://sappi.ipn.mx/cgpi/archivos_anexo/20080226_5924.pdf) discusses a terrace succession with 4 and 7 cm units. Without a site tie it cannot augment any one of these caps. The 40 cm town return is a separate contemporary observation.

[Nooren et al. (2009), “Santa María Tephra”](https://www.scielo.org.mx/scielo.php?pid=S0016-71692009000100008&script=sci_arttext&tlng=en) describe a probable shard peak at **15 cm depth** in the Pozo Petrolero marsh, Tabasco. Z01 follows the [independently checked profile position](../el-chichon-1982/sections/README.md). Neither that burial depth nor the published 1 mm isopach is a measured bed. No numerical constraint follows.

## Search record · 23 December 2026

| Area and archive | Representative searches and follow-up |
|---|---|
| Source and plantations | `Santa María 1902 Williams Self sample stations point thickness dataset`, `Santa Maria Guatemala 1902 Aschenfall Mächtigkeit Sapper` and `erupción del Santa María 1902 capas de pómez ceniza espesor`. Checked Michigan Tech, the JICA mapping reports, INSIVUMEH accounts, Sapper's travel account and original tables, and the Berry compilation including its newspaper and wind supplement. The accessible map reproductions do not give a station-keyed data file. A full field notebook or thesis station list could identify further sites. |
| Place names | `finca Belice Helvetia Quetzaltenango El Palmar finca La Playa El Nil`, `Plantagen Belize El Nil Sapper Kaffeeplantage` and `Chicharras Tapachula finca Soconusco cenizas`. Compared the estate lists, gazetteers, travel order and heights. The unresolved plantation pair and exact Chicharras station remain priorities. |
| Chiapas, Tabasco and the lake basins | `Santa María 1902 tephra layer lake cores Guatemala`, `ceniza 1902 espesores Motozintla Xelajú secciones` and `núcleos laguna de Chicabal turbera Tapachula Soconusco`. Followed up the IPN and UNAM profiles, Pozo Petrolero and leads at Chicabal, Atitlán, Chichoj and Petén Itzá. No further attributable bed thickness at a located core was established. |
| Offshore and distal | `Guatemala 1902 Santa Maria ash layer deep sea sediment cores Middle America trench DSDP ODP Mexico Gulf` and `tefra 1902 núcleos marinos Pacífico Golfo de México`. Searched DSDP/ODP/IODP and cruise leads. Older deposits including Los Chocoyos and dated Pleistocene marker horizons cannot be assigned here. No 1902 hole-level reading to join to a drilling register. The steamship logs and contemporary Mexican station sheets could resolve further reports. |

Published curves and regional estimates serve as context only. This is a search of accessible records, with no claim that unsampled land, sea or unexamined archives lack ash.

## Sensitivity and holdouts

These tests describe the [earlier gap-thinning edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/b792e3cea973597f99f1ccfe86d644686d669498/eruptions/santa-maria-1902/README.md). See the [current case](../../../eruptions/santa-maria-1902/README.md) for the added flank thinning and the comparison below for both estimates at 1 mm.

![Observations over the fitted field with local terrain and the Chiapas station returns](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/santa-maria-1902/terrain-check.png)

[Diagnostic refits](sensitivity.csv) use the same cm convention, lower-limit translation, accelerated gap-thinning predictor and a 193-radius × 60-bearing grid throughout. Refit each dataset from scratch, integrate the median with `within_cells` at 1, 2 and 5 cm and evaluate the centre and cardinal points at 1 km. The reference is 7.095 km³ on this diagnostic grid. The publication grid has 240 bearings and gives 7.127 km³. These comparisons explore the field evidence. They do not propagate location, preservation or source uncertainty into the model intervals. The checks column records the numerical fit check.

* Omitting the weather series drops the diagnostic volume to 2.533 km³. Omitting the five southern Mexican reports O29–33 gives 5.737 km³. Removing Oaxaca alone lowers the estimate to 5.835 km³. Retain its 5 mm because the printed intensity of 152 over 33 hours independently checks the unit conversion (5.016 mm). Removing just the minute Campeche reading raises it to 8.698 km³, or 9.167 km³ without the four ceilings either. The observations do not support a sharp distal cutoff. Distributed standing ash, collection on roofs and very thin dust are not equivalent sampling environments.
* Taking only basal pumice at the six fitted profiles with separable upper beds gives 6.837 km³. The difference from the full calculation is a response to changing observations at those sites. It cannot isolate an eruption-wide ash volume.
* Removing all inset readings gives 6.664 km³ and changes the median at the vent from 153 to 103 cm. W20–21 have much less influence. Omitting both gives 7.026, reversing the two readings gives 7.095, and treating the joined mark as three sites with a second 112 gives 7.169 km³. This last diagnostic moves 103 to the middle of the cluster. No additional site enters the catalogue. Changing the inset distances by ±4% and bearings by ±1° together, including the projected vent, gives 7.094–7.099 km³. Omitting W26 lowers the vent estimate to 120 cm but changes bulk volume by less than 0.3%.
* Replacing GL03 by the component sum of GL02, the printed 1902 figure and the fresh estimate gives 7.151, 7.171 and 7.374 km³. Moving GH to Sapper's 6 km SW gives 7.122 km³. Moving GH, GQ and GL03 jointly to the reported bearings and ranges gives 7.076 km³. Chicharras at La Grandeza gives 7.023 km³.
* The diagnostic omissions of upper limits, ranges and minima give 7.867, 7.614 and 7.584 km³. In the main calculation nine measured minima exceed the local median, both intervals are missed on opposite sides and all four ceilings are respected. Uncertainty is greater than the smooth appearance of the three map views suggests.

The requested transport-trend and standard gap-thinning fits use identical sites and nine matching buffered splits. Neither the full set nor any training complement triggered gap thinning. The grid axes and log depths match exactly, as do the forecasts. Smooth narrow uses the same splits and gives 6.950 km³. These are development comparisons with no tuning on held-out outcomes.

| Withheld | Measured beds | Log loss | Coverage at 95% | Minimum loss | Smooth narrow loss / coverage |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.110 | 89.9% | 0.324 | 2.378 / 74.9% |
| Quadrants | 35 | 3.338 | 60.3% | 1.989 | 3.338 / 60.3% |
| Outer band | 17 | 1.581 | 94.1% | — | 1.831 / 94.1% |

The 1 cm line encloses 54/73 sites. Its farthest crossing is 429 km at 295.5°. The 2–8 cm tips lie near 297°. The 16–128 cm tips turn progressively westward to 282°. Thin contours cross unsampled Pacific waters. All eight displayed loops resolve without sharp reversals in the standard screen. The model puts just 29 cm at Los Pirineos (≥100) and 68 at Helvetia (158). It gives 14 cm at Motozintla (40), 22 at Chicharras (42) and 8 at Mapastepec (20), despite 23 at Tapachula (22.9). The smooth field cannot capture the contrast between fresh depths and thinner preserved caps along Xelajú.

Approximately 24% of the median volume is at thicknesses below 1 cm, 15.7% outside the site hull and 2.5% farther from the vent than Colima. Those sets overlap. The pointwise quartile integrals of 4.37 and 12.22 km³ do not give a joint volume interval. Multi-segment exponential, power law and Weibull yield 6.81, 16.97 and 6.75 km³. The long power-law tail and poor quadrant coverage warrant particular caution.

### Comparison with historical estimates

[Williams & Self (1983)](https://doi.org/10.1016/0377-0273%2883%2990083-5) obtained 8.3 km³ for Plinian fallout within their 1 mm isopach. Integrating the complete columns where the median reaches 0.1 cm gives the following results. The two models share the same 73 sites.

| Fit | Area at or above 1 mm (km²) | Within 1 mm line (km³) | Thinner region (km³) | Whole Earth (km³) |
|---|---:|---:|---:|---:|
| Gap thinning | 482,880 | 6.572 | 0.556 | 7.127 |
| Gap and flank thinning | 437,640 | 6.272 | 0.506 | 6.778 |

**Cutoff correction.** The previous comparison assigned 215,651 km² and 6.062 km³ to 1 mm. Those values reproduce at exp(−1) cm, about 3.68 mm. The stored grid uses log₁₀ cm, but [angular_rays](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/survey_extent.py) returns natural logs. Split the angular intervals at grid crossings of −1, then clip the rays at ln(0.1). Subtract [grid_below(field, 0.1, order)](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/benchmarks/novarupta_exponential.py) from the full integral. Angular orders 6 and 12 agree within 0.000001 km³. The correction leaves each whole-Earth integral unchanged. Columns are rounded independently. The comparison matches the thickness threshold, while the survey footprints differ.

[Berry et al. (2021)](https://doi.org/10.1016/j.jvolgeores.2020.107167) report **at least 11.4 km³** using historical extensions of the mapped deposit. Sapper (1904, p. 67) estimated about 5.45 km³, mainly from early readings. Both all-phase median volumes fall below the two modern reconstructions despite the broader stratigraphic target. Likely sources of divergence include the lack of numerical depths at most regional survey dots, use of preserved minima as fitting points and different treatment of qualitative ash reports. The data do not determine their separate effects. These estimates share evidence, so the comparison is a check on scale and interpretation. The inferred dense-rock volume and crystal-based missing fines in the 1983 paper cannot be used as bulk thickness observations.
