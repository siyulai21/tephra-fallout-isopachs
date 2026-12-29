# Hudson H2 across Patagonia

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h2/Single) · [Reconstruction and holdouts](../../../eruptions/hudson-h2/README.md) · [Section ledger](ledger.csv) · [Refits](sensitivity.csv)

**The main uncertainty is which beds belong to H2.** The whole-section fit gives **11.87 km³ of bulk fall**, including 2.52 km³ beyond the 2.38 cm anchor. Removing the three eastern outcrops reduces the estimate to 6.91 km³. Removing the tentative 2 mm Esponja bed raises it to 23.99 km³. These are separate tests of the field interpretation. They do not define a confidence interval. Only one measured thickness tests the outer quarter.

## Eruption and section rule

The mid-Holocene event fills a gap between the late-glacial Ho and historical deposits already mapped at Hudson. Use the [caldera reference](../andes-boom/origins.csv) at 45.90° S, 72.97° W (GVP 358057). The target covers every explosive fall of H2, also called HU3600 or T5 in regional sequences, from the first local ash to the last primary pumice or ash. Ho, H1, H3 and unrelated younger Hudson ash are separate eruptions. No flow deposit, ignimbrite, turbidite or identified reworked cap contributes to the target.

The sources give undivided local beds. In particular, lake deposition can erase internal variation (W15, pp. 15–16). Neither core drives nor chemistry samples establish separate fall phases. Each of the 18 distinct physical sections therefore contributes one row marked `undifferentiated_distal` in the [phase table](../../inputs/hudson-h2-phases.csv). There is no demonstrable partition to map or join across phase maps, no overlay offset to apply, and no verified pulse census to label `cumulative_all`. The phase publisher produces Single only. `PhaseAttribution` distinguishes unresolved pulse identity from the seven especially uncertain correlations or assignments in the [provenance](provenance.json).

The [reported data](../../inputs/hudson-h2-reported.csv) carry 11 measurements, three minima, three ceilings and one range, in centimetres. The [survey fitting file](../../inputs/hudson-h2-fitting.csv) preserves the three reported minima alongside their replay values. Single uses their lower bounds. The [ledger](ledger.csv) records both the contact judgment and its limits at every site. Complete means the local bed appears bounded in the surviving section. It need not give the exact primary fall or preserve every individual pulse. Tranquilo, short Castor and Caleta Olivia have insecure outer contacts and supply minima. No blank, absence or sample depth becomes a zero.

### Age and correlation

Use **4,265 ± 65 cal yr BP** from [Panaretos et al. 2021](https://doi.org/10.1016/j.quascirev.2021.107074) (P21, Figs. 2–3 and §3.3.3). The age model uses terrestrial plant macrofossils at Canopus Hill and the midpoint of the CP-139 glass peak at 139.5 cm. W15 Table 1 used 4,000 ± 50 cal yr BP. These chronologies differ. Retain the original identifications with their qualifications and test the leverage of the correlations. In particular, a younger maximum age at Arroyo La Mata and a marine shell below the Caleta Olivia deposit challenge a simple eastward correlation. Neither horizon directly dates all the beds in this compilation.

## Eight Coyhaique lakes

Read the H2 row in [Weller et al. 2015](https://archimer.ifremer.fr/doc/00497/60839/64295.pdf) (W15, Table 1) in column order and inspect both halves of the tie in Figs. 5–6 against the [individual logs and workbooks](https://archimer.ifremer.fr/doc/00497/60839/). Compare the H2 **thickness** field in [Weller et al. 2014, Table 2](https://link.springer.com/article/10.1007/s00445-014-0831-9/tables/2) (W14). Ignore the Ho and isopach columns. The 2015 study gives one coherent set of sections with H2 contacts. Use that set once. The following crosswalk preserves the earlier alternatives in cm. Letters after core numbers distinguish cores.

| Lake | W15 core and value | W14 and other checks |
|---|---|---|
| Espejo | PC1003A 53 | No W14 value here. The top is in T2 and the bed continues into T3. Assays 1317 and 1318 both sample AT3 0–30. The same 53 appears for H2-E in Smith et al. (2019). |
| Quijada | PC1001D 24 | W14 C and D each report 20. D endpoints 60–78 imply 18. W15 DT2 58–82 and Smith H2-Q agree on 24. |
| Churrasco | PC1201A 24 | W14 A and B each report 18. The B endpoints 60–68 imply 8. W15 AT2 12–36 supports 24. |
| Élida | PC1105B 14 | W14 B 12. The W15 parenthesized H2 is unsampled. Its position in the log supports the tie with less confidence than a glass match. |
| Unco | PC1103E 12 | W14 D 12, E 10. The W15 E interval 57–69 spans the zone boundary. |
| Las Mellizas | PC1106A 14 | W14 A 10 across drives, then an unlabelled 10. CS-2401 samples B. The A log shows both outside contacts across the T2–T3 break. |
| El Toro | PC1002A 8 | W14 B 10, C 7. In A, CS2109 and CS2110 cover AT3 49–52 and AT4 0–5. One 8 cm total. CS-2451 is a B sample. |
| Tranquilo | PC1203A ≥11 | W14 A 10, B 9, C 6, D 7. The W15 AT5 0–11 band starts at the break. Retain a minimum even though the printed total is 11. |

In the W15 supplement, 64297–64303 are Figs. S2–S8. Unco is in main Fig. 2. Files 64306–64313 supply the corresponding chemistry comparisons. The two final downloads have identical bytes for S10, so an extra independent S9 result cannot be inferred. The ledger identifies the exact drive, band or assay used for each judgment. Multiple assays, replicate cores without independent positions, trace marks for other tephras and unassigned continuations add no sections. Treating the three integrated cross-drive totals as minima tests possible losses.

Positions use [BOOM](https://doi.org/10.1016/j.quascirev.2023.108254) lake or sample coordinates checked against [W15 Fig. S1](https://archimer.ifremer.fr/doc/00497/60839/64296.jpg) with the [same eight controls and omitted-site residuals](../maca-mac1/README.md#reproduce-the-map-and-core-checks), 127–1,393 m. The [Unco check](../hudson-ho/UNCO.md) uses the dated E position. The PC1002A chemistry fix at 71.828465° W, 45.532004° S falls near Escondida. Use the El Toro B lake proxy (BOOM 16377) about 2.24 km west for the A log. Precision in the table permits reproduction. These proxies have lake-scale precision.

## Other lake, peat and marine records

* **Esponja.** [Fagel et al. 2023](https://orbi.uliege.be/handle/2268/304111) (F23, Figs. 1c, 2, 4 and Table 3) place LEs14 in 42 m of water at 45°09′54.3″ S, 72°08′55.9″ W. The last magnetic fine sand within the 155 cm core occupies 148.6–148.8 cm, giving **0.2 cm**. The 148–149 cm interval is the assay window. K₂O of 2.5–2.7% and similarity to CAS-T8 support the authors’ tentative T11 tie. The interpolated age around 1373 BC is younger. Leave T6, the other sands, clay event beds and the two shorter records out. Local T5 here is a different eruption.
* **Castor.** [Elbert et al. 2013, Table S1 and Fig. S1](https://www.dora.lib4ri.ch/eawag/dload/eawag:7175/PDF2/view#page=44) (E13) show CAS-T8 running off the end of CAS-09-1 at 68.0–70.0+ cm. Use **≥2 cm**. No equivalent T8 thickness is reported in ESC. The [registered Fig. 1 star](../maca-mac1/README.md#reproduce-the-map-and-core-checks) lies about 3.4 km from [CAST01](https://doi.org/10.1594/PANGAEA.892502). [Vervoort et al. 2024](https://doi.org/10.5194/nhess-24-3401-2024) (V24, Fig. 1c, §4.3.2 and Fig. S2) describe a **20 cm** H2 bed in the long core. The Unit 5.5 turbidite lies about 15 cm below. Keep these two sections separate. The seismic tie to Lago Pollux supplies no bed width.
* **Fiordo Aysén.** [Wils et al. 2018](https://archimer.ifremer.fr/doc/00417/52854/53755.pdf) (W18, Fig. 6d and Table 2) describe about 35 cm of pumice in MD07-3117. AY-G5a/b at 1027 and 1033 cm are samples within SL-E. The upper 10 cm coarsen as floating pumice settles. The [2020 analysis](https://doi.org/10.1029/2020JB019405) (W20, Fig. 4f) separates an overlying turbidite. River input and lateral drift can concentrate material. Carry **≤35 cm** only under the assumption of local retention with little compaction. Test exclusion and a point alternative. Use the [MD159](https://doi.org/10.17600/7200010) station dot in [W20 Fig. 2](https://archimer.ifremer.fr/doc/00646/75832/76820.pdf#page=3) at (294,574) in a 1224 × 1584 rendering, distinct from AY20 at (269,568). The [three-map check](../maca-mac1/README.md#reproduce-the-map-and-core-checks) gives roughly 0.25 km disagreement. This is a map proxy.
* **Río Zeballos and Cochrane.** [McCulloch et al.](https://doi.org/10.1177/0959683616678460) (MC, Figs. 1–2 and chemistry) give La Frontera **3 cm** at 165–168 cm. The 4,545 ± 35 radiocarbon yr BP result is a maximum. [Stern et al. 2016](https://www.scielo.cl/pdf/andgeol/v43n1/art01.pdf) (S16, Table 1, Figs. 2 and 5, §3.3, Table 7) give about **1 cm** at Edita and identify H2 in Maldonado B among the **<2 cm** layers. Use the A lake position for B. See the [station ledger](../mentolat-men1/ledger.csv). No separate H2 tie and width were found for Augusta or Pepa. Separate H3 at Anónima and probable H1 at TCHA-5B (45 cm, §4.5).

## Atlantic side

[Rodríguez et al. 2025](https://revista.geologica.org.ar/raga/en/article/download/1809/1789) (R25, *Revista de la Asociación Geológica Argentina* 82, 56–79, especially pp. 62–70, Figs. 3–8, 13–14 and 16) describe four Chubut settings. Check their printed positions against the red profile dots in Fig. 3. The [supplementary Table 1](https://revista.geologica.org.ar/raga/en/article/download/1809/1793) gives glass chemistry for the H2 tie. Its repeated analyses add no bed widths. The bone and charcoal dates in Table 2 are 40 cm below the ash about 1 km SE of the ALM profile. Their reported maximum of **3,755–3,767 cal yr BP** conflicts with the older Canopus age. It does not directly date SCH or RC. Retain these sites as ambiguous and report their omission together and separately.

| Section | Physical interpretation |
|---|---|
| SCH · 45°46′09.06″ S, 68°54′11.40″ W | A mantle follows the undulating paleosol for about 100 m under aeolian sand. One **11–20 cm** range retains lateral variability, including possible ponding. |
| RC · 45°27′39.36″ S, 67°11′04.16″ W | Ash settled in a wet interdune. The 11–14 cm tabular remnants have sharp contacts and thin sand admixtures. The overlying lens has an erosive base. Infer surviving local continuity from the consistent thickness and use **≤14 cm** only if the remnant retains the fall. Removal or scour would invalidate this ceiling. |
| ALM · Arroyo La Mata | 5–25 cm, locally lenticular within ephemeral drainage deposits. Channel redistribution prevents transfer to a vertical fall depth. |
| CB · Cañadón de los Boers | Lenses up to 15 cm pinch out and mix with sand and clay. Exclude this concentration. |

**WP542 north of Caleta Olivia.** [Zanchetta et al. 2021](https://www.andeangeology.cl/index.php/revista1/article/download/V48n2-3290/pdf_1#page=3) (Z21, Fig. 1, §4.1, p. 276) propose a cautious **5 cm minimum**. Only the bottom 5–6 cm of LU-3 have the sorting and fresh sharp shard edges consistent with little reworking. Exclude the mixed upper material of the 20–30 cm bed. Basal redistribution could still invalidate the minimum. The shell below (WP542D, DSH8361SH) gives a marine calibration of 3,967–4,216 cal yr BP, median 4,089. Reservoir uncertainty, reworking or incorrect correlation matter here.

### Reproduce the Caleta Olivia position

A search for WP542, WP542D and DSH8361SH in the article and Tables 1–3 yielded no numeric station fix. The sole red study dot in Fig. 1 supplies position only. The black squares mark settlements. Ignore the coloured dispersal limits. In the original 1784 × 1261 raster measure from the upper left, x right and y down. A first visual reading at (1236,234) agrees with the centroid (1236.19,234.09) of 266 pixels at x > 1160, y < 325, red > 185, green < 85, blue < 86. Both checks used the same figure and reader.

Interpolate 69° to 66° W between top ticks x = 996 and 1504, and 45° to 47° S between right ticks y = 18 and 482. The adopted 67.582° W, 45.931° S lies on land about 2 km inland on the full GSHHG coast. The symbol radius alone is about 9 pixels or 4 km. Using bottom x = 503 and 991 at 72° and 69° W and the longer right-edge span to y = 980 at 49° S gives about 67.49° W, 45.90° S. Allow roughly 8 km for registration. Retain the original local interpolation without moving it to a shoreline.

[![Station 1, full study map and enlarged WP542 dot with the retained basal minimum](wp542.jpg)](wp542.jpg)

Adapted from Zanchetta et al. (2021), [Fig. 1 and license](https://www.andeangeology.cl/index.php/revista1/article/view/V48n2-3290), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Added the number, leader, outline, enlargement and notes. See the ledger for the separate textual thickness evidence.

## Search beyond the accepted sections

Search on 29 December 2026 used English and Spanish queries in OpenAlex, Crossref and DataCite, source bibliographies, BOOM and the available paper library. Combine Hudson, volcán Hudson, H2, HU3600, 4000, T5 and Patagonian place names with tephra thickness, outcrops, ash, peat, mire, lake core, marine cruise, borehole, ceniza, tefra, espesor, testigos, turbera, lago, sondeos, cuevas and fiordo. Follow both Aisén and Aysén, Coyhaique, Los Chonos, General Carrera, Cochrane, Río Zeballos, Chubut, Santa Cruz, the Atlantic coast and the Falklands/Malvinas.

* [Naranjo and Stern 1998](https://doi.org/10.1007/s004450050193) remains a priority. A readable original station table or plate was unavailable. BOOM identifies Fachinal, Río Baguales, Elizalde, Lapparent, Verde, Río Ibáñez and Juncal Alto chemistry records without H2 widths. P21 §3.3.1 reports 40 cm at 55 km and <5 cm at 90 km. A distance alone gives no station azimuth. Avoid assigning those values to chemistry locations. The same applies to the regional Coyhaique and Cochrane summaries.
* The [three occurrence records](archive-sites.json) are separate [prediction probes](../../../eruptions/hudson-h2/results/steered-phase-shapes/archive-probes.json). Canopus Hill has a cryptotephra peak in a 139–140 cm peat sample without a visible bed or calibrated detection limit. At Pollux the seismic tie lacks thickness. [Cardich 1984–85](https://sedici.unlp.edu.ar/handle/10915/25154), pp. 269–271, reports about 25 cm of clean ash in layer 3 inside Cueva 3 at Los Toldos, near 47°22′ S, 68°58′ W (P21 Fig. 1, site 23). The charcoal date of 4,850 ± 90 radiocarbon years is below it. Shelter, drift and concentration defeat direct transfer. The old chemistry listing is unsuitable as a cave fix. Test a hypothetical ceiling separately.
* P21 reports >5 cm collectively for sites 23–25. Further checks of the Paunero records (1993–94 and 2000), Cerro Tres Tetas and Cueva de la Ventana, the P21 supplement and Dásovich did not establish independent primary fall contacts, thicknesses and locations transferable from the shelters. Seek the section drawings before using those numbers. The southeast is weakly constrained.
* The Lago Trapi record, Laguna Miranda (Mir-1, HW5), Mallín Pollux and La Trapananda searches left H2 thickness or attribution unresolved. The Lago Shaman attribution is disputed. Searches of the Chile margin, ODP 1233, cruises and boreholes found no additional named hole with a defensible H2 thickness. [Martínez Fontaine et al. 2021](https://archimer.ifremer.fr/doc/00691/80343/102686.pdf), §5.1.2, MD07-3100 T3/100 is cryptotephra with multiple possible sources. Do not use sampler lengths or a cruise midpoint as a station observation.

## Prediction, shape and uncertainty

The [case tables](../../../eruptions/hudson-h2/README.md) separate the primary whole-section Steered Phase Shapes fit (Single) from the signed source survey used for comparison. Neither supplies a joint volume interval. All volumes here are bulk fallout.

**Holdouts.** Before fitting, fix the inputs, station omissions, thresholds and standard partitions. The four Single blocks hold out the following IDs in order. The outer quarter holds out PC0904B, PC0902A, SCH, WP542 and RC together.

| Block | Held out |
|---|---|
| 1 | PC0904B, PC0902A, PC1003A, LF |
| 2 | MD07-3117, LEs14, PC1001D, PC1002A, PC1201A |
| 3 | PC1106A, CAS-09-1, CAST01, PC1203A |
| 4 | PC1105B, PC1103E, SCH, WP542, RC |

Single mean absolute log distance is **0.839** for 11 held-out measurements and **2.150** for the sole distal point, Edita. Spatial errors for minima, the range and ceilings are 0.647, 1.540 and 0.000 respectively. The zero indicates predictions within the limits. The outer minimum and range miss by 1.965 and 1.762 log units. This is weak distal validation.

For the survey, the geometry-only nested screen failed at 17.66, 8.83, 4.42 and 0 km. Use the existing registered outer-only design. The [six survey splits](../../../eruptions/hudson-h2/results/steered-phase-shapes/folds.csv) reproduce the frozen train and test row hashes and observation counts. Geographic log loss is 1.466. Nominal 95% coverage averages 93.8% across blocks and falls to 75% in the second block. Only one quadrant fold (two measurements) and one distal fold (one measurement) support point scores. These are development checks. No holdout score selected a site or a model option.

**Map review.** With relief and GSHHG at proximal, intermediate and full extents, the six displayed Single lines are closed, nested and free of flagged turns. Their maximum WGS84 reaches are about 790, 669, 558, 448, 338 and 213 km from 0.5 to 16 cm, at 96–97°. The source survey has a shorter eastern lobe. The nearest record, 52 km away, is a marine ceiling. Neither the interpolated summit nor the large 195° western gap has direct control. The eastward axis is consistent with the Chubut deposits, but offshore closure and the southeast taper are extrapolations. A trace in Falklands peat cannot set an Atlantic isopach.

Single encloses 16 of 18 sites at 0.5 cm. Southern Edita and Maldonado are outside. At Edita the map gives 0.35 cm against about 1 cm. Maldonado is consistent with its ceiling. At Esponja Single gives 0.89 against 0.2 cm. It falls short at Tranquilo (10.46 against ≥11), SCH (7.71 against 11–20) and WP542 (4.54 against ≥5). The 53 cm Espejo bed is roughly twice the 26.36 cm prediction. Lake focusing, lost contacts and ambiguous correlations limit inference.

**Survey comparison.** The survey encloses 15 of 18 sites. It gives 10.02 km³ including a 2.34 km³ anchored tail. Integrating native median and pointwise quartile fields over Earth gives 14.34 and 6.33–52.5 km³ respectively. The [thinning-law table](../../../eruptions/hudson-h2/results/steered-phase-shapes/volume-methods/volume-methods.csv) gives 9.40, 27.30 and 9.06 km³ for fitted exponentials, power law and Weibull on the extended-perimeter screen. The survey-majority screen gives 9.43, 51.48 and 8.84 km³. The power-law sensitivity is a warning about distal extrapolation.

### Repeat the field alternatives

The [59 scenarios](sensitivity.csv) use the same Single reconstruction on the [phase rows](../../inputs/hudson-h2-phases.csv) with the changes below. Refit from scratch with the existing section method, keeping the same vent except in the vent tests. Report the tail including the fitted amplitude, maximum outer crossing in the local equal-area plane at 8 and 16 cm, and the largest multiplicative change in mapped thickness over the **original** 18 coordinates. Projected distances differ slightly from distances on the ellipsoid. Flag changes above 20% in volume or reach (V, R8, R16) or above twofold at a station (local). These criteria and alternatives were fixed before fitting. A blank result for removal of all eight W15 records means insufficient support.

* Drop each individual section or the listed groups. The southern omission raises volume to 22.23 km³, of which 19.82 is tail. Omitting Esponja alone increases the tail to 13.05 km³ and shortens 16 cm reach from 213 to 145 km. Omitting the eastern outcrops contracts 8 cm reach from 338 to 220 km. Removing the seven ambiguous rows gives 10.95 km³ and 204 km at 8 cm.
* Substitute W14 values from Quijada through Tranquilo in the table order. Low uses 20, 18, 12, 10, 10, 7, 6 cm. High uses 20, 18, 12, 12, 10, 10, 10. Endpoint stress uses 18, 8, 12, 10, 10, 7, 6. Retain the final minimum qualifier. Test Espejo as a minimum alone and with Mellizas and Toro. Test Tranquilo as a full bed separately.
* Treat SCH and WP542 as ceilings at 20 and 5 cm (6.67 km³) or only WP542 as a ceiling (9.12 km³). Test each SCH endpoint as a point, RC as the full 11–14 cm range, Esponja as a 0.2 cm ceiling, and Los Toldos as an extra 25 cm ceiling. Taking the fjord package as an exact 35 cm produces 21.07 km³, whereas omitting it gives 11.97 km³. Such a point would require an implausibly precise local transfer of floating pumice.
* Use the [Ho ledger](../hudson-ho/ledger.csv) coordinates for the seven shared lakes, with Toro B for A. Test WP542 alone at (67.553° W, 45.931° S) and (67.60° W, 46.01° S). Shift the vent by 4 km in each cardinal direction. Separately displace the map proxies together in each cardinal direction by 8 km for WP542, 1.5 km for W15 and 0.3 km for Maldonado, short Castor and the fjord. These registration tests give 11.76–11.98 km³. Correlation and preservation dominate positional uncertainty.

### Replay

Check the file and source hashes in [provenance](provenance.json). Use fresh output directories for the two reconstructions. The survey split plan SHA-256 was `ee5ec1fae1e030cb7fbc60d9287b52839bc6e8f30971a96a33b615d29dc006df`. The design, including Single folds, scenario order and omissions, was `17a12832571aa85985f118c8ab17b7b9545c360568299c4ae4d706310f73da06`.

```sh
python -m benchmarks.verify_sources --case hudson-h2
tephra-isopachs fit hudson-h2 --archives data/audits/hudson-h2/archive-sites.json --output results/h2-survey
tephra-isopachs sections hudson-h2 --output results/h2-sections
```
