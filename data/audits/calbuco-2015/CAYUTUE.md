# A 2015 forest bed at Cayutué

On 29 December 2026 UTC we searched for field profiles outside the eruption surveys. The [soil ledger](forest-soils.csv) adds **one 5 cm reading** and holds one disturbed plot. Distances use WGS84 geodesics against 273 distinct sections at `e3538e3` and the positioned rows of [the earlier inventory](localities.csv).

## CAY17, Chile

[Bertin et al. (2021)](https://doi.org/10.3390/f12101305), §2.3, p. 7, give **5 cm in situ** at the *Fitzroya* sampling forest during the March 2017 field campaign. Their 1–2 cm estimate for the area is a different quantity. Figure 1 on p. 4 shows regional isopachs. Figure 4 on p. 7 identifies the upper ash as Calbuco 2015, beneath mulch and above a separately drawn, tentatively 1893 unit. The drawing gives no numeric lower contact for this bed and appears thicker than the prose on its metre scale. Use the explicit field measurement once. The tree cores and the older units supply no additional thicknesses.

Use the stratigraphic section as the forest measurement position. The authors identify it with the study site but do not specify the offsets of individual measurements. Figure 4 gives UTM 18G, 727011 m E, 5428146 m N. [Latitude band G](https://earth-info.nga.mil/?action=coordsys&dir=coordsys) spans 48–40° S. Assuming WGS84 in zone 18 south, EPSG:32718 to EPSG:4326 yields 72.289949441° W, 41.266228083° S, 28.374 km from the catalogue vent. The approximate forest coordinates 41°15′ S, 72°16′ W in §2.3 lie 2.656 km away. Prefer the section label. Conversion digits preserve the calculation only.

The authors attribute the ash to direct fall. Infer a complete local bed from the post-eruption section with a distinct surface and underlying older deposit. Neither an internal pulse contact nor the contribution of 30 April is resolved. Keep the whole bed undifferentiated. Annual precipitation over 5 m, poor drainage, a low to moderate slope and almost two years of exposure could have caused local accumulation, erosion or compaction. No correction or one-sided limit follows. Nearby V-DB290415-3 (0.2 cm, 4.334 km) and V-DB280415-2 (1.2 cm, 4.673 km) are separate earlier sites. The contrast makes omission of CAY17 a useful sensitivity check.

[Publisher PDF](https://mdpi-res.com/d_attachment/forests/forests-12-01305/article_deploy/forests-12-01305.pdf), 4,961,404 bytes, SHA-256 `c894163aac01cc3920783e6985f444dee6ce8babe1015acd5f15a5b474423684`. Coordinates converted and observations summarized from Bertin et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## D18-MR, Argentina

[Domínguez (2018)](https://rdi.uncoma.edu.ar/bitstream/handle/uncomaid/15501/Dominguez%20Carla.pdf?isAllowed=y&sequence=1#page=20), §§5.2.1 and 5.2.3, pp. 10–11 and 20, reports a 3–5 cm upper ash layer, probably from Calbuco in 2015, in a survey of four 40 cm pits within 7,182.94 m². This refers to the Plaza Mis Retoños plot in Junín de los Andes. The report distinguishes a stony fill below the ash but also describes alteration of the upper horizons by filling and levelling. The housing development dates to 2011. That date does not establish the last surface disturbance. Neither primary preservation nor a direction of bias can be inferred. Retain a single plot range outside fitting. Reopen with pit logs establishing the original surface and the timing of grading. The indexed PDF text was readable. A repository challenge prevented independent inspection of the profile photographs or a PDF hash.

The southwest corner proxy uses the unique common vertex in the street coordinate lists for [Piré Mahuida](https://callejero-argentina.openalfa.com/calles/pire-mahuida-101-viviendas-junin-de-los-andes-municipio-de-junin-de-los-andes-departamento-huiliches) and [Vidal Pérez](https://callejero-argentina.openalfa.com/calles/vidal-perez-101-viviendas-junin-de-los-andes-municipio-de-junin-de-los-andes-departamento-huiliches), © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) via OpenAlfa. It locates no specific pit. R-T10 and R-T11 are 816 and 832 m away. The nearest fitted section, V-CAL094, lies 1.217 km away.

## Search and the Romero register

Web queries included `Calbuco 2015 ash thickness forest`, `Calbuco erupción cenizas espesor sitio muestreo Neuquén suelo`, `Cayutué Calbuco 2015 ceniza Bertín`, `LB250317` and `Mis Retoños Junín de los Andes`. The [UACh thesis announcement](https://diario.uach.cl/geologa-realizo-primer-estudio-dendroquimico-en-alerces-para-identificar-erupciones-volcanicas-durante-los-ultimos-500-anos/) concerns the same forest. [Romero et al. (2021)](https://doi.org/10.1016/j.jvolgeores.2021.107281), §4.1, link the older Cayetué deposit of about 10 cm to CHF-3. Their 2015 unit is CHF-12.

The [pre-proof](https://www.academia.edu/49348041/Journal_Pre_proof_Centennial_scale_eruptive_diversity_at_Volc%C3%A1n_Calbuco_41_3_S_Northwest_Patagonia_deduced_from_historic_tephra_cover_bed_and_dendrochronologic_archives), §3.1, pp. 5–6, counts 150 Chilean and 22 Argentine 2015 sites. [Table S1](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-mmc3.xlsx), sheet *All data points*, A2:I29, gives P1–P27. The six thickness columns cover CHF11, CHF10, CHF9, CHF3, Ca13 and CHF1. None covers CHF12. [S2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-mmc4.xlsx) and [S3](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-mmc5.xlsx) are compositional. [Figure 4](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-gr4_lrg.jpg) identifies A–D at P6 but the numerical depth scale starts at the base of CHF12.

All 27 S1 latitudes are around 49° N. To test a hemisphere error, project B,C as longitude, latitude from EPSG:4326 to 32618, then invert the same metres as 32718 to 4326. Compare to the separately printed positions atop the six columns of [Figure 3](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-gr3_lrg.jpg), converting south and west as −(degrees + minutes/60 + seconds/3600). Residuals in metres follow.

| Section | P23 | P14 | P5 | P6 | P15 | P16 |
|---|---:|---:|---:|---:|---:|---:|
| Separation | 0.6 | 1.6 | 1.4 | 216.2 | 8.5 | 47.1 |

This supports a hemisphere error but leaves P6 and P16 particularly uncertain. No inferred position enters fitting. Seek the CHF12 station export before matching the labelled points in [Figure 6c,e](https://ars.els-cdn.com/content/image/1-s2.0-S0377027321001104-gr6_lrg.jpg) to the earlier surveys. Their symbols lack a P-number key. An independent registration, overlap review and permitted figure record would be needed for unresolved sites. No value came from a contour.

| Publisher file | SHA-256 |
|---|---|
| mmc3.xlsx | `d355e58c6678f6b0d361bdf74af90305d71927005b489a98364e34767544f3df` |
| mmc4.xlsx | `725c6a618a977957cd943e9fcba460bb3c8132958711849e875004740819b1e2` |
| mmc5.xlsx | `fb1f105459d48b63df8601a4b20a09d0836a3f8f11a1b3e4695d788bcc597c46` |
| gr3_lrg.jpg | `2fac53943031110646336094a21fbbbbfe9642652df093d54d2a9bab755491ea` |
| gr4_lrg.jpg | `6f527a0259df383c722c9b86f53a8caa02bfdca13c825ca848ce24dc8e45a68a` |
| gr6_lrg.jpg | `ec845b430328af93166779d62e1c3c937e473566d82b80443e56cb52fbff95a8` |

## Cayutué field sensitivity

Including 5 cm at the plotted section moves the whole-section SPS field from **0.32434 to 0.32779 km³**. Using the approximate forest locator instead gives 0.32772. A minimum scenario, coding a partial bed with at least 5 cm, gives 0.34968. The low 0.89 cm median at the actual section and the difference from the earlier estimate merit a check on local retention. Wet soil alone does not establish loss. The joint fit moves from 0.27106 to 0.27288 km³ with no new pulse assignment. The [Andean lake constraints](HUECHULAFQUEN.md) remain separate.

[Earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/calbuco-2015-phases.csv) · [Earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/calbuco-2015-huechulafquen-reported.csv) · [Earlier fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/calbuco-2015-huechulafquen-fitting.csv)
