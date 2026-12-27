# Las Manchas, LP-212

[Observation](section.csv) · [Source digests and design](design.json) · [Nearby records](neighbours.csv) · [Pre-fit protocol](PROTOCOL.md) · [Published 282-site edition](../README.md)

A field team logged **100 cm of tephra on 17 January 2022** on the LP-212 road, 1.48 km west-southwest of the Tajogaite vent. Their later paper explicitly identifies a complete 2021 deposit. Use one post-eruption reading in a separate test of the reconstruction. The [published survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tajogaite-2021-field-surveys-reported.csv) stays unchanged.

The reading concerns preserved bulk fallout, including lapilli. The report does not provide a separate fine-ash thickness, uncompacted fresh depth, mass per area, uncertainty estimate, or a direct measure of bed loss. An exposed road may retain and shed fallout differently from adjacent farmland. The December eruption end preceded the observation by about five weeks. The source describes unremoved cover. Disturbance, compaction, wind redistribution, runoff and effects of earlier traffic cannot be excluded from the image alone. Avoid treating “100” as centimetre accuracy.

## One field section across two papers

A search extending from [Elliott et al.](https://doi.org/10.1029/2025GB008560) to other La Palma laboratory studies recovered the log in work on magmatic inclusions. The dated observations and sampling geometry, rather than laboratory concentrations, establish the new input.

| Source and locator | Evidence and conflict |
|---|---|
| [Dayton et al. (2023), Deep magma storage during the 2021 La Palma eruption](https://doi.org/10.1126/sciadv.ade7641), [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC9908012.1/sciadv.ade7641_sm.pdf) p. 2, Sample Collection | 17 January 2022, Las Manchas, 28.606552, −17.878136. Main road LP-212, unremoved fallout, approximately 500 m before the lava cutoff. Explicit section depth 100 cm, sampled in seven layers. First description puts LM0 at the top and LM6 at the beginning of the eruption. A later sentence assigns the first three days to LM0. Preserve that discrepancy. |
| [2023 paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC9908012.1/PMC9908012.1.pdf), Results pp. 2 and 4, Fig. 1C and supplement p. 9 Fig. S1 | The Results give 19–21 September at LM6, the end at LM0, and LM0 and LM2 in the second half. S1 shows LM0 above LM1–6, with 19–21 September at LM6, approximately 21–25 September at LM5 and October at LM4. Fig. 1C places the section near the southern margin of the lava field with a symbol hundreds of metres wide. |
| [Dayton et al. (2024), Magmatic Storage and Volatile Fluxes of the 2021 La Palma Eruption](https://doi.org/10.1029/2024GC011491), [open text](https://uu.diva-portal.org/smash/get/diva2:1880597/FULLTEXT01.pdf) pp. 3–4, Fig. 1d and §2 | Same date and coordinates in the middle of LP-212. Section described as containing the entirety of the 2021 eruptive deposit. LM6 covers the first three days and LM0 the final unit in about December. Fig. 1d identifies the 2023 subsamples. The dates draw on [Romero et al.](https://doi.org/10.1016/j.jvolgeores.2022.107642) |

Treat the isolated early LM0 sentence as a likely label error. This inference comes from the text, stratigraphic order and later paper. The 2024 paper reuses the exposure and the photo. It clarifies the authors' interpretation without supplying an independent replicate. Keep a direct whole-section reading. Never add the sampled units to the reported total or promote layer dates to extra thicknesses.

## Does the photograph support a metre?

In Fig. S1 the 20 cm graphic bar spans about 125 native pixels. The vertical alternating strip has roughly 61 pixels per division. At the implied 10 cm per division, about 91 cm of strip is visible. It reaches the upper image edge. Loose debris obscures the base beneath LM6, and there is no unequivocal pavement contact line. These graphical overlays cannot measure the full section.

The original Fig. 1d photo in the 2024 PDF resolves numerals along a physical tape beside the blue board. The archived [manual readings](design.json) refer to JPEG object 267, 828 × 1051 pixels, with row zero at its top. Interpreting the tens as centimetres, approximate label centres at 30 through 90 are y = 362, 459, 551, 631, 707, 779 and 844. The spacing contracts from 97 to 65 pixels per ten divisions. A single linear conversion would distort the depth scale.

The [script](../../../../benchmarks/tajogaite_las_manchas.py) fits the straight-tape perspective relation y = (a + b d)/(1 + c d) by least squares after cross-multiplication. The maximum label-centre residual is 1.8 pixels, rising to 2.5 pixels on leaving labels out one at a time. Extrapolation assigns the frame top about −0.6 cm on this scale and the casing tip near y = 894 about 98 cm. Giving each of the seven label rows offsets of ±3 pixels in all sign combinations and reading the tip at 890 or 898 gives about 96–100 cm on that scale. This finite perturbation is a consistency check. It cannot determine tape zero, case length, wall slope, depth perpendicular to bedding, or the basal contact. Use the reported 100 cm alone. No image-derived interval enters the likelihood.

## Is the position credible?

Treat the printed decimal degrees as WGS84, retaining the reported digits to permit exact replay. The papers supply no survey datum or positional error. Use negative longitude west of Greenwich, resolving the redundant minus and W in the 2024 caption by the signed pair in 2023 and the island location. The release vent gives 1,475 m and a WGS84 initial bearing of 243°. The point lies on land outside all three [Copernicus lava polygons](../POSITION.md).

- The [Cabildo road](lp212.json) places the position about 1.55 m from the LP-212 line, 510 m along it from the LP-2 junction near Las Manchas. On the [2021 orthophoto](lm-ortho21.jpg) the point, near x = 402, y = 402, falls on the two-lane road. The [2024 image](lm-ortho24.jpg) shows a road and dark surrounding ground. Neither image shows conditions on the sampling day.
- Project the route and flow outlines to WGS84 UTM zone 28N. Track the centreline from the perpendicular projection of the printed position towards El Paso. The earliest mapped crossings on the September–early October and 7–10 October outlines are both 550 m ahead. The 17 December flow product first intersects after 275 m. Further entries occur after 314 and 550 m. The closest edge in any direction lies 154 m away in December.
- The approximate 500 m description agrees more closely with the older edge than the nearest December crossing. It may refer to a different margin or a rough landmark. The projected chainage from the opposite road junction is also about 500 m. There is no evidence for choosing among those explanations. Preserve the conflict and the published location. Do not shift it to satisfy the prose. Polygon and road uncertainties exceed the rounding used in the replay file.

## Overlap and sensitivity

The [25 previous records within 500 m](neighbours.csv) include five accepted totals and four early lower limits. Every separation uses the original geotags. The nearest prior record is Romero R13 at 48 m, itself about 36 m from the mapped road. It is an October sum of disjoint components, 20 + 8 + 16 + 26 = 70 cm. [Early profiles and retention assumptions](../ROMERO.md). The 30 cm difference cannot establish net accumulation between visits. Position error, differing environments, local drift, later settlement and later fallout can all matter. The overlap in chronology and local geology makes independence uncertain. Test the influence of R13 separately.

LP67 and LP39, about 110 and 119 m away, identify sampled outcrops without usable totals. LP35 is 224 m away near the flow and reports 182 cm. S004 and S415, 250 and 263 m away, report 80 and 58 cm. Their variation makes a proximity-based substitution unreliable. The registered site values determine no correction to LM.

## Reproduce and credit

From the repository root with the [tested dependencies](../../../../requirements-tested.txt) installed, run

```sh
python -m benchmarks.tajogaite_las_manchas
python -m benchmarks.tajogaite_las_manchas --export results/las-manchas-inputs
python -m pytest -q tests/test_tajogaite_las_manchas.py
```

The first command checks the compact offline bundle against the 282-site records and pinned road and imagery derivatives. The second exports the exact eight CSV files. **Use the bound likelihood input only with the dedicated sensitivity procedure** in the [protocol](PROTOCOL.md). The general fit command would change its interpretation.

Optional upstream replay, using a private cache outside the repository, after reviewing the source terms

```sh
python -m benchmarks.tajogaite_las_manchas --external /tmp/la-palma-public-check --download
```

The replay checks three PDF byte streams and verifies that the public extracts rebuild from the declared responses. Table readings and figure labels remain manual observations to be checked at the cited pages. The procedure stops on changed live files, including changed service metadata. An upstream metadata revision alone need not invalidate the archived geometry.

- Dayton et al. (2023) distribute their article under Creative Commons Attribution–NonCommercial. The 2024 article carries Creative Commons Attribution. The papers and photographs remain at source. This supplement carries factual observations, bibliographic references and hashes.
- **Cabildo Insular de La Palma**, [Red de carreteras de la isla de la palma](https://www.arcgis.com/home/item.html?id=3d35f03a09054a6b8daf446d8ba5d353). Layer 2, road LP-212, OBJECTID 40. Service data last edited 19 September 2020 UTC, item updated 1 March 2024 UTC. The [extract](lp212.json) keeps the returned feature in EPSG:32628, credit, modification dates and the original Spanish reuse terms under `licenseInfo`. The procedure selects one road from the response and computes distances independently. No endorsement is implied.
- **PNOA 2021 and PNOA 2024, CC BY 4.0 scne.es**, historical IGN WMS, [licence](https://creativecommons.org/licenses/by/4.0/). Original 800 × 800 JPEG responses for a 120 m window. The native mosaics may have different acquisition and processing dates.
- [Existing source credits](../../../sources/tajogaite-2021/README.md) cover the released observations, regional land mask and Copernicus EMSR546 MONIT13, 18 and 63 geometries. Only features classified as lava flow enter crossing and separation diagnostics.
