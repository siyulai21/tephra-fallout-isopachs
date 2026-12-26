# Liquiñe terrace T2 · Huilo pumice

**One 10 cm bed** constrains the Huilo pumice at Liquiñe, Chile. Figure 4a is a composite section. Its constituent exposures span about 120 m. The adopted position, 39.747802° S, 71.834215° W, is a terrace-scale proxy for this composite section. The publication does not associate sample tb04 with a specific mapped square.

[Original figure](figure-3.jpg) · [Full numbered map and legend](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Original-pixel enlargement and readings](reading-card.png) · [Registration, four picks and hashes](registration.json) · [Field crosswalk for MC9-T2 and MC4-T2](../sections.csv)

## Which beds belong to the fallout record

Astudillo-Sotomayor et al. (2021), [*Fast Holocene slip and localized strain along the Liquiñe-Ofqui strike-slip fault system, Chile*](https://doi.org/10.1038/s41598-021-85036-5), Scientific Reports 11, 5970, pp. 4–5 and Figs. 3–4, supply the position and field stratigraphy. The thickness comes directly from the page 5 text. Only the location requires map extraction.

- **Unit C, tb04.** The authors describe a “10-cm-thick pumice layer” over a forest paleosol at the top of upward-fining fluvial conglomerate. Angular colluvial cobbles overlie the layer. Figures 4b–c identify the contacts and the sampled Huilo pumice. The stratigraphic relation, geochemistry in Fig. S6 and age model in Fig. S7 support their correlation. [Rawson et al. (2015), §3.2.1.3](https://doi.org/10.1016/j.jvolgeores.2015.04.003) distinguish the lower Plinian pumice fall MC9A from the upper scoria MC9B. Accept the measured pumice alone.
- **Unit A, tb01–tb03.** The 2.5 m is the thickness of a cross-bedded sand unit with reworked Neltume lenses. Figures 4d–e identify the redeposition. Preserve the correlation outside the quantitative MC4 input. Neither the thickness of the sand nor the lens geometry bounds local original fall.

## Search before registration

On 12 December 2026, the table search covered the article, its data availability statement on p. 8, [supplement 1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-021-85036-5/MediaObjects/41598_2021_85036_MOESM1_ESM.pdf), including Table S1 and Figs. S3–S7, and the separately posted [Table S2](https://doi.org/10.1038/s41598-021-85036-5). Table S1 lists radiocarbon ages. Table S2's “Location*” has microprobe spot codes, such as 7-2b, with no geographic coordinates. Fig. S4 illustrates terrace correlation. Fig. S5 locates the region relative to earlier isopachs. Neither gives a sample position.

The [4TU identifier printed in the paper](https://doi.org/10.4121/uuid:cbc3519c-d3e3-4dcb-82ed-cdfce0621434) for glass compositions did not resolve in DOI or DataCite lookups. DataCite searches for Astudillo-Sotomayor, Liquiñe, Huilo pumice and Liquiñe glass yielded no matching station register. The terrain product and laser points described in the paper are topographic data. No tb04 key or individual specimen coordinates were identified in the public records. The nearest Huilo point in [Rawson's SD6](../Supplementary_material_Rawson.xlsx) is 130121-07, row 159, about 6.31 km away. There is no plausible overlap within the uncertainty of this registration.

## Position and repeat check

Figure 3a shows relief and fault offsets. Only Fig. 3b has open squares keyed to **T2 outcrop**. The survey of both panels found four such squares in the map, plus the legend example. The T1 and T2 rose diagrams are paleocurrent summaries. The article ties the square symbols to measured exposures. It gives no separate count of georeferenced pumice samples. Use the mean position once, without inferring that all four exposures individually preserved the bed.

| Mark in Fig. 3b | Original x, y in pixels | Longitude | Latitude | Distance to mean |
|---|---|---:|---:|---:|
| [LQ-1](reading-card.png) | 1574, 674 | −71.834411 | −39.747448 | 42.8 m |
| [LQ-2](reading-card.png) | 1597, 706 | −71.834293 | −39.747568 | 26.8 m |
| [LQ-3](reading-card.png) | 1662, 735 | −71.833960 | −39.747683 | 25.6 m |
| [LQ-4](reading-card.png) | 1616, 961 | −71.834196 | −39.748510 | 78.6 m |
| [T2 composite](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 1612.25, 769 | −71.834215 | −39.747802 | — |

The original 1,985 × 1,400 JPEG has a top-left origin. Positive x points right and y down. Pixel centres are half-integers. The numbered image adds 112 px above the original. The card enlarges the original crop x = 1490–1750 and y = 605–1015, exclusive upper endpoints, twofold with nearest-neighbour sampling.

The longitude ticks below panel b give −71.836° at x = 1264.5 and −71.833° at 1849. The parallel at −39.747° crosses y = 571 on the left and 539.5 on the right. The western −39.750° tick is at y = 1385.5. The transform interpolates these printed degrees, assuming WGS 84 because no datum is indicated for the panel. For any pick, including the composite at (1612.25, 769), use

```
longitude = −71.836 + (x − 1264.5) × 0.003 / 584.5
parallel  = 571 − (x − 992) × 31.5 / 989
latitude  = −39.747 − (y − parallel) × 0.003 / 814.5
```

The five control components fit exactly by construction. The upper eastern meridian tick at x = 1849 and the lower eastern latitude tick at y = 1354 reproduce the same coordinates along their respective axes to the recorded pixel precision. The largest residual for these two repeated tick checks is zero at that precision. No independently surveyed control tests absolute accuracy. All picks fall between the calibration ticks. Local spacing is about 0.44 m per pixel east–west and 0.41 m north–south, compared with around 0.38 m per pixel from the 75 m bar. A square is roughly 22 px, or 9 m, wide. Tick rounding and the difference in scale overwhelm pixel precision. The spread of exposures makes **about 0.1 km** a useful indication of position uncertainty, without a formal error distribution.

On 12 December 2026 the visual reading located four open squares and the page 5 text gave 10 cm. A same-reader check of the extracted JPEG border centres reproduced the four picks within a pixel, and rereading Fig. 4 and the text confirmed a single Unit C bed and reworked Unit A. Which exposure supplied tb04 remains unresolved. The replay checks the centre and ink on all four sides of every registered mark. It reproduces the mean and checks both plate hashes with `python -m benchmarks.liquine_registration --verify`.

## Original sources and attribution

Astudillo-Sotomayor, Jara-Muñoz, Melnick, Cortés-Aranda, Tassara and Strecker (2021), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The native JPEG was extracted without rendering or rescaling from page 4, PDF object 108, using `pdfimages -f 4 -l 4 -j s41598-021-85036-5.pdf figure`. The index and reading card add labels and a magnified crop. The source figure and Table S2 are unmodified. [Table S2 upstream](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-021-85036-5/MediaObjects/41598_2021_85036_MOESM2_ESM.pdf)

| Retrieved file | SHA-256 |
|---|---|
| [s41598-021-85036-5.pdf](https://www.nature.com/articles/s41598-021-85036-5.pdf) | `8233fd0d63b90d854a198e9ea10e918e5f50908c69da02a1b579caacea1afcc9` |
| 41598_2021_85036_MOESM1_ESM.pdf | `d646c3736be4166f6bed3642a1b9b4eed28ef33ffa130e70d92a8dc1c400820b` |
| 41598_2021_85036_MOESM2_ESM.pdf | `e3ce0fc38e728be5c13b620f04a8ee5acbdcf6bd73eccca07988933bcd59dcc2` |
