# Two measured sections on Villarrica

Moreno-Yaeger et al. (2026), [Rapid Pleistocene to recent growth of Villarrica volcano](https://doi.org/10.1007/s00445-026-02043-y), *Bulletin of Volcanology* 88, 124. [Supplementary tables](445_2026_2043_MOESM1_ESM.xlsx) · [Original supplementary figures](https://doi.org/10.1007/s00445-026-02043-y) · [Unmarked Figure S3](s3.jpeg) · [Numbered figure](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Coordinates and picks](profiles.csv) · [Axis checks](ticks.csv)

When the supplementary DOCX is absent, the verifier checks the saved Fig. S3 raster against its original extraction hash and replays the profiles from that image. Supplying the documented DOCX also checks the extraction.

**Search on 12 December 2026.** The text on pp. 16–17 identifies the Neltume pumice within the Chinay succession. The stated 9 m describes the succession. The 50 cm description concerns scoria. Neither gives the Neltume thickness. The article's Table 1, all ten supplementary worksheets, supplementary photo and section captions, Rawson SD6 and Fontijn S1–S3 were checked. The data availability statement directs readers to these supplements. The cited Vera et al. (2025) Chilean hazard map for the north of Villarrica could not be retrieved from SERNAGEOMIN. Its dated Chinay charcoal position is reproduced in Table S7. No standalone Palguín bed table was recovered. Reopen the reading if a field log becomes available.

Both logs explicitly label the patterned **pumice fall** as Neltume. Exclude the thin adjacent soil, dark scoria, fine ash, ignimbrite and lava. The photographs show context. Only the vertical thickness of the labelled bed is read from the scale drawing. Positions come from the tables.

| Panel and visual record | Location check | Decision |
|---|---|---|
| 1. Chinay [crop](s3-1-crop.png) · [3× detail](s3-1-detail.png) | The upper panel and Table S1 print 72.8157° W. Table S7 row 47 places the matching 10.2 ka charcoal horizon at 71.815657° W, 39.458875° S, consistent with the eastern flank and only 46 m from CLD160. Table S2 row 178 identifies sample VR-22-13B as Neltume. | A plausible repeat of SD6 row 28. Keep its 47 cm directly reported value once. The schematic yields 47–58 cm as a check. |
| 2. Palguín [crop](s3-2-crop.png) · [3× detail](s3-2-detail.png) | The lower panel prints 72.7895° W. VR-22-14A and B in Table S1 rows 62–63 share 71.78955° W, 39.43682° S. Main Table 1 and Table S7 rows 42 and 45 agree to rounding, including the charcoal ages of 7.5 and 9.6 ka. These two samples locate a single profile, 3.30 km from CLD160. | **MC4-PAL, 32–39 cm**. The Neltume bed is the one pumice fall near the base. Neither A nor B in the overlying Chinay scoria is a second MC4 bed. |

## Calibration and reread

The original JPEG is `word/media/image3.jpeg` in the publisher DOCX, 1,352 × 1,750 pixels, no rotation or resampling. Origin is the top-left corner. Pixel centres start at (0.5, 0.5). Crops use half-open pixel boxes in [profiles.csv](profiles.csv). The numbered copy adds pointers, and the close-ups use nearest-neighbour enlargement. Original and adapted material © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The 12 December visual picks were reread as a self-check by testing horizontal rules over x = 821–921 on the native image. The two dark rules across all 101 columns reproduced the picks exactly. The 100 cm ticks were checked against their own scale at x = 809–813. No ground coordinates were estimated from these drawings.

| Log | Initial top and base y (px) | Rule check (px) | Scale from axis endpoints | Interior checks, maximum residual |
|---|---|---|---|---|
| Chinay | 685.5, 736.5 | 685.5, 736.5 | 900 cm / 883 px | 8 ticks, 6.23 cm |
| Palguín | 1514.5, 1549.5 | 1514.5, 1549.5 | 600 cm / 589 px | 5 ticks, 5.60 cm |

At Palguín the 35 px separation implies 35.65 cm at the whole-axis scale and 33.82 cm over the adjacent 0–100 cm scale. The observed pitches span 94–103.5 px per 100 cm. Allow half a pixel at each end of both the bed and calibration segment. The lower endpoint is 34 × 100 / 104.5 = 32.54 cm. The upper is 36 × 100 / 93 = 38.71 cm. Rounding out gives 32–39 cm. The same calculation for Chinay uses 51 px and 92–103.5 px per 100 cm. The interval covers graphical resolution and scale variation. It gives no estimate of field variation or preservation loss.

[Replay and station reconciliation](README.md) · [Source receipt](upstream.json)
