# Southern Fuji trench profiles

[Original Fig. 3, left and legend](../figure-3-left.jpeg) · [Numbered left](fig-3A.png) · [Original right](../figure-3-right.jpeg) · [Numbered right](fig-3B.png)

[Source review](../README.md) · [S-22 ledger](../../../audits/fuji-s22/localities.csv) · [S-18 ledger](../../../audits/fuji-s18/localities.csv) · [Ōsawa ledger](../../../audits/fuji-osawa/localities.csv)

All 20 columns in [Takada & Kobayashi (2007), Fig. 3, p. 334](https://www.gsj.jp/data/bulletin/57_11_02.pdf#page=6) have a card. The blue arrow above each enlargement points to that column. The dots, diamonds, hatch and fills in the [legend](../figure-3-left.jpeg) distinguish scoria fall, cone material, reworking and soil. The connecting lines correlate layers across trenches. Section heights are vertical depths in metres. A dash below means the source supplies no separately measured thickness for these targets. It carries no implication about the extent of fall.

| Card | Station | Fig. 3 x, px | Detail in the source | Decision in cm |
|---|---|---:|---|---|
| [A01](A01.png) | GS-FJ-1 | 55 | §3.1 | Ōsawa 70. Use a corrected summit proxy. |
| [A02](A02.png) | GS-FJ-2 | 122 | §3.2 | Ōsawa 23 |
| [A03](A03.png) | 021108-03 | 191 | [Fig. 6](../column-6.png) | S-22 8–14 and Ōsawa 5–10 |
| [A04](A04.png) | GS-FJ-5 | 257 | [Fig. 7](../column-7.png) right | S-18 3–8. Hold the possible Ob bed. |
| [A05](A05.png) | 021121-01 | 324 | [Fig. 7](../column-7.png) left | Mixed scoria. Hold. |
| [A06](A06.png) | GS-FJ-5′ | 392 | [Fig. 7](../column-7.png) middle | S-22 7–12. Hold mixed S-18. |
| [A07](A07.png) | GS-FJ-4′ | 459 | [Fig. 8](../column-8.png) | S-22 6–35 and Ōsawa 26 |
| [A08](A08.png) | GS-FJ-4 | 525 | [Fig. 9](../column-9.png) | S-22 30 and Ōsawa 15. Hold mixed S-18. |
| [A09](A09.png) | GS-FJ-6 | 592 | [Fig. 10](../column-10.png) | Hold both mixed targets. |
| [A10](A10.png) | GS-FJ-14 | 660 | §3.6 | — |
| [B01](B01.png) | GS-FJ-7 | 106 | [Fig. 12](../column-12.png) | S-22 15–20 and S-18 3–8 |
| [B02](B02.png) | GS-FJ-8 | 173 | [Fig. 13](../column-13.png) | S-22 13. Hold mixed S-18. |
| [B03](B03.png) | GS-FJ-12 | 243 | §3.9 | S-22 8 and S-18 12 |
| [B04](B04.png) | GS-FJ-9 | 312 | §3.10 | — |
| [B05](B05.png) | 021112-02 | 380 | §3.11 | — |
| [B06](B06.png) | 021112-01 | 445 | [Fig. 16](../column-16.png) | S-22 8 and S-18 4. Earlier A or D assignment for the lower bed. |
| [B07](B07.png) | GS-FJ-10 | 512 | [Fig. 17](../column-17.png) | S-22 14–19 and S-18 4–9 |
| [B08](B08.png) | GS-FJ-13 | 580 | §3.14 | — |
| [B09](B09.png) | 021124-02 | 646 | §3.15 | — |
| [B10](B10.png) | 041126-1 | 716 | Fig. 3 | — |

## What the graphic intervals represent

We checked the section descriptions and site-coded GSJ field tables before measuring contacts. Nine accepted intervals fill specific gaps. The other accepted entries in the table use numerical field values. At A04 the authors explicitly allow an alternative identity for the upper bed. Its contacts remain available in the [S-22 readings](../../../audits/fuji-s22/section-readings.csv), together with the five supported readings. See also the [S-18 readings](../../../audits/fuji-s18/section-readings.csv) and [Ōsawa reading](../../../audits/fuji-osawa/section-readings.csv).

Both axes index source pixel centres from zero at upper left. x increases rightwards, y downwards. No PDF page rendering or resampling precedes measurement. Cards show 2× nearest-neighbour enlargements and place the colour-coded contact markers in the margins. Fig. 3 x in the header locates the column. Contact x is given separately where the section changes shape. A06 uses only the right-hand ledge of Yu-2 at x = 614 in Fig. 7. A07 spans both edges of the scoria wedge above the eroded A surface. The short side at x = 126 comes first and the long side at x = 83 comes second. The two thicknesses express real variation in the drawing. Both contribute to one interval.

Each [scale](../../../audits/fuji-s22/section-controls.csv) uses the outer full-metre ticks. Intermediate full-metre ticks and a half-metre tick independently check linearity. The absolute maximum deviation from fitted depth is 1.015 cm in Fig. 6. Figs. 7 and 12 have separate one-metre axes. Use the local scale for each. The two Fig. 3 panels provide separate checks at a smaller scale. All summary values lie inside the envelopes computed from detailed figures.

For a span of *n* metres at *p* pixels per metre, allow ±1 px at each scale anchor and ±1.5 px per contact. These are reading allowances for strokes and rasterization. The endpoints in centimetres use the extreme top-to-base differences *a* and *b* in pixels.

```text
lower = floor[100 (a − 3) / (p + 2/n)]
upper = ceil [100 (b + 3) / (p − 2/n)]
```

At B01 the Yu-2 contacts in Fig. 12 span 26 px from 175 to 201 at 147 px/m. The nominal drawing gives 17.69 cm. Outward rounding of 100 × 23/149 and 100 × 29/145 gives 15–20 cm. The paper gives a depth to this bed of 63 cm, consistent with the drawn top at roughly 62 cm. The two-part bed remains distinct from the uncorrelated mixed scoria above it. Section 3.7 places S-18 beneath Yu-2 and above B and C.

These brackets reflect what the drawings resolve, conditional on preservation and identification. The sampling uncertainty, compaction, possible loss of fines and local redistribution remain unmeasured. No extra log error was assigned. Omission tests remove all scaled logs together and separately remove the two Kita-Takahachi positions for S-22.

## Review record

On 2026-12-13 two project agents separately read the original GSJ figure streams. The [second transcript](../trench-recheck.csv) records blind visual estimates at A03, A04, B01 and B07, for each target in both the detailed and summary panels. All 16 readings lie within the corresponding detailed brackets. At A06 and A07 the second review was informed by the alternative interpretations. It confirmed a ledge of about 10 cm and a wedge spanning about 8–33 cm. These are checks of the same published drawings. The repeat readings add no new observations.

Review of the original Japanese field descriptions changed the treatment of drawn beds. Sections 3.4.5, 3.5 and 3.8 explicitly describe scoria mixed into weathered soil at A08, A09 and B02. The drawn widths cannot identify the proportion of the target that remains. The two later S-18 table values of 26 and 10 cm at A08 and B02 are retained as disputed evidence. An earlier log's S-11 immediately above the Kg marker at A07 and A08 corresponds to the revised Ōsawa interpretation in OFR 702. The nearby Zu layer at A07 has its own thickness. S-17′ also has a separate position below Yu-2 at A06.

## Site links

OFR 702 station IDs anchor A01, A02, A07, A08, B02, B03, B05, B06 and B08. The [source checks](../../../audits/fuji-osawa/source-checks.json) include the A01 correction. Fig. 3 spells A03 as 021108-3. Section 3.3 uses 021108-03 and identifies the 4,120 ± 40 yr BP soil 021108-03-3C below F2. The later discussion on p. 350 inadvertently repeats the identifier for the 3,710 ± 40 yr BP sample at A02. Takada et al. (2016) identify the latter as 02-2C, no. 100, Beta-173163, within about 20 m of the A02 station. No. 112, Beta-175739 fixes A03. No. 12, Beta-173165 fixes A09 by sample 06-2C. These ages locate the profiles and date separate material.

At A04, A05, A06, B01 and B07 the field accounts give a crater position. The [extraction code](../../../../benchmarks/pacific_fuji_trenches.py) uses the centroid or the closest bearing on a named OFR 777 rim. The coordinates locate the feature approximately. Original Fig. 3 supplies no geographic coordinates. No thickness was derived from a contour, and no geographic position was read from a map.

## Source verification and rendering

The [manifest](../upstream.json) lists each figure, PDF page, embedded object, dimensions, stream hash and native crop. The complete Fig. 3 panels and the section windows are from GSJ / AIST, Takada & Kobayashi (2007), [doi:10.9795/bullgsj.57.329](https://doi.org/10.9795/bullgsj.57.329). The review cards add labels, arrows and interpretations. The masks in Fig. 7 remove map and photograph areas with the local coordinates unchanged. [GSJ reuse terms](https://www.gsj.jp/en/license/)

```bash
python -m benchmarks.pacific_fuji_visual --verify
python -m benchmarks.pacific_fuji_visual --verify --paper /path/to/57_11_02.pdf
```

The first command compares RGB pixels against a fresh rendering with Pillow and the Matplotlib DejaVu faces. The second additionally recovers the original JPEGs using Poppler's `pdfimages -j -f 6 -l 20`, authenticates them and checks every retained pixel before annotation. Use the GSJ edition linked above. Omit `--verify` to regenerate the cards.
