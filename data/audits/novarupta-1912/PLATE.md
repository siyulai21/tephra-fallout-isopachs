# Reading the nine Novarupta sections

[Unmarked USGS plate](../../sources/novarupta-1912/figure-20.png) · [Numbered plate](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/novarupta-1912/logs/numbered.png) · [All contacts](../../sources/novarupta-1912/contacts.csv) · [Vector paths](picks.csv) · [Episode sums](episodes.csv) · [Site decisions](localities.csv) · [Source search and rights](../../sources/novarupta-1912/README.md)

![Nine measured sections, original scale, inset and legend with IDs below each log](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/novarupta-1912/logs/numbered.png)

Read left to right. The first two logs reverse numeric order. The seven red dots are locations of the first seven profiles. The last two lie beyond the inset. Each card is a twofold nearest-neighbour enlargement of original pixels with an added margin. On the **margin bar only**, blue denotes A+B, orange C+D+E, green F+G+H and grey a skipped interval. Bar length follows the drawing, including breaks. Use the printed depth at each break. White space outside the bar contributes nothing. The original colours distinguish units and lithologies. See the original caption above for symbols. The card prefix `>` denotes an interpreted minimum, scored as ≥.

## Readings and review

18 December 2026. A separate reader recorded the log assignments, scaled sums, limits and alternatives before comparison with the other publications. First compilation digest `9fe8980df9146b8434c623f941eba4d3096e0283ea14243b6b3199218af859fa` for the private manifest. The director inspected the original image, checked the vector contacts and reconciled other measurements. These readings share the same graphic. A subsequent informed reviewer used a separate Poppler render at 288 dpi. In order S1–S9 the cross-check gave 753.33, 1307.89, 98.81, 212.75, 341.04, 636.75, 468.92, 128.29 and 25.90 cm, within 0.39 cm of the first sums. This checks the scale and contact picks conditional on layer assignments. The fourth column gives our adoption in cm. Click the section number for the source and contact bar.

| Log and card | Source centre x, base y in pixels¹ | First sum in cm | Reviewed reading | Association or conflict |
|---|---:|---:|---:|---|
| [S2 Knife Creek](logs/S2.png) | 160, 1357 | 1308.07 | ≥1308 | B3 preserved over flows. Exclude package 9 and reworking. C 240 + D 160 + FG 830 give 1230 before the scaled beds. Figure 17 also gives C and D at 4 km NE. Same area, possibly same face. |
| [S1 Baked Mountain](logs/S1.png) | 368, 1390 | 753.63 | ≥753 | Count C 130 only once. Upper fragment broken, unknown clasts and 200 cm mixed sequence excluded. D ~125. Tentative F1, F2 and G in separate beds between flow bands contribute 100 + 80 + 300. Test omission. |
| [S3 Upper Mageik](logs/S3.png) | 580, 1110 | 98.75 | ≥98 | Starts over ignimbrite. Inferred B and F/G divisions do not affect the total. H leader ambiguous. |
| [S4 Katmai Pass](logs/S4.png) | 792, 1140 | 212.37 | ≥212 | Base unexposed. Count only the two clear A bands and B2 and B3 within the mottled sequence. Figure 37 shows a mixed B1 at a plausible nearby or repeated exposure. |
| [S5 Lower Mageik](logs/S5.png) | 996, 1508 | 341.12 | ≥341 | Soil to cap less package 7. [Section 5](LAYERS.md#lower-mageik-creek) documents erosion of B2. The historical card shows the original 341 cm. E and F2 lack separate beds. |
| [S6 South Trident](logs/S6.png) | 1212, 1508 | 636.91 | 637 | Till to cap. Read 375 within broken C below the dashed base of D. Combining those two gives 615. |
| [S7 Katmai River](logs/S7.png) | 1420, 1503 | 468.91 | 469 | Omit ~7.7 cm Katmai collapse mud between B2 and B3. A alone is 29% of the sum, consistent with p. 50. Figure 122 has 120 + 3 + 48 + 280 = 451 cm through G, excluding mud and debris flows. Possible overlap. |
| [S8 Geographic Harbor](logs/S8.png) | 1632, 1504 | 128.58 | 129 | Lower A/B accounts for ~103 cm. CD ~14.5 and FGH ~11.4. [Table 3a](README.md#the-printed-stations) prints 9.5 cm beside an FGH sample. This likely describes the last package. Martin's 55 inches at the bay head supports the scale. |
| [S9 Kodiak](logs/S9.png) | 1844, 1377 | 25.87 | 24 | Thin CD and FGH are each about 2.4 line widths. Prefer the explicit Uganik Bay depth with six colour zones. Do not rescale the three graphical parts to force closure. |

¹ Coordinates on the unmarked 2152 × 2036 image with origin at the top left corner, x to right and y down. Column centres rounded to whole PDF points. Base denotes the first picked contact, including where drawings continue into older or nonfall material. Example at S8, x = 4 × (440 − 32) and y = 4 × (614.9312 − 239). The base of CD at y = 550.4959 pt and its top at 541.3851 pt give (550.4959 − 541.3851) × 100 / 62.73831 = 14.52 cm. No rescaling of the vertical axis within unbroken beds.

## Check the scale or change an interpretation

[PP1791](https://doi.org/10.3133/pp1791) p. 50, figure 20. Use the [278-page PDF](https://www.arlis.org/docs/vol1/D/795250655.pdf#page=66), SHA-256 `e2fdedb34c0ab3166e0a1d057876d28157f7a7d7ae455401eee13f5c4a41c57c`. Original page 66, 612 × 792 points, no rotation. The render uses PyMuPDF 1.26.6 at 288 dpi, RGB, crop (32, 239, 570, 748) pt. The numbered version inserts a strip before the caption at y = 660 pt. Card crops extend ±158 source pixels from the centre and start 40 pt above the integer part of the highest boundary. The script places the enlarged pixels at (30, 88) on each card.

`picks.csv` gives zero-based drawing indices in page order. Join to contacts by row within section, bottom to top. For irregular contacts evaluate the path nearest its mid-width. Line centres of the ruler at y = 467.05670, 435.37671 and 404.31839 pt mark 0, 50 and 100 cm. The middle reads 50.50 on the endpoint calibration. One 0.745 pt stroke spans 1.19 cm. Adjacent scaled beds cancel a shared boundary. Allowing a line width per uninterrupted scaled span and exchanging the two half scales gives a graphical allowance of roughly ±1.4 to ±8.7 cm across the nine sums. At S2 the curved B3 alone spans roughly 41–51 cm by the control hull. This variation, uncertain broken beds and erosional losses make the adopted endpoints approximate. Millimetre-scale digits in the replay are for calculation only. No invented log errors.

```sh
python -m benchmarks.novarupta
python -m benchmarks.novarupta_plate
# Optional original page check with PyMuPDF 1.26.6 installed
python -m benchmarks.novarupta_plate --pdf 795250655.pdf
```

The ordinary replay needs only the public crop and numerical sheets. For a fresh reconstruction of absent files use `--write` on each of the first two commands in order. The [same-site tests](RESULTS.md) change thickness and position separately. Recover the original field book before treating disputed contacts, coeval flow gaps or station matches as resolved.
