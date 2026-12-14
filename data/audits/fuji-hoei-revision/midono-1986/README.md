# A 270 cm section with an undivided opening bed

[Nakamura et al. (1986)](https://doi.org/10.18940/kazanc.31.4_253) describe a conformable sequence of Hōei fallout at 水土野, Midono, Gotemba. The text on p. 255 reports **270 cm for the entire deposit**. Keep this observation for a separate test of the whole sequence. **No thickness of A can be isolated here.** Apparent precision in the chart and a special white sample create two opportunities for misidentification.

[Source controls](../../../sources/fuji-hoei-revision/midono-1986/README.md) · [Section calculations](../../../../benchmarks/pacific_hoei_midono.py) · [Map calculations](../../../../benchmarks/pacific_hoei_midono_map.py) · [Wider Hōei review](../EVIDENCE.md)

## How much of the first bed is A?

The authors compare their 17 fall units with the four groups of Miyaji (1984). The contacts they identify are above their units 1, 5 and 14. That places the full basal pumice bed in **Ho-I**, which can include both Ho-Ia and Ho-Ib. Their description includes white through brown pumice, banded clasts, red scoria and lithics. Section 3 discusses sharply contrasting colours *within* individual pumice fragments. A contact within a clast cannot divide the field section.

Figure 2 has a single coarse pumice layer above the soil. The first coarse scoria band above it belongs to unit 2 by the text, Table 1 and Figure 7. Its numeral is obscure. Two independent readers saw the same undivided basal pumice and estimated about 13–14 cm at the printed scale. The graphic reads below reconstruct all [17 units](individual.csv) and [four groups](groups.csv). The normalized columns distribute the 270 cm proportionally across the drawn intervals. The direct columns use the 10 cm bar or the horizontal 0–270 cm scale. Both use the same observed contacts.

| Reading | Whole section, direct (cm) | Ho-I, direct (cm) | Ho-I, normalized (cm) |
|---|---:|---:|---:|
| Figure 2 | 265.56 | 13.65 | 13.88 |
| Figure 7a | 269.86 | 12.82 | 12.82 |
| Figure 7b | 268.07 | 11.71 | 11.80 |
| Figure 7c | 269.73 | 12.13 | 12.14 |
| Figure 8a | 267.15 | 11.83 | 11.96 |
| Figure 8b | 270.58 | 13.23 | 13.21 |

Figure 2 spans 1527 pixels at 57.5 px per 10 cm. The first bed spans 78.5 px. The graphs repeat the stratigraphic column in a different format. The discrepancy gives a check on graphical precision, with **one site, one section**. Using any one of these values as a censoring limit for A would still require an assumption of locally complete preservation and a reliable upper contact.

### Rounding and reproducibility

The group table sums the archived individual readings after rounding each to 0.001 cm. Ordinary floating-point summation on Python 3.11 and 3.12 produced differences of 0.01 cm for Ho-II in Fig. 7b and Ho-III in Fig. 8b. The [calculation](../../../../benchmarks/pacific_hoei_midono.py) now uses `math.fsum` before rounding to 0.01 cm, preserving the original table. The [independent check](../../../../tests/test_pacific_hoei_midono.py) sums the exact binary fractions and separately compares all 60 aggregates with the scaled distance between the two end contacts. Rounding permits at most 0.0005 cm per unit plus 0.005 cm per aggregate. That allowance measures arithmetic effects alone.

## Chemistry and density

Section 4, p. 256, describes preparation and selection of sampled material. Section 10, p. 260, reports five disks per specimen with four readings per disk. The Table 5 first row `1+` represents specially selected white pumice from unit 1. Both readers confirmed this footnote and the first two silica values. The second row gives mixed unit 1. Each major oxide sum equals its printed total at table precision. [Chemistry](chemistry.csv) reports silica under two closure conventions.

* For the ten printed oxides, including all Fe as Fe₂O₃, divide silica by their sum and multiply by 100.
* For comparison with work giving total Fe as FeO, replace the Fe₂O₃ mass by its FeO equivalent, multiplying by 2 × 71.844 / 159.687. Close the resulting ten oxides to 100 again. This is a comparison of reporting bases, with no determination of the oxidation state.

| Sample | Printed SiO₂ (wt%) | Printed total | Closed with Fe₂O₃ | Closed with FeO |
|---|---:|---:|---:|---:|
| 1+, white | 67.65 | 100.96 | 67.007 | 67.340 |
| 1, mixed | 64.09 | 101.45 | 63.174 | 63.596 |
| 2 | 58.00 | 100.73 | 57.580 | 58.114 |

The higher silica content of the handpicked pumice survives normalization. [Baba et al. (2022)](../baba-2022/README.md) also document mixed and recycled clasts. The white subsample measures a constituent and does not determine the thickness or even the continuity of a distinct fall pulse. The trace values in Table 6 are for unsorted units with respect to this white split. There is no separate estimate of the white fraction here.

Section 8 identifies true density by JIS R 6125 and apparent density by a glass bead method. Figure 7b calls the latter “bulk density”. These measurements on clasts and the implied vesicularity have no direct conversion to the mass loading of the deposit, which would also require interclast void space. [Physical readings](physical.csv) reveal a discrepancy. Table 1 gives unit 1 as 2.57 ± 0.02 and 0.67 ± 0.08 g/cm³, implying 73.93% pore volume by the ratio of the two central values. The chart yields about 2.50 and 0.51, implying 79.52%. Figure 7c gives about 80.61% and p. 258 quotes 80%. The apparent-density discrepancy of about 0.16 g/cm³, equivalent to about 20 px, exceeds the discrepancy in any later unit by a factor greater than four. Preserve both accounts. Sampling variability, the distinction between a mean ratio and a ratio of means and drawing or transcription error cannot be separated here.

Page 258 discusses changes in vents and possible relationships with density changes. Pumice and plutonic fragments by craters II and III underlie the older sequence of interpretations. This association supplies context for [competing source positions](../baba-2022/README.md). It does not locate a fixed vent for the 17 units.

## A one-contour elevation discrepancy

Figure 1 superposes the dashed equal-thickness lines attributed to Tsuya (1955) on a topographic base. No station or thickness from another survey entered the primary alignment.

1. Locate the summit triangle, the 4 km bar and the small Midono disk. Mask the marker, its name, the arrow, part of the dashed labels and the bar. The scanned map contains 58,909 retained dark pixels. Use every fifth pixel to estimate the transform. The dashed contours and remaining lettering are noise for the topographic fit.
2. Start the triangle on the [GSI](../../../sources/fuji-hoei-revision/midono-1986/terrain.json) raster maximum of 3772.96 m. Convert the bar to local east and south cell units using WGS84 geodesics. The first trial treats both axes as having the same print scale. A separate trial uses the nominal scan aspect of 325/337.
3. Approximate horizontal distance in cells from each location to the closest 100 m level as the height difference divided by slope, flooring the gradient at 0.5 m per cell. A Gaussian kernel with widths 4 and then 1.7 cells limits the effect of remote lines. Smooth each score field by a one-cell Gaussian. Use L-BFGS-B to refine a translation, rotation and uniform scale by maximizing the mean bilinearly sampled score. Also test a full affine transform and geographically split fits.
4. The [similarity fit](registration.csv) places the marker at about **138.898° E, 35.3434° N**, 13.56 km from the later proposed opening. The text says approximately 14 km east of the Hōei crater. The fitted bar scales to 4079 m. Affine fitting changes the position by 28 m. Fits using the western, eastern, northern and southern portions individually move the marker 21–43 m. The east edge alone moves it 437 m, with weak transfer to the rest of the sheet. These shifts probe sensitivity to line selection. They have no direct statistical interpretation as location errors.
5. An alignment to a repeating contour grid can miss an entire level. Check the [nine printed elevations](height-checks.csv) independently of their numeric labels in the objective. **All nine are 96–125 m below** the modern terrain at their fitted label positions. Even the printed scale placed on the summit with no optimization gives offsets of 112–162 m in the same direction. Along the line east of the Midono marker, the putative continuation of the 500 m contour lies at modern elevations of about 595–603 m. The text obscures one break in this trace.
6. Test for a false match by minimizing squared height error at the nine printed labels alone, starting from both the summit and the refined alignment. Using the literal labels moves the marker 1.06–1.67 km, stretches the 4 km bar to 4.34–4.42 km and worsens the map-wide median contour distance from 1.68 to over 5.4 cells. The lettering of craters II and III would sit roughly 460–700 m away from their mapped rim centroids. Giving every label a +100 m offset reduces the scale discrepancy to about 2% and places the marker 62–172 m from the primary transfer. This countercheck was motivated by the observed mismatch. It supports an apparent one-contour shift in printed elevation labels, with the exact source of the discrepancy still unknown. Retain the printed readings unchanged.

## Is it a repeated station?

The [identity check](identity.csv) gives a current GSI address of 上小林 at the transferred marker. The printed scale without topographic refinement and with the nominal scan aspect places it about 230 m west in 水土野. An approximately 16 px wide dot already represents about 260 m. Allow several hundred metres of uncertainty. Preserve the direct frame and omission alternatives for a whole-sequence application.

The name `MDN01` in the later KML suggests Midono, yet the coordinate lies about 1.28 km southwest and aligns with the area of the older A033 and B054 symbols in 柴怒田. Its whole-sequence plot value is near 135 cm. The nearer `Pond` record lies about 490 m away in 一色, with a plot value near 71 cm. Those plot values require their own [checks on provenance and completeness](../magill-review/README.md). Neither a similar name nor a short distance establishes identity. Preserve the Nakamura record separately, test the impact of excluding close records and avoid treating a large thickness contrast as proof of independent exposures.

## Reproduction

From the repository root in the project environment, run the offline checks.

```sh
python -m benchmarks.pacific_hoei_midono --verify
python -m benchmarks.pacific_hoei_midono_map --verify
python -m pytest -q tests/test_pacific_hoei_midono.py
```

For a native check, provide [the article](https://www.jstage.jst.go.jp/article/kazanc/31/4/31_KJ00003454301/_pdf/-char/ja), Poppler `pdfimages` and the 35 GSI text tiles as `dem-13-X-Y.txt`. The optional geocoder folder uses each [key](identity.csv) as the stem of a JSON file. A later provider update can legitimately change an external hash.

```sh
python -m benchmarks.pacific_hoei_midono --verify --article /path/to/1986.pdf
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pacific_hoei_midono_map --verify --article /path/to/1986.pdf --tiles /path/to/tiles --geocoder /path/to/responses
```

Native checks include PDF and image hashes, the contact and scale strokes, the 90 ticks across Figures 7 and 8, the Figure 7 marker centres, selected line traces and the entire terrain fit. The plotted size series uses average fragment size in millimetres. Filled disks are detected as eight-connected groups of distance-transform maxima. The open circles use four-connected white interiors. Recorded decimals are for numerical audit. Reading the tables, assessing the contacts and evaluating the correlation remain human tasks.
