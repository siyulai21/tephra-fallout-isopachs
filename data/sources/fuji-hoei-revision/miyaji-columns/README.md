# Profile readings from Miyaji (1984)

Naomichi Miyaji, [*Wind Effect on the Dispersion of the Fuji 1707 Tephra*](https://doi.org/10.18940/kazanc.29.1_17), p. 20, Figure 3. [Article](https://www.jstage.jst.go.jp/article/kazanc/29/1/29_KJ00003269885/_pdf/-char/ja) · [Figure 1 and Figure 4 review](../../../audits/fuji-hoei-revision/miyaji-review/README.md) · [Numerical readings](readings.json) · [Tests and interpretation](../../../audits/fuji-hoei-revision/miyaji-columns/README.md)

The paper gives no station keys in these profiles. The archive keeps the measurements and links to the original page. It does not redistribute the scans. Obtain a lawful copy matching SHA-256 `35e6cbdbd514176df5802ef785a6eb15bcd8824e0bab39a178ee0c1a6af806d1`. Extract PDF page 4 with `pdfimages -png -f 4 -l 4 ARTICLE.pdf OUT`. Use `OUT-000.png` without cropping, rotation or page rendering. The SHA-256 of the 2752 × 3953 row-major 8-bit monochrome pixels is `335394845d8ff3cf9dd6b769ccd8ac9e9cc22ed9ff1fde88f18975891f3153dc`. The optional article replay verifies the bytes, both rulers and the initial contact detections.

## Chart conventions

The top-left pixel is (0, 0). x increases to the right and y downward. Intervals in the extraction windows include their lower index and exclude the upper. A pixel is black below 128. Average the first and last indices of each uninterrupted qualifying run. Half pixels record this calculation.

* L1–L7 and T1–T7 name the profiles left to right in panels A (longitudinal) and B (transverse). The chart calls A the dispersal axis. B is an arc at about 12 km.
* In each `x_window` take the columns with at least ten black pixels. Their centres read 0–30 km by 5 in A, 60–110° by 10 in B. In each `y_window` take the rows with at least 13 black pixels, reading 200 down to 0 cm by 20. Heights and abscissae use endpoint calibration.
* For each profile, `x` defines a sampling strip. Use the midline between the two outermost columns with at least 42 black pixels in the 60-pixel `base_window_y`, within [x−50, x+50), as the location. This reduces the effect of slight scan skew at the top of a tall section. Keep both flanks. Their span is a measure of drawing width, with no error model.
* `strong` gives centred runs of rows with at least 37 black pixels in [x−25, x+25) across `window_y`. For the contact vector, remove `clasts` and add `visual`. The initial threshold only proposes contacts. It misses dashes, breaks around symbols and faint ink. It also detects dark clasts in a row. Scanning all fourteen profiles at high magnification gave the following decisions.

| Profile | Native y in pixels | Decision |
|---|---|---|
| L1 | 680, 994.5 | Both are dark clasts. Use 628 for the representative top of the wavy line around 618–637, and 1285.5 for the soil contact crossed by a stump. |
| L4 | 1207 | Inverted triangles between two visible contacts. Keep both narrow upper contacts at 857.5 and 863.5. |
| L7 | 1210.5 | Add the broken horizontal contact above the dark round clasts. |
| T3 | 1748 | Triangles in the thin row. Both bounding contacts at 1738 and 1752 are visible. |
| T4 | 2090 | Round dark clasts. Keep thin bands at 1813.5–1827 and 1935.5–1939.5. |
| T5 | 2163 | Round dark clasts. Include weak or interrupted contacts 2020, 2032.5, 2101, 2141 and 2174. The 2032.5 reading depends on short horizontal segments near both edges below the symbols. |
| T6 | 1982.5 | Broken horizontal stroke at the incoming tie line. |
| T7 | 2236.5 | Approximate baseline where the neighbouring soil line meets large protruding basal clasts. The 2209–2236.5 interval is a host. |

The open pumice symbol corresponds to white pumice, the inverted dark triangle to pale brownish pumice. A few clasts cross or mix across the boundary. The drawing distinguishes black to brown, poorly vesiculated black and red scoria, lithic fragments, ash, soil, weathered tephra and wood. Use the illustrated Ia/Ib tie where distinct. Leave T1 and T7 as host intervals because their basal rows lack a separate contact. Upper lines at the soil mark give the illustrated top only, with possible erosion or alteration. Page 20 explicitly discusses erosion and secondary deposits.

An independent visual pass used a crop starting (712, 521). In that frame the first three profiles had approximate x values 146, 262, 358 and basal y pairs 763→566, 762→678 and 761→676. The first two include wood. The second reader also identified the two breaks, and found no station-coded tie to MK-1 or MK-3. A later reading of L4 after discussion of possible overlap gave about 758→697→668→212 for the floor, the first two contacts and the top. Interpreting both breaks as additional 2 m gives roughly 6 m in L1, but the chart cannot independently establish its true total.
