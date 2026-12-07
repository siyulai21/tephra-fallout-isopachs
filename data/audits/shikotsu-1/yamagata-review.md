# Seven reviewed Yamagata fallout readings

The 7 December 2026 review corrects six readings and identifies a previously unnumbered 35 cm field point. Yamagata's original thickness map is Figure 4 on printed page 448. The author maps Spfa-1 fallout from the Shikotsu caldera-forming eruption. The map labels are in centimetres. The original tables cover eruption magnitude and components, and the GSJ point release carries no crosswalk to these historical exposures. The reviewer identified the digits and the overlooked dot. The audit checked them on the paper's embedded scan. Contours cross several digits, particularly at the adjacent 53 and 45 cm stations. [Original paper, p. 448](https://juen.repo.nii.ac.jp/record/4757/files/kiyo19_2-04.pdf#page=4) · [Table search and previous field review](second-review.md) · [Numbered map and all 129 candidates](figures/yamagata.md)

| Figure ID | Earlier reading | Reviewed cm | Registered position (N, E) | Principal decision |
|---|---:|---:|---|---|
| Y00-024 | 90 | 50 | 42.9147°, 141.7227° | Keep the source reading. Native S145 (170 cm) lies 0.29 km away in a dense group. The exposures have no published crosswalk. |
| Y00-047 | 500 | 300 | 42.7535°, 141.8286° | Keep the source reading. Native S079 (>120 cm, estimated) is 1.22 km away. S086 (350 cm, estimated) and S137 (265 cm) are also within 1.31 km. |
| Y00-068 | 88? | 80 | 42.3918°, 142.2816° | Newly fitted measurement. The nearest earlier field record is 5.13 km away. |
| Y00-100 | 15 | 10 | 42.8402°, 142.9530° | Correct the existing fitted measurement at the same marker. |
| Y00-118 | 33? | 53 | 42.4707°, 143.4093° | Keep the source reading. Native S092 (50 cm, estimated) lies 2.18 km away. |
| Y00-119 | 43? | 45 | 42.4589°, 143.3949° | Newly fitted measurement. This is the lower of two separate printed dots. S092 lies 3.76 km away, just beyond the 3.5 km screening distance. An omission tests this decision. |
| Y00-129 | Unnumbered | 35 | 42.9543°, 141.5453° | Add the marked dot to the figure inventory. Native S077 (50 cm, estimated) lies 0.95 km away. S118 (30 cm, estimated) lies 1.44 km away. The original exposure's identity remains unresolved. |

The principal fit uses the native observations where the field symbol falls inside the existing 3.5 km registration screen and independence cannot be established. The register keeps the measured map readings for all four such stations. Different published thicknesses can occur at neighbouring outcrops, so proximity alone does not establish which section the author visited. The four substitutions below use each map value at its own mapped position and remove one nearby observation each. [Map registration and nearest records](map-registration.csv) · [Original GSJ features](../../sources/shikotsu-1/fall-points.zip) · [Preceding transcription, immutable edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6a50ae4dfd1f20b8f13f96cae0110f6308be7c04/data/sources/shikotsu-1/yamagata-pixels.csv)

![Original scan crops for the seven field readings; margin ticks identify the marker in each crop](figures/yamagata-reviewed-readings.png)

## Registration of the green dot

The submitted 408 × 514 pixel crop aligns to the archived 966 × 688 pixel figure. Five windows of unmarked print determine the horizontal and vertical scales and offsets. A robust least-squares fit compares the greyscale pixels with the unmarked map at the numbered plate's twofold display scale. Four disjoint check windows independently recover the translation to within 0.01 original map pixel. The centre of the green disk is (214.5, 203.0) in the screenshot. It projects to (259.84, 191.53) on the original, over the dot immediately left of the 35. Marker picks in the station table are rounded to 0.1 pixel. Geographic registration has separate, kilometre-scale uncertainty. [Submitted crop](../../sources/shikotsu-1/yamagata-review/reviewer-crop.png) · [Transform, windows and source hashes](../../sources/shikotsu-1/yamagata-review/registration.json) · [Archived native-resolution print](../../sources/shikotsu-1/yamagata-review/fig4-native.png)

![Submitted green mark beside the aligned original figure and recovered field marker](figures/yamagata-129-registration.png)

The public PDF has SHA-256 `c888dcad260aa5e258764e9fa9e5ea190caa54473f39f7966315533399acc809`. To recover the native figure, extract the 2,009 × 3,032 pixel monochrome image on PDF page 4 with `pdfimages -f 4 -l 4 -png` and crop its unscaled pixels to (235, 1444, 1820, 2575), left and top inclusive, right and bottom exclusive. The registration receipt also records the earlier rendered-page crop and the affine transform from the submitted screenshot to that map. [Publisher's PDF](https://juen.repo.nii.ac.jp/record/4757/files/kiyo19_2-04.pdf) · [Visual replay](../../../benchmarks/japanese_caldera_maps.py)

## Effect on the reconstruction

The principal input now contains 292 quantitative sites, including 59 from Yamagata. The preceding 290-site median map integrated to 237.62 km³, and the revised map integrates to 237.56 km³. Testing the 35 cm observation in place of S077 gives 237.67 km³. Substituting all four reviewed map points for S145, S079, S092 and S077 gives 237.26 km³. The local median at Y00-129 changes from 59.99 to 59.63 cm when it replaces S077. Those predictions use the surrounding field data too. Holding out Y00-119 gives 237.51 km³. These tests use direct quadrature. The case page reports the integral of the published median grid. [All 25 fits and local predictions](wrapped-sensitivity.csv) · [Current Shikotsu case](../../../eruptions/shikotsu-1/README.md)
