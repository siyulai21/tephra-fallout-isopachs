# Aegean CI core logs

Aksu et al. (2008) assigned seven samples to the Campanian Ignimbrite across the Aegean. We checked the paper, its three supplementary tables, the RESET eruption distribution, article export and station records for independently tabulated bed contacts. The archived depth widths resolve G1 and N13. The five other correlation records give positions, sample codes and depths with different piston-core top corrections. Supplementary Table 1 explicitly uses uncorrected depths. [Paper](https://doi.org/10.1016/j.margeo.2008.04.004) · [Original depth series extracts](../field-aksu-stations.csv) · [Source files and checksums](../field-sources.csv)

![Numbered selections on the complete Aksu et al. Figure 3](numbered.png)

The grey bands are tephra. Black bands in this figure denote sapropelic sediment. The brackets sit beside the two chosen edges. The two green selections have independent numerical thickness evidence. Rows 81 and 435 of the [669 × 456 source image](figure3.jpg) mark 0 and 11 m. One image pixel spans 3.107 cm. For each missing width we allowed an independent one-pixel reading error at each edge and rounded the resulting centimetre interval outward. If the lower endpoint reached zero we used only the positive upper limit. This allowance describes reading the printed log. Schematization, sampling and local depositional processes add uncertainty. [Pixel coordinates and stable IDs](selections.csv) · [Both edge-allowance calculations](../field-aegean-bounds.csv)

| Selection and original-source detail | Principal evidence | Wider figure interpretation |
|---|---:|---:|
| [1 · MAR03-2, N1](1.png) | 6–19 cm | ≤25 cm |
| [2 · MAR03-28, A2](2.png) | 3–16 cm | ≤22 cm |
| [3 · MAR03-3, G5](3.png) | ≤13 cm | ≤19 cm |
| [4 · MAR03-25, N4](4.png) | 3–16 cm | ≤22 cm |
| [5 · MAR03-27, A5](5.png) | ≤10 cm | ≤16 cm |
| [6 · MAR03-48, G1](6.png) | ≥17 cm recovered at broken core top | 9–22 cm at standard figure resolution |
| [7 · MAR03-49, N13](7.png) | 16 cm | 9–22 cm at standard figure resolution |

The close-ups enlarge the original pixels with nearest-neighbor sampling. The red lines end outside the core. The wider model allows two pixels per edge for the five log-derived readings. G1 and N13 retain their recorded widths in those fits. Run `python -m benchmarks.campanian_aegean --verify` to check every conversion against the principal field ledger. [Interpretation tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-occurrences/README.md)
