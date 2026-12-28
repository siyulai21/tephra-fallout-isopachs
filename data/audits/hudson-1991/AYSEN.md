# Hudson 1991 at Aysén Fjord

[Survey](PHASES.md) · [Phase register](../../inputs/hudson-1991-phases.csv) · [Current observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-reported.csv) · [Current fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-fitting.csv)

**H91-AY20** adds one marine gravity core at 72.949° W, 45.435° S. Use **1.5–2.5 cm** for the preserved 1991 bed, inferred graphically from the marked interval in [Wils et al. (2020), Fig. 9](https://biblio.ugent.be/publication/8679183/file/8679184.pdf#page=13). The authors identify the layer and plot its extent. They give no numerical thickness. The range allows for reading the figure. The original amount delivered through the air may fall outside it.

## Why this layer

[Wils et al. (2020), §§3 and 4.4, pp. 5–6 and 13–14](https://doi.org/10.1029/2020JB019405) compare AY20, collected in 2009, with MD07-3117, collected before the 2007 earthquake. Both contain brown to transparent glass with a basaltic trachyandesite composition. Their electron microprobe analyses, plotted as crosses and plus signs in Fig. 9, support Hudson on elevated TiO₂ and K₂O. In AY20 the authors anchor their excess ²¹⁰Pb model to the upper 2007 earthquake turbidite. A sedimentation rate of 2.16 ± 0.46 mm/yr on event-free depths dates the tephra to 1989–1995. The authors identify it with Hudson 1991. The weak ¹³⁷Cs signal supports the broader chronology above the older turbidite and cannot provide an independent ash date.

* The authors consider AY20 complete because it retains the 2007 turbidite at its top. In Fig. 9 the red tephra interval has sediment above and below, between the purple 2007 deposit and the blue turbidite dated to 1954–1972 and attributed to 1960. [Van Daele et al. (2014), Figs. 3 and 5](https://doi.org/10.1111/sed.12070) describe the younger flow deposit, including imbricated mud clasts and climbing ripples. Its base at about 16 cm in AY20 is above the ash. Exclude all of that deposit.
* The piston core MD07-3117 lost about 5 cm of surface sediment during retrieval. The red tie ends at the disturbed core top. The 5 cm is a correction to sample depths. Use MD07-3117 for correlation only. Neither a full thickness nor a reliable intact minimum can be read there.
* The separate, dated layer at two sites supports a fallout interpretation. Sediment focusing, mixing, delayed transfer and compaction remain possible in the fjord. Keep the local interval once with `SectionCompleteness=complete`. The location is consistent with the northerly first fall, but neither the broad age window nor the chemistry establishes which August falls contributed. Use `undifferentiated_distal` and `PhaseAttribution=unknown`. Exclude the record from pulse-resolved checks. The combined survey assumes that the local bed represents the target eruption.

## Reading the AY20 section

Use the physical depth scale beside AY20 on PDF page 13. The right-hand age model removes event thicknesses and the correlated marker narrows to a line there. The other end tapers at the piston core. Take the width only where the red band meets the AY20 column. Coordinates below use the uncropped page from the top left with y increasing downwards.

| Rendering | AY20 depth ticks, cm | Tick y, px | Red band beside AY20, rows inclusive | Reading |
|---|---|---|---|---|
| 1237 × 1600 | 0, 10, 20, 30, 40 | about 218, 326, 435, 543, 651 | x 632–633, y 424–444 | 21 × 10 / 108 ≈ 1.94 cm |
| 1224 × 1584 | 0, 10, 20 | 216, 323, 430 | x 626 and 629, y 420–440 | 21 × 10 / 107 ≈ 1.96 cm |

On the first rendering, project both edges across the photograph and CT panel to x 489. They meet the left red band at about y 425 and 444. The 20 cm tick interrupts the colour there. This puts the two contacts at roughly 19 and 21 cm depth. Shifting each graphical edge by two pixels independently allows 17–25 pixels, or 1.57–2.31 cm at 108 pixels per 10 cm. Round the endpoints outwards to the nearest 0.5 cm. The second rendering checks the scale on the same figure. The photographed material has variable contrast and the darkest streak occupies only part of this interval. The correlation band is the authors' interpretation of the bed. Its graphical precision cannot establish the purity of the layer.

## Registering the position

Start with [Wils et al., Fig. 2](https://biblio.ugent.be/publication/8679183/file/8679184.pdf#page=3), PDF p. 3 at 144 dpi, 1224 × 1584. The black AY20 dot is at **(269, 568)**, west of the MD07-3117 dot at (294, 574). Rescaling to 1183 × 1530 gives (260, 549) and (284, 554), consistent with a separate rendering. The [Mentolat core registration](../mentolat-men1/README.md) uses the same tilted grid. The 72.95° W line runs from (272, 350) to (255, 848). The longitude spacing is about 238 pixels for 0.05°. The 45.40° and 45.45° S ticks are separated by about 337 pixels. Apply

```text
lon = −72.95 + [x − 272 + (y − 350) × 17 / 498] / 4756
lat = −45.40 − [y − 335 − 0.027 × (x − 294)] / 6740
```

This gives (−72.94907, −45.43467). The map scale is about 16.5 m/px, the symbol spans about seven pixels and the far upper 72.80° W tick checks to within about 84 m. Round to three decimal places. The rounded point is in the inner fjord, 51.71 km at bearing 1.82° from the catalogue vent on WGS84. Puerto Chacabuco and Puerto Aysén, the two first-fall observations, are a further 10.93 and 20.44 km from this position respectively. All three are distinct.

For a location check, [Van Daele et al., Fig. 1, p. 863](https://www.vliz.be/imisdocs/publications/ocrd/279057.pdf#page=3) marks AY20 near (665, 544) on a 1233 × 1620 page. Interpolate x between 73° W at 556 and 72°50′ W at 944, y between 45°20′ S at 232 and 45°25′ S at 488. This gives (−72.95318, −45.43490), about 0.32 km from the unrounded Wils position. Use Wils for its larger local scale and direct pairing with the bed diagram. A position sensitivity check can move AY20 to (−72.953, −45.435) with all other fields fixed. Treat the difference as a map discrepancy. Neither fix has navigation precision.

## Rechecking the sources

Checked 27 December 2026 UTC. The [Wils supporting tables](https://doi.org/10.6084/m9.figshare.12356189.v1) document grain size, turbidites and radiocarbon control in MD07-3117. They supply no numerical AY20 contacts. Searches of DataCite and PANGAEA for the fjord and cores did not recover an AY20 navigation log. A coring log or an original contact table could refine the map position or replace the graphical interval.

| Local filename | Source | SHA-256 |
|---|---|---|
| `wils.pdf` | [Ghent University](https://biblio.ugent.be/publication/8679183/file/8679184.pdf) | `186e0b827f623e255f6eaefa0d3fbf05da79cc11b35beae80a76dbf372cbcbd9` |
| `vandaele.pdf` | [VLIZ](https://www.vliz.be/imisdocs/publications/ocrd/279057.pdf) | `4adb4bdfc4fd11d19db99eb3c4965a431c638cd31918fa62c98f9272130b26c6` |

Render locally with Poppler. The source pages and image crops stay outside the repository.

```sh
pdftoppm -singlefile -f 3 -l 3 -r 144 -png wils.pdf station
pdftoppm -singlefile -f 3 -l 3 -scale-to 1530 -png wils.pdf station-check
pdftoppm -singlefile -f 13 -l 13 -scale-to 1600 -png wils.pdf column
pdftoppm -singlefile -f 13 -l 13 -r 144 -png wils.pdf column-check
pdftoppm -singlefile -f 3 -l 3 -scale-to 1620 -png vandaele.pdf station-alternative
```

## Effect on the primary reconstruction

These comparisons use the 130-site Aysén edition before the [Magdalena review](PHASES.md#laguna-magdalena-grass-and-shrub-pits). [Reported observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/data/inputs/hudson-1991-expanded-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/data/inputs/hudson-1991-expanded-fitting.csv) · [Phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/data/inputs/hudson-1991-phases.csv)

Steered Phase Shapes gives a [bulk volume](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/eruptions/hudson-1991/README.md) of **2.773 km³** against [2.820 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e98cd32893e331e7f978a19f51e6dc63f05181fd/eruptions/hudson-1991/README.md) on the [earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-pre-aysen-reported.csv). The change is -1.6%. The 2 cm contour separates 1.866 km³ of mapped deposit from 0.907 km³ in the terminal exponential. [Aysén edition map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/eruptions/hudson-1991/results/steered-phase-shapes/deposit.png) · [Holdout scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/eruptions/hudson-1991/results/steered-phase-shapes/report.json)

The new core lies north of Cerro Hudson, outside the 2 cm loop. The mapped median at AY20 is 0.67 cm against the 1.5–2.5 cm reading envelope. The 2 cm contour encloses 123 of 130 sites and extends southeast. Only 35% of its perimeter lies inside the station hull. Fitting the tail over one doubling gives 3.17 km³. The distal holdout keeps the same stations. Measured-bed loss rises slightly while losses for distal minima and intervals fall. Coverage by quadrant improves but remains low.

Loss is the mean negative log score for each observation type. Lower is better. Parentheses give counts. Coverage averages nominal 95% coverage for measurements across folds. A dash means the design has no observations of that type.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.572 (98) | 96.0% | 1.409 (27) | — | 3.213 (5) |
| Quadrants | 3.180 (98) | 63.3% | 2.176 (27) | — | 4.068 (5) |
| Outer distance band | 1.027 (25) | 76.0% | 1.233 (5) | — | 3.295 (3) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.582 (98) | 96.0% | 1.406 (27) | — | 3.013 (4) |
| Quadrants | 3.296 (98) | 55.1% | 2.245 (27) | — | 4.886 (4) |
| Outer distance band | 1.004 (25) | 76.0% | 1.273 (5) | — | 3.332 (3) |
