# Does the control figure agree with the worksheets?

[Main audit](README.md) · [Figure, permissions and replay](../../sources/grimsvotn-2011/README.md) · [Native source image](../../sources/grimsvotn-2011/boreas-figure-4.jpg)

**Two conflicts affect interpretation.** Hekla 1947 Control has an apparent plotted median near 20 mm on the left axis, versus 10 in the archive. Grímsvötn 2011 Control 1 has a plotted median near 40 mm, versus 51 mm for all 400 entries or the 200 within the stated 5–15 m. The original records take precedence. The layer values remain unchanged. This post-inspection comparison diagnoses possible scale and selection effects. It supplies no new field measurements.

## How to check the reading

The [script](../../../benchmarks/iceland_control_boxes.py) uses the native 1,383 × 1,611 grayscale JPEG on p. 7 of Thompson et al., *Boreas*, doi [10.1111/bor.12557](https://doi.org/10.1111/bor.12557). Figure 4A shows H1947, 4B G2011 and 4C soil. We read the H1947 control box only in A and the five tephra boxes in B. The article, thesis Appendix B, earlier papers and underlying Edinburgh workbooks had already been examined. The question concerns the drawing itself.

Coordinates count from zero at the upper-left pixel centre. Every detection window is fixed in `AXES` or `BOXES`. Within each window, a horizontal line requires intensity below 121 out of 255 over at least 65% of the window width in one row. Combine contiguous rows at their mean row index. Compare the box and median lines and the ends of both whiskers. The bottom of GC2 coincides with the frame or lies below it. [The marker ledger](box-marks.csv) leaves that plot reading empty, even though its archived lower whisker can be computed.

Fit native height `y` to the printed scale in mm by ordinary linear regression. The [tick table](box-ticks.csv) gives each position and residual. The largest absolute residual is 0.457 pixel or less.

| Panel | Ticks used | Height as a function of thickness `t` |
|---|---|---|
| A | 14 ticks, 65 to 0 by 5 mm | `493.200 − 6.675385 t` |
| B | 13 ticks, 130 to 10 by 10 mm | `1096.365 − 3.38709 t` |

Panel B’s frame is near row 1091, offset from the extrapolated zero by about 5 pixels. It is omitted from that calibration. A separate visual reading of the five H1947 control marks, five GC1 marks and GC2–GC3 median lines agreed to within one pixel. The independent reader also drew attention to this zero offset and the possibility of different scales within a panel.

From the archive compute inclusive sample quartiles by linear interpolation at ranks `p(n−1)` counting from zero. Whiskers are the smallest and largest values within 1.5 interquartile ranges of the box ends. Plotting packages can differ in their conventions. The first error column below compares all visible markers on the single left scale against these statistics. A second check fits a free straight line from archive values to native heights **for each series separately**, reporting the ratio of the fitted slope to the panel slope and the pixel residual RMSE. These are in-sample descriptions, based on four or five marks per series.

| Series | Archive median | Apparent mm | Shared-scale RMSE, mm | Slope ratio | Free-scale RMSE, px |
|---|---:|---:|---:|---:|---:|
| HC, all 320 | 10 | 20.33 | 11.14 | 2.046 | 0.399 |
| C crests, 43 | 33.67 | 34.36 | 0.89 | 1.019 | 0.090 |
| C hollows, 43 | 65 | 62.40 | 2.96 | 0.953 | 0.170 |
| GC1, all 400 | 51 | 39.97 | 14.17 | 0.604 | 4.696 |
| GC1, 5–15 m | 51 | 39.97 | 12.64 | 0.658 | 5.617 |
| GC1, 15–20 m | 39 | 39.97 | 0.88 | 0.959 | 0.430 |
| GC2, all 200 | 32 | 33.47 | 1.52 | 1.003 | 0.121 |
| GC3, all 120 | 47 | 47.35 | 0.76 | 1.066 | 0.155 |

[All series, subsets and inferred scale intercepts](box-scales.csv) include both alternating samples of 100 in the 5–15 m range. The small free-scale errors for most series are compatible with differently scaled source graphs or another affine transformation. They do not identify how the figure was assembled.

## Hekla control identity

The account in the *Boreas* methods (p. 5) has 1 cm spacing along 4.8 m. Its supplementary description reproduced in Thompson’s 2022 thesis, Appendix B p. 261, gives 320 readings in May 2015 on flat moss heath at 63.62° N, 19.94° W, reused from Dugmore et al. The archived **HC** workbook has 320 values with the heading `Stable section (grassy hollow) transect 2 - 3.20m`. The thickness header has no explicit unit.

The earlier [Dugmore study](https://doi.org/10.1016/j.palaeo.2017.10.002), §§2.2, 3.1 and Table S1, helps resolve the numerical scale.

- In the text, Ha_t1 is stable with 320 readings at 15 mm intervals on 4.8 m. Ha_t2 is disturbed with 344 readings at 15 mm intervals on 5.16 m. The manuscript cites rounded means and SEs of 9.3 ± 0.2 and 9.5 ± 0.8 mm respectively.
- The archive arithmetic mean is 9.33125, sample SD 3.57582 and conventional SD divided by √320 is 0.19989. The count and summary independently point to the stable group in mm. The ordinary SE can overstate precision on a spatial sequence. The 320 readings include two zeros.
- S1 reverses the printed transect numbers, listing `t2_Undisturbed tranest` for 320 and `t1_Disturbed transect` for 344. The numbering in S1 matches HC. The stable S1 start, 63.613806° N, 19.962702° W, is over a kilometre from the coarse supplementary location. The two S1 starts are 62 m apart. A third entry, S2 `Ha 1947`, is a 75-reading slope transect in September 2015, 1.23 km from the stable start. Do not use its closer match to the coarse location to assign HC to a different survey.

The HC archive five-number box is 0, 7, 10, 12 and 17. The apparent box on the shared axis is approximately −0.12, 14.04, 20.33, 24.37 and 34.63 mm. The small negative estimate of the first mark reflects line width at zero. A per-series fit has 13.657 pixels per unit, about twice the A tick scale. This is strong reason to avoid reading a physical scale directly from that box. The count, mean and SE support a provisional millimetre interpretation of HC with unresolved spacing, exact location and metadata. The [within-sequence calculation](transect-windows.csv) assumes worksheet order only.

## Which Grímsvötn subset?

GC1 contains unambiguous 5 cm spacing from 2.5 to 1,997.5 cm. The main paper describes 100 measurements at 5–15 m from the edge of a rofabard, an erosion scarp. The supplementary description gives the full 20 m count as 400 and a selected count of 100 intended to reduce edge effects. The [literal offset subset](gc1-offset-subset.csv) has 200 values. Their mean is 52.185 mm. Even taking every other reading from this range gives shared-scale RMSE above 11 mm.

A **post hoc** check [scans every 100-reading window](gc1-window-check.csv), assuming listed offsets increase away from the relevant origin. Six of the 301 possible windows reproduce the plotted five marks to shared-scale RMSE below 1 mm. All six begin at worksheet rows 297–302, between 14.775 and 15.025 m. The two closest begin at rows 298 and 299. The last 100 measurements also fit closely. These windows overlap almost completely. No search over arbitrary discontiguous subsets was made. The published selection cannot be reconstructed uniquely.

Keep the source offsets and complete sequence intact. Ask for original plot scripts, indexed controls, transect direction and raw section logs before comparing absolute thicknesses from these drawings. No visual subset replaces either a measurement or the stated selection.
