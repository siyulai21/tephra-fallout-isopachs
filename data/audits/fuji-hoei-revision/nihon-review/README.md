# How thick was the opening pumice at the two reference sections?

**3.5 cm at Fuji Speedway and 17 cm at Dainichido.** These are the A beds in [Miyaji, Kanamaru, Kan’no, Yatabe and Mannen, March 2011](https://nihon-u.repo.nii.ac.jp/records/2003942), Table 2, p. 232. This open [Nihon University paper](https://nihon-u.repo.nii.ac.jp/record/2003942/files/046_P219.pdf) precedes the [international publication](https://doi.org/10.1016/j.jvolgeores.2011.06.013). It gives the original thickness in centimetres, including the half-centimetre missing from the SPEED KML numeral of 4. Both measured plot scales in [Magill et al. (2015)](../magill-review/README.md) support 3.5 at SPEED and 17 at DND. The same survey underlies these reports.

The [four coordinates](stations.csv) in the Nihon paper each match exactly one KML location to all five printed decimal places. The other two, Ichikizuka and Midono, illustrate stratigraphy. Preserve one locality per section.

[Source metadata and coordinates](../../../sources/fuji-hoei-revision/nihon-2011/panels.json) · [Interval readings](../../../sources/fuji-hoei-revision/nihon-2011/rows.csv) · [Size plot readings](../../../sources/fuji-hoei-revision/nihon-2011/fig5-marks.csv) · [Hashes and checks](provenance.json)

## What belongs to A

Section 3 on p. 221 explicitly equates A with the basal white Ho-Ia pumice of [Miyaji (1984)](../miyaji-review/README.md), B with Ho-Ib. There is a consequential difference in description. The older p. 19 describes the contact as clear (明瞭). The 2011 paper says the contact is indistinct (不鮮明) with continuous gradation. The common unit names therefore cannot establish identical measurement conventions everywhere. In proximal areas within 4 km, blocks at least 30 cm across can penetrate the underlying soil. Figure 2 on p. 222 assigns A about 10:00–11:30 on 16 December, B about 11:30–15:30. Figure 1 is a **whole-sequence** isopach map. Its contour values cannot supply opening-phase data. The ties among A, B and the older stratigraphy matter particularly at [Makuiwa](../makuiwa/README.md).

White pumice alone is insufficient. The paper also reports likely A-derived fragments in younger units. At Midono, Figure 4 shows erosion at the J/K contact. Section 3 describes local incision of roughly 10–20 cm and thicker infill. The text also warns of removal of much of Q by erosion at the mountain foot. An intact A does not establish an intact top of the entire eruption.

## A check using vertical order and median grain size

The [79 rows](depth-check.csv) run from the top down in each column. They preserve the thickness alongside the Friedman median in phi. An asterisk refers to missing analyses. All seven starred layers have numerical thicknesses, totalling 4.5 cm at DND and 3 cm at SPEED. Two readers independently agreed on every thickness and phase after the second had seen preliminary totals and the key A and SPEED C/D results.

The prose on p. 230 says that 46 DND and 30 SPEED fall units underwent grain-size analysis. Table 2 contains 48 and 31 thickness intervals, of which **43 and 29** have median sizes. Figure 5 on p. 231 resolves the discrepancy as far as the plotted data permit. It contains the latter counts. Whether the authors measured other samples remains unclear.

Pair the plotted dots from top to bottom with the non-starred rows only. At each site, fit x as an affine function of median phi and y as an affine function of midpoint depth in the full stack. The largest absolute departures across both sites are 1.10 px horizontally and 1.34 px vertically. This checks that the figure uses the tabulated intervals, including the series containing unanalysed beds. The free scales absorb plotting offsets. For instance the right-hand SPEED dot positions lie about 3–13 pixels to the right of predictions from the printed axis. The plot supports the table order and relative positions. It cannot serve as an independent field measurement or justify an extra decimal place.

## Where the records diverge

The [comparison](units.csv) sums the explicit interval thicknesses per phase, group and section. A blank means no identified row. The figure readings are approximate centre-to-centre separations on the two independent rulers of Figure 3. Several later contacts are thick or obscured, so only selected unambiguous or explicitly qualified ties have been measured. Printed digits in the derived graphic columns allow recalculation. Field precision is lower.

| Section | Table 2, cm | Other evidence | Interpretation |
|---|---|---|---|
| DND | A 17, B 18, C 53, D 10 | Figure 3 gives about 17, 18, 53 and 9. Both later surveys agree with the table. | The basal sequence and the numerical unit conversion are well supported. |
| DND | N 72 and O 45 | Figure 3 gives about 61 and 57. Figure 5 places the N/O line about 149 cm below the top, versus 135 from the table. Rows 17–18, N units of 4 and 6 cm, plot on the O side. | Moving those two rows into O would give 62 and 55, matching the Magill plot. Preserve the printed assignment and the conflict. |
| DND | P 38 and Q 52 | Figure 3 and KML support 38 and 52. Magill gives approximately 31 and 59. | A 7 cm transfer across the common contact would explain the later pair. No transfer is needed to use the combined 90 cm. |
| DND | Total 502, including J 30 | Figure 3 about 504. Magill HS 502.88 ± 0.38 from graphics alone. K in Magill is about 24 versus 23.5 in the table. | A small but real disagreement between printed totals. The section remains useful for a preserved-deposit reconstruction. |
| SPEED | A 3.5, B 1 and C 12.5 | Figure 3 gives about 3.8, 0.9 and 13. C comprises 9 and 3.5. The D ties converge to one point. The KML leaves D blank. | No separate D thickness is tabulated. Magill has about 19 cm of C and 2 of D here. |
| SPEED | Total 118, including J 9 | Figure 3 about 122. Magill HS 111.16 ± 0.38. Its component sum omits E–G, and H and I are smaller than the table's 18 and 6. | Keep 118 for the tabulated preserved section. Reconsider it for estimates of the complete fall. Do not infer missing units by subtraction. |

At SPEED, the upper P/Q tie intersects the **top** of a thick black stripe. Using the stroke centre yields about 9.9 and 3.5 cm. The upper edge instead yields about 10.8 and 2.6. This graphic ambiguity is separate from the tabulated 10.5 and 2.5. No chart value overrides those numbers.

## Verification

Run `python -m benchmarks.pacific_hoei_nihon --verify` and `python -m pytest -q tests/test_pacific_hoei_sections.py`. The [reader](../../../../benchmarks/pacific_hoei_nihon.py) hashes the primary transcription, paper metadata, original KML and measured-axis records, checks coordinate uniqueness, fits the two axes per section and verifies section order. To inspect the native charts separately, use `python -m benchmarks.pacific_hoei_visual --ni11 /path/to/046_P219.pdf --out /tmp/hoei-ni11` with Poppler `pdfimages`. The [image check](../../../../benchmarks/pacific_hoei_visual.py) authenticates the article and raster rows, verifies the selected ruler and contact centroids and recovers the grain marks. It flags overlapping G/F symbols for manual checks and ignores a spurious saddle between the two K marks. Check the printed text and Table 2 against the local images. The article and derivative images are excluded from this release.
