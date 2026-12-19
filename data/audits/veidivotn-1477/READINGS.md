# Does the section table agree with the map?

**Keep the 36 named records. Use 35 in the quantitative survey.** The log for section 6 is internally ambiguous. Seven other table values disagree with candidate labels on the article map. The [source comparison](figure-check.csv) links every row, including the one with no clear dot. Only Table S.1 supplies station measurements and positions from this campaign. No pixel measurement enters the model.

[Sources and licence](../../sources/veidivotn-1477/README.md) · [Fig. 1](https://link.springer.com/article/10.1007/s00445-026-01966-w/figures/1) · [Photographs in Fig. 3](https://link.springer.com/article/10.1007/s00445-026-01966-w/figures/3) · [Case audit](README.md)

## First reading, 18 December 2026 UTC

The independent assignment asked for explicit whole-fall thicknesses in cm, especially in proximal sections, with competing readings and a check of units, scope and qualifiers. It named no candidate values. One fresh reader received the [guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md), the four public Payet–Clerc et al. sources below and no other study material. No prior answer, communication, network access, fitting or comparison before return. The reader had seven minutes, one CPU and 50 MB of separate scratch space. Stop on a hash mismatch or ambiguous scope. Require exact agreement for transcription and unit conversion, no photo scaling or contour inference. A point needs an explicit thickness and no evidence of incompleteness.

| Input | SHA-256 of reading copy |
|---|---|
| Supplement | `7265051914286900fdacdaabd994068ba31662df7fe0c94b4793d6c89d4a35be` |
| Article HTML | `d90b78d59a23a9ea80410aa9a6b65f3f99d4eb469ff0087b0213ccbb9bf3cb96` |
| [Fig. 1 PNG](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-01966-w/MediaObjects/445_2026_1966_Fig1_HTML.png) | `5e312bdc6ffa77fd14dc2bbdac3fa447308c939211f27ad20c0aa5fb71e555cd` |
| [Fig. 3 JPEG](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-026-01966-w/MediaObjects/445_2026_1966_Fig3_HTML.jpg) | `b30c558bb6cff17a77e27fda6987db0853246d261bb27b8a45cfc94e90fdd042` |

The first answer is preserved here in condensed form with the [label matches](figure-check.csv). Local originals of the plan, answer and tabulation have hashes `8b6269a29b91b2f6b1ccfcbf760139d81c5a9d92c2d298d224cba86e4675ce56`, `ab81e1d012e56adc13997575981064f26ba0251ef8cd536f9f941d2566bf3c6f` and `b398d6ec72dc14a3bdbbf029b7432bacbee5b6b86dea1d66e36cf20706cb7462`. The figures, publisher supplement and scratch files are retrievable separately. The HTML can change.

* **Section 5.** At 64.11° N, 18.70° W the table and map give 550 cm. Fig. 3A separates reworked material at the contacts. The highest sampled interval in Fig. 4, 480–500 cm, measures a sample position. It does not replace the total.
* **Section 6.** The first XML table, row 7, fifth cell contains a single greater-than sign followed by 2.5 beneath a cm header. No metre suffix or alternate revision. A candidate map label of 230 could satisfy >2.5 cm but conflicts with >250 cm. Fig. 3B shows a deep stratified bed, a shovel, the upper reworked ash and reworked Vatnaöldur below. No stated full depth there. Neither an inferred unit conversion nor the unkeyed 230 establishes the intended minimum. Preserve the occurrence and test both unit readings.
* **Sections 32–36.** The last comment in S.1 is a vertically merged cell covering all five. The missing top and suspected wind erosion support minima of >192, >46, >56, >55 and >17.50 cm. Corresponding map candidates 230, 46, 56, 91 and 24 carry no visible qualifier. The equal labels at 33 and 34 cannot establish complete thickness. Keep each minimum once.
* **Remaining sections.** Ten scalar readings and six ranges match. For 2, 3, 7, 23 and 24 the values overlap, at just one endpoint for 2. At 8, 10, 12, 26, 29, 30 and 31 the readings are disjoint. At 8, for example, 1.7 cm in S.1 contrasts with a candidate 7. Section 15 has no distinct dot near the expected position or histogram in S.3. Its 241 km is missing from S.4. The fieldwork text reports 35 sampled sections including six proximal and 27 distal, while S.1 lists seven proximal, one medial and 28 distal. Dropping 15 cannot reconcile the proximal count.
* **Supplementary Fig. S.1.** The map combines three surveys. Some southern point labels could be in mm. A global conversion still fails to reconcile section 2. Neither the map nor the grain-size and density tables supplies a second independent set of whole-bed measurements.

The reader assigned candidate dots by hand and checked positions on the 1,200 × 1,544 Fig. 1 raster, pixels from top left. In each panel regress dot x and y on a constant, latitude and longitude of the other matched sections, withholding the target. Record nearest and second-nearest Euclidean distances. All 35 candidate matches remained nearest. Withhold the seven proximal dots together and the same pairing survives, with residuals 1.5–8.9 pixels. This procedure challenges the proposed association only. It does not establish a coordinate reference system, calibrate thickness or resolve the missing dot.

## Reconciliation after return

My separate XML extraction and the first reading agreed on all 180 outcrop IDs, coordinates, distances and values. The station geometry supports the candidate matches but the keyed table has clearer provenance than the anonymous labels. Retain the seven table readings and section 15 with explicit [omission comparisons](sensitivity.csv). Retain 6 as an unresolved occurrence. A separate reviewer, informed of the proposed count and issues but unexposed to fits, found the [source and archive corrections](CORRECTIONS.md). Both readings rely on the same publications.

Reopen with the original unit logs, a section register marking sampled versus measured sites, the GIS point attributes and their units, or an erratum. There is no evidence that the single distal layer at a site preserves the full stratigraphic sequence visible at section 5.
