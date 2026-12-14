# How the 37 T1 values were read

[Audit](README.md) · [Component ledger](T1.csv) · [Appendix A transcription](../../sources/aniakchak-1931-t1/sections.csv) · [Figure marks](../../sources/aniakchak-1931-t1/marks.csv) · [Map checks](POSITION.md) · [Recover the original pages](../../sources/aniakchak-1931-t1/README.md)

The controlling distinction is between a **local field range** and an **incomplete unit**. Nicholson (2003, p. 25) reports the thickness of a unit truncated by erosion as a minimum. [Fig. 10](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=40) gives a single number with plain type for a complete section and underlining for an incomplete section. A site symbol with no number indicates that the author did not find T1 there. That symbol alone supplies no numerical detection limit.

## Original positions and visual evidence

The redrawings show the field IDs, centres of marks in native page pixels and relevant numerical readings. The thin grey quadrilateral follows the map frame. Small blue-grey dots identify the Main Crater rim. Figures A2a and A2b are parts of printed Fig. A-2. Their scales differ. N abbreviates NA02- in the plots. Follow the PDF page numbers in the second column to inspect the original geography and symbols.

| Replotted data | Original PDF | Count and interpretation |
| --- | --- | --- |
| [Fig. 10](figures/figure-10.svg) | [p. 40](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=40) | 37 positive labels, 12 blank assignments. |
| [Fig. 11](figures/figure-11.svg) | [p. 41](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=41) | 44 near-vent T2 labels. The caption makes all but 38 minima. |
| [Fig. 12](figures/figure-12.svg) | [p. 42](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=42) | Five outlying readings and one unidentified spot. The central group is a reduced repeat of positions from Fig. 11. |
| [Fig. A-1](figures/figure-A1.svg) | [p. 116](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=116) | 19 regional identities. |
| [Fig. A-2](figures/figure-A2.svg) | [p. 117](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=117) | 44 caldera identities at 43 symbols. NA02-10A and B share one. |
| [Inset A](figures/figure-A2a.svg) and [inset B](figures/figure-A2b.svg) | [p. 117](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=117) | 19 around Main Crater and 11 at southern vents. |

The [plate inventory](../../sources/aniakchak-1931-t1/native-plates.csv) identifies each original unscaled JPEG stream by object, dimensions and SHA-256. Marks are read with x increasing right and y down from the upper left. The local overlay generator makes a full marked image and an HTML index linking each station to the original neighbourhood and an adjacent ringed copy. The ring centres on the picked position. Several sites on a symbol or under a rim dash require the log and the second map for identification. Splitting a merged symbol into separate IDs is a bookkeeping decision. The separation shown at that pixel scale cannot be interpreted as a measured ground distance.

## What the readers could distinguish

Two [first passes](../../sources/aniakchak-1931-t1/first-passes.csv) read the labels separately on a page rendered 2,350 pixels high. The independent pass did not receive the first set of values or station assignments. The `resolved_site` column records the subsequent join. Each pass has 37 numerical readings and the same six underlines. Neither initial pass is a complete inventory of the bare marks. The reader flags on the 48 and 40.9, the 164 near the rim and the possible line under 7.5 are retained.

A second check used the [original pixel strips](figures/underline-check.csv) after the decisions were fixed. The table below refers to the maximum grey value 127 on an eight-bit scale. In each hand-picked rectangle find the longest continuous run of pixels at or below that threshold on one row. Use the first such row. At each x in the rectangle, count the contiguous dark pixels crossing that row within a common 25-pixel vertical band, including zero if clear. The median of these counts measures the height of the stroke. A separate column in the CSV gives the median count of all dark pixels inside the original rectangle.

| Site | Figure value (cm) | Longest run (px) | Median crossing height (px) | Reading |
| --- | ---: | ---: | ---: | --- |
| 46 | 6.5 | 68 | 5 | Underlined |
| 47 | 5.5 | 70 | 4 | Underlined |
| 52 | 1 | 23 | 4 | Underlined |
| 53 | 1 | 28 | 5 | Underlined |
| 62 | 1 | 29 | 5 | Underlined |
| 66 | 1 | 24 | 4 | Underlined |
| 43 | 48 | 39 | 10 | Caldera rim dash |
| 42 | 40.9 | 43 | 10 | Caldera rim dash |
| 41 | 17 | 40 | 10 | Caldera rim dash |
| 60 | 7.5 | 24 | 6 | Tops of the two 7s in 7.7 below |
| 14 | 5.5 | 0 | 0 | Plain |
| AC-04 | 1 | 4 | 0 | Plain |

Across thresholds 95, 127 and 159 the six underlines span 2.5–6 pixels in median height. The three neighbouring dashes span 9–10. The latter continue along the curved rim beyond the digits. The short strokes at 60 are disconnected and do not run under the whole label. This check describes visible ink. The windows were chosen after inspection and do not form an independent statistical classifier. Both the source convention and the readers matter.

Additional joins involved repeated values. At 45 the dot touches the caldera dash within the 150 cm contour. The 164 label matches Appendix A pp. 137–139 and the explicit maximum on p. 42. The two 3 cm values near 11 and 12 touch. Appendix A pp. 109–110 and the two station labels on A-2 justify two observations, 92 m apart. Sites 7 and 8 both give 15 cm and have separate logs and positions. The southwest 5.5 belongs at 14. A blank dot immediately west is 15. Matching the printed numbers alone is insufficient to identify these sites.

## Recovering the endpoints

Appendix A p. 101 sets centimetres as the default. Convert explicitly stated millimetres once. Sum top-level, disjoint layers in the same unit. Internal descriptions such as the 8 and 32 cm parts of the 40 cm at site 42 do not add new beds. The overlying B of 0.9 cm there brings T1 to 40.9 cm. Site 45's 9 and 155 cm subdivisions similarly explain the printed 164. At AC-01 two descriptions of the upper and lower 20 cm do not exhaust the 86 cm bed.

| Site | Appendix components (cm unless marked) | Map (cm) | Accepted interval (cm) |
| --- | --- | ---: | --- |
| 10 | 8–10 | 9 | 8–10 |
| 16 | 15 + 4–8 | 21 | 19–23 |
| 30 | 3.5–4 | 3.8 | 3.5–4 |
| 31 | 3.5 + 11–12 | 15 | 14.5–15.5 |
| 39 | 1.2 + 1.5–2 | 3 | 2.7–3.2 |
| 61 | 1.5–1.7 | 1.6 | 1.5–1.7 |
| AC-05 | 1–2 mm | 0.2 | 0.1–0.2 |

These ranges describe observed variation. They are used as intervals in the observation model, without assuming a uniform distribution or adding precision to the endpoints. The trial using the single map statistics measures the consequence of that choice. AC-03's 3 mm becomes 0.3 cm. At 8 the author describes about 15 cm, with 15 printed on the map. Use that value once and retain the qualifier.

The status of 62 is different. Its A is **0–2 cm** on a clay-rich soil surface (p. 147). The 1 cm on Fig. 10 lies within the range and is **underlined**. The range describes the observed layer. Its upper end cannot cap an originally thicker unit, and its lower end cannot be changed to a positive log-scale endpoint. Preserve the zero in [T1.csv](T1.csv) and [localities.csv](localities.csv). Use the author's mapped 1 cm as a reported minimum for the section summary and test omission. The fitting policy's numerical 1 cm does not establish either an original depth or a universal local minimum.

## The site 15 contradiction

The stratigraphic evidence for excluding this site is specific. The log (p. 112) places the stratified 10–12 cm A in T2 over pumice-rich soil. The summed interval for T2 is 33–35.5 cm, consistent with 34.3 on Fig. 11. Leaving A out gives 23–23.5 cm. The corresponding site on Fig. 10 has no T1 number.

The counterevidence is a labelled **64.3 mm** in [Fig. 16](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=49), explicitly the basal T1 lithic map. [Table 2](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=32) row 8 identifies site 15 layer A. The shaded 113 mm maximum was excluded. The remaining four long axes 82, 61, 65 and 49 mm average 64.25 mm, printed as 64.3. That is a clast-length statistic. It explains the symbol but supplies no bed depth.

The [arithmetic check](figures/lithics.csv) compares all 38 Table 2 rows. The [two isopleth panels](figures/lithic-map.csv) have 16 common station positions. The check uses [separate graticules](figures/lithic-ticks.csv), matching 13 numerical labels on Fig. 16 and ten on [Fig. 17](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=50) to specific Table 2 rows. Each of the 32 marks is closest to its assigned register position. The dot at 15 is 14.6 m from the field coordinate on Fig. 16 and 14.2 m away on Fig. 17, where it has no value. The pair rules against a simple confusion of the 64.3 with the nearby marked site 14. Only 15 conflicts with the T1 station list. The figures use the same campaign and their contents do not count as independent field data. The printed short dimensions at AC-01 Q-I and 41-BB A exceed a long dimension in one pair each. Neither pair determines a T1 map value.

This additional review followed registration. It supports keeping the original conflict and running the already declared 10–12 cm alternative. A field notebook linking the 15A sample explicitly to a revised phase could change the decision. No other layer at 15 is reassigned.

## Remaining limits

* Plain numbers at 39 and 44 coexist with an undescribed or unreported base. Use them as the author's complete estimates, with joint omission prescribed.
* Site 66 and AC-02 to AC-05 have a basal ash layer with less distinctive lithology than the coarse pumice at the thicker sections. The logs and Fig. 10 support inclusion. The omission test also removes most southwestern coverage.
* Site 79 records 15 + 32 cm but explicitly questions T1. Outwash and an older pumice are plausible. Keep the 47 cm as a disputed archival observation. Site 41-BB has 29 cm undivided in the log and is assigned to T2 by Fig. 11.
* Site 3 lacks documented pre-eruption ground. At 23 and 25 the underlying lavas postdate T1. Sites 24 and 27 occupy later explosion rims. Exhumation, emplacement on a younger surface and true non-deposition have different meanings. The adjacent blank markers cannot set zero thickness through the opening event.
