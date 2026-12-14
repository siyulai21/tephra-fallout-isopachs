# Reconciling Watt’s 227 Argentine survey points

[Map index and reading sheets](index.md) · [Numbered point diagram](numbered.svg) · [Crosswalk](crosswalk.csv) · [Two unpaired symbols](unpaired.csv) · [Survey](../README.md)

[Watt (2010)](https://doi.org/10.5287/ora-qzmygz1yg), §5.2, reports 227 sites sampled between 30 May and 11 June 2008. [Appendix G](../../../sources/chaiten-2008/Watt-G.csv) has only 196 numbered entries. The actual data symbols in Fig. 5.3, p. 167, confirm the **227** count. They allow us to reconcile the difference in coverage without inventing additional numerical readings.

| Source of site identification | Fig. 5.3 marks | Thickness source | Retained |
|---|---:|---|---:|
| Appendix G | 196 | Original mm register | 196 |
| Further numbered Martin stations | 4 | Original supplementary mm register | 4 |
| No surviving secure field key, labelled in Alfano Fig. 5a | 7 | Label at a matched diamond, in cm | 7 |
| No key or numerical assignment | 20 | Occurrence implied by a sampling marker only | 0 |
| Total | 227 | | 207 |

This is a post-reconstruction check. It supplies **no additional observations** and changes no signed values. The point inventory is independent of all contour levels. The register, figure and later map are related reports of the same fieldwork. Their spatial agreement tests linkage, not deposit-model performance.

## What the figure itself shows

The printed key identifies filled diamonds as data points. The 228 [vector paths](paths.csv) have one common shape, about 0.287 pt wide before a 1.239 pt stroke. The first (path 166) is the illustration beside “Data point”. Paths 167–393 lie on the survey map. There are no station labels or individual thicknesses attached to the marks. Preserve the path numbers to distinguish two very close marks from one symbol. Numerical labels on contours and the mass-loading inset are not site readings.

Read the native unrotated page 78 of the DPhil, x right and y down in PDF points. The graticule has equally spaced longitude ticks but latitude intervals narrow southward. As a low-parameter calibration use `x = a × longitude + c` and `y = b × sin(latitude) + d`, converting latitude to radians. Start at approximately (136.5, 195) for −72°, −40° and infer the scales from graticule spacing. This describes the sheet without presuming a particular named projection.

Assign the 201 distinct numbered stations from Watt and [Martin](../../../sources/chaiten-2008/Martin-S1-S2.csv) to the 227 centres by minimum total page distance with a 1.2 pt cap. Discard pairs at that cap. Refit each axis on the assigned paths except multiples of four and repeat until assignments stop changing. No station names are printed beside the points. The holdout gauges positional consistency conditional on the assignments. It cannot exclude an erroneous field code. The [fitted coefficients and residuals](registration.json) transform from degrees to page points. Reverse the linear terms and use the inverse sine for latitude.

| Alignment | Number | Median residual | Maximum residual |
|---|---:|---:|---:|
| Training | 151 | 0.055 pt / 102 m | 0.116 pt / 216 m |
| Withheld from calibration | 49 | 0.053 pt / 98 m | 0.116 pt / 217 m |
| Later diamonds matched one to one | 227 | 0.118 pt / 220 m | 0.443 pt / 788 m |

For example, W53-292 at (162.38725, 335.23422) inverts to −71.3946792°, −42.2010554°. Watt 06-14 gives −71.3954°, −42.2005°, about 86 m away. Use the latter. A 1.5 pt footprint can span several kilometres. Deep overlap in the drawn symbols limits the confidence of any inference from visual separation. In particular W53-259 and W53-260 are separate paths about 0.20 pt apart. Both correspond to 17.5 mm entries, W-05-06 and W-05-07. The later-map matching uses all diamonds at once. Taking the nearest one separately for every mark would reuse A5b-259.

## What the additional map resolves

Project the 229 [Alfano Fig. 5a–b diamonds](../alfano-5-sites.csv) onto Watt's sheet with the same coefficients, then minimize total Euclidean page distance under a one-to-one assignment. All 227 Watt marks find a match. The 200 with a direct numbered key reproduce the original station assignments, including four Martin entries missing from Appendix G (30-05, 31-17, 02-09 and 05-05). Their existing field readings remain authoritative. The five unused or weak links of greatest practical interest are these.

* The remaining new numbered Martin entry 07-02 has its nearest path at W53-175, 0.067 pt away. Watt 30-11 is closer (0.038 pt), and the path lies between 30-10 and 30-12 in native drawing order. Martin's ephemeral lake measures 50 × 40 m, its 2 mm differs from Watt's 4 mm and the reported centres are 86 m apart. The map cannot confirm an independent visit or exclude resampling nearby. Keep both register readings, with omission of 07-02 in the short-baseline comparison.
* A5a-098 and A5a-099 have separate vector centres 1.153 pt apart on the later map and two local values of 0.01 and 0.02 cm. The earlier W53-292 is closer to A5a-099 than to A5a-098. Path order and Watt 06-14's 0.2 mm also favour A5a-099. A5a-098 has no separate earlier symbol. It remains a provisional later-map observation tested in the unmatched-diamond omission. [Reading sheet](../visual-check/cards/A5a-12.svg)
* A5a-216, near Bariloche, has neither a direct key nor a secure label. The nearest earlier survey point is over 26 pt away on Watt's page. Do not infer thickness from regional descriptions of ash in that city.
* The black label 1.0 at A5b-268 differs from the 1.55 cm obtained from 05-02 in Appendix G, p. 354. Preserve the direct reading. [Reading sheet](../visual-check/cards/A5b-03.svg)
* A5a-153 has a nearby 0.1 where both Martin and Watt 05-26 give 0.08 cm. A coarser rounded label is possible. Retain the original 0.8 mm. [Reading sheet](../visual-check/cards/A5a-20.svg)

Among the 184 keyed marks with later labels, 164 agree exactly after unit conversion and another 18 agree after decimal half-up rounding to 0.01 cm. Every one of the ten 0.05 mm readings is unlabelled on the later sheet, compared with just six of the other 190. Several later label associations used register values, so the comparison checks consistency, with possible selection bias. The half-step appears to have been handled differently in the map. The six other omissions range from 0.1 to 7.5 mm, so a missing label cannot establish a small upper limit. Thin-end loss, crowded type and later editorial choices may all contribute. The ten inferred ceilings rely on Watt’s field protocol. This comparison supplies corroboration, with no independent identification of the recovery surface.

Drawing order suggests possible lookup keys for 17 of the 27 unmatched sites. Where two same-day numbered entries bracket a run and the differences in path and field numbers agree, `sequence_hypothesis_only` fills the intervening numbers for archival searches. Some sequences may contain skipped codes or reordered marks. Keep these hints separate from observed station IDs and the published field register. Within-day order alone proves neither identity nor a thickness.

## Reproduce the audit

The [script](../../../../benchmarks/andes_chaiten_watt.py) compares the preserved path coordinates, mapped evidence and diagrams. [SHA-256 inventory](SHA256SUMS) covers every generated file. To verify against an authorised copy of the [source PDF](../../../sources/chaiten-2008/originals.csv), pass the DPhil to PyMuPDF 1.26.6. The optional private working directory receives a numbered page and 228 pairs of unaltered and marked crops at 14 pixels per point over ±19 horizontal and ±14 vertical points. Keep the source artwork outside this repository. The published diagram and reading cards are original plots of the factual point inventory.

```sh
python -m benchmarks.andes_chaiten_watt --verify
"$PDF_PYTHON" benchmarks/andes_chaiten_watt.py --original "$ORIGINALS/Watt-2010.pdf" --cards "$(mktemp -d)" --verify
```
