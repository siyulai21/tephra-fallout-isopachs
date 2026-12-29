# Okmok II candidates on Unalaska Island

29 December 2026 UTC · [Workbook rows and offsets](unalaska.csv) · [Source register](../../sources/unalaska-holocene/README.md) · [Section estimates](../../../eruptions/okmok-ii/README.md)

## Evidence and scope

[Larsen et al., DGGS RDF 2026-12](https://doi.org/10.14509/32059), p. 1, report a 1–2 cm Okmok II drape near Dutch Harbor and the City of Unalaska. This regional statement has no station. The release also provides discrete, laterally separated observations from 77.85 to 123.53 km from the caldera proxy. The nearest point on the [Burgisser maps](README.md#station-maps) is OK-B13, 31.9–84.7 km from the new sites. The transect extends the positive observations across the island. The fall direction alone cannot identify any bed.

Replayed the registered archive using `python -S -m benchmarks.unalaska_holocene_sources --archive PATH`. Searched all 2,344 Layers including comments for Okmok, OK2 and Roman numeral variants, and checked Samples separately. Of 24 hits in Layers, 11 have both a discrete thickness and a plausible eruption assignment after checking adjacent strata. The eruption ties remain **provisional**. No new site independently identifies A1–C3, and `Base590` through `Top591` preserve order only within their respective sections. The seven other observations are undivided. No total re-enters as a phase.

Use original spreadsheet row numbers including the header. Carry each station ID down its log and join the full specimen ID to Samples ignoring case and hyphens, never just a suffix or a glass composition. See the [identity audit](../unalaska-holocene/identities/README.md). Use NAD83 Stations positions at field precision. With the [Driftwood registration](../makushin-valley/README.md#locality-reconciliation) on Fig. 2, p. 3, eight positions are within 2.3 px of a red symbol centroid. At 575 the nearest is 15.96 px away. Retain the field fix and flag the map mismatch. Overprinting limits individual checks. The two peat cirque logs lie about 110 m apart and remain together in the survey splits. Within each of 590 and 591 both layers use one GPS position with zero offset.

## Section decisions

| Layers | Observation and local total, cm | Evidence for the boundaries |
|---|---|---|
| 1429 | 504M, ≥1 | Sand tephra over peat. Muddy sandy peat above could include a further fraction. |
| 1499 | 506I, 1–6 | The layer between soils is usually 1 and reaches 6 in a pod. Preserve the lateral range. Possible local enrichment. |
| 1674 | 001E, 0.5 | Grey ash between clay and soil, below the younger Akutan marker. Tentative in the field. JV155 is an alias. |
| 1743 | 003B, ≥2 | Logger cites a glass match. Use only the fine sand. The pinching coarse bed below has no secure tie. |
| 2013 | 570A, 0.5 | Salt-and-pepper ash between soils. The field team reports a reasonable glass match. |
| 2098 | 575F, 1 | Tan pumice and dark scoria between soils. Check against vegetation at 2080 because the logging direction flag conflicts with the sequence. |
| 2206 | 582A, ≥4 | Five bands sampled in bulk. The field log gives 4–5 and the specimen description gives 6. Retain 4–6 for the bed. Reworked cover leaves the section open. No addition for individual bands. |
| 2310 + 2309 | 590A and B, 1–2 + 5–6 = 6–8 | Fine tan and black couplet, then scoria-bearing coarse ash with basal lapilli. Planar base over older disturbed sediment, soil above. |
| 2317 + 2316 | 591B and C, 1 + 10 = 11 | Fine tan ash over peat then upward-fining fall below soil. Exclude the separate 10 cm at 2314. Both specimens have tentative field assignments. |

The complete classifications describe the preserved unit at each section. No correction for compaction, pod concentration or missing material is applied. At 1499 and 1674 the broad Makushin field in Samples conflicts with the more specific layer identification. Both disappear in the restricted test below.

## Glass check and unresolved alternatives

[McConnell et al. (2020), Fig. 3](https://doi.org/10.1073/pnas.2002722117) compares andesitic fall and current glass with Greenland shards. This comparison does not span every composition in the eruption. For a descriptive check retain spots with Original Total >90 and normalize each oxide to 100 using that total. Across spots with matching specimen IDs, median SiO₂ / (Na₂O + K₂O) in wt% are 59.0 / 5.1 for 504M (28 spots), 60.4 / 6.0 for 003B (55), 59.8 / 5.5 for 575F (22) and 59.7 / 5.6 for 590B (13). These overlap or approach the published comparison. The nearby Akutan marker 001C also gives 59.4 / 5.6. None of those medians diagnoses Okmok.

The weaker matches deserve particular attention. 003B includes several populations. 570A gives 61.9 / 5.8 (six spots), and the bulk sample 582A gives 63.0 / 6.3 (nine). The 26 spots for 591B give 66.6 / 7.4 overall. Only its small group 4 (three analyses, median SiO₂ 60.5) comes close in silica. No matching glass series establishes the overlying 591C. The field team's provisional identification of the two successive layers at both southern stations is the basis for including 591 provisionally. Recheck the full stratigraphic compositional range, particularly silicic basal fallout, and individual bands at 582 before relying on the eastern volume. The [EarthChem record](https://doi.org/10.26022/IEDA/112955) supplied metadata only in this search. No proximal reference series was reconstructed from plotted points.

**Other hits.** 26 contains mixed sediment. 1191 has organic material and clay laminae with uncertain identity. 1896 and 1898 are possible ashes separated by peat. 1965 has a tentative 2 cm bed with silicic glass (AT-6185). 1971 refers to Okmok I and 1991 is conjectural. 2028 and 2144 describe mixed or reworked soil. At 2063 the three spots of AT-6207 are silica rich, and 2064 disagrees internally on mm versus cm. 2162 grades into mixed sediment and AT-6242 is silicic. 2183 and 2188 are alternative ties across a soil, the latter also carries another marker name. The cited 557C could not be matched in either Samples or EPMA. These cases lack enough independent support to choose a thickness. Samples 517 and 522 concern historic fallout, and the carbon sample 518 supplies no ash depth. Search paths included the DGGS workbooks, Europe PMC, DataCite and the earlier marine and lake [archive screen](README.md#other-records-and-search-limits). OpenAlex limited access.

## Sensitivity

Use the registered primary SPS options and rerun whole and joint fits on the indicated subsets. Volumes in km³ are descriptive. Removing sites also changes support.

| Included evidence | Whole | Joint |
|---|---:|---:|
| Earlier 34-site survey | 0.499 | 0.874 |
| All 43 survey constraints | 1.035 | 2.053 |
| Add only 590 and 591 to the earlier survey | 1.105 | 0.935 |
| Add only 504, 003, 575 and 590 | 0.894 | 0.915 |
| Omit both peat cirque profiles 504 and 003 (exploratory) | 0.997 | 1.960 |
| Omit 590 | 1.015 | 2.732 |
| Omit 591 | 0.984 | 2.035 |
| Omit 575 | 1.153 | 2.366 |
| Omit 582 | 0.916 | 1.895 |
| Use only the typical 1 cm at 506 | 0.978 | 1.931 |
| Treat all added sections as partial | 1.188 | 0.942 |

The joint map still resolves B1, B2 and C1–C3. Unassigned fallout now carries both sparse A beds and other unresolved material. Its 1.783 km³ cannot be interpreted as a measured A volume. At OK-A15 the two <2 cm observations constrain A1+A2 to at most 4 cm locally. Neither the partial section total nor the unassigned field inherits that ceiling. With all additions the single field gives only 3.24 and 3.51 cm at 590 and 591 and 1.39 cm at 582. Measured block mean absolute log error rises from 1.219 (three) to 1.390 (seven), distal from 1.845 (one) to 1.947 (four). Both the sample composition and the number of tests changed. The small holdouts and unstable joint volume warrant caution.
