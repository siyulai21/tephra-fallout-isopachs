# Searching the BOOM compilation for Andean field records

**A laboratory analysis is a poor proxy for a field observation count.** We screened the published source list and a pinned public CSV from [BOOM](https://doi.org/10.1016/j.quascirev.2023.108254) for site evidence in the southern Andes. The 16,767 records yield just **174 distinct reported coordinate pairs within named event keys** after removing explicitly flagged location proxies. Those 174 still include geographic errors, repeated fieldwork, reworked layers and unverified event identities.

[Event counts](events.csv) · [Selected source leads](references.csv) · [Full accounting](overview.json) · [Article witnesses](witnesses.csv) · [Mocho cross-check](mocho.json)

## What was counted

The examined [GitHub revision](https://github.com/consuelola/BOOM/tree/6971f2dc2d5cf945006a06a680e35bda24564218) refers to work by Martínez Fontaine and colleagues, *Quaternary Science Reviews* 316 (2023), 108254. We did not establish that the public file is identical to the journal edition. No standalone data licence was located in that Git tree. The release here provides aggregate diagnostics, bibliographic locators and independently checked field facts. Retrieve the original separately for the full replay.

The UTF-8 CSV has 98 columns. We preserve the case and accents of the two fields `Volcano` and `Event`. Thus `R2/R3` remains a compound name, `?11.7 ka MEN` remains uncertain, `Ho` retains a letter o, and ambiguous aliases such as `MEN-1` and `MEN1` do not silently merge. There are 33 volcano strings including `Unknown`, 134 event strings, and 163 distinct combinations. The counts describe literal labels on this revision, without implying that each names a different eruption.

| `DepositThickness_cm` content | Analysis rows | Treatment during screening |
|---|---:|---|
| Blank | 13,299 | No thickness information |
| `cryptotephra` | 409 | Qualitative only, no thickness ceiling |
| Positive numeral | 2,791 | Potential quantitative record |
| Approximate value | 42 | Keep the qualifier |
| Lower bound | 41 | Preserve `>` |
| Range | 185 | Keep both endpoints |

Leading spaces occur on 166 cells. No explicit zeros occur in the thickness field. The parser fails on an unrecognized token or zero. The 3,059 numeric, approximate, bounded or ranged entries include 1,003 with `Unknown` event, excluded from event ranking. Of the remaining 2,056, two have an unknown volcano but a named event (Yelcho). The [event table](events.csv) contains the 45 quantitative name combinations and two additional checks where every thickness is blank, Calbuco 2015 and Hudson1991.

The 2,056 entries reduce to 179 exact numeric event-coordinate pairs. On 29 entries the original `Position_Issue` flag and accompanying explanation explicitly identify a volcanic-centre proxy because a sample location was unknown. Removing them reduces the count to 174. Four such rows put the 11 cm Lago Meli and 16 cm Laguna Tahui cores at a single location just 47 m from Michinmahuida. Twenty others put Neltume station 030114-1 near Mocho-Choshuenco. One puts Alero Ventana's 37 cm two kilometres from Reclús. The other four concern Vega Ñandú and Laguna El Trébol. These are unresolved positions until checked against the field sources. A precise decimal string does not fix a declared placeholder.

After removing those specified proxies, exact decimal equality defines `points`. We count pairs of distinct locations within 10, 250 and 1,000 m by WGS84 geodesic distance without merging them. `points_coarse` counts locations with either coordinate printed to at most two decimal places on any row. `pairs_touching_round_boxes` compares the largest half-unit of the last displayed digit in each dimension for each location. This tests possible rounding only. Different field logs can be co-located, and truncation, transposition and changes of datum can make matching samples appear farther apart. Multi-reference counts compare literal citation links. Neither distinct links nor original author names establish independence.

## Where to look first

| Name as printed | Quantitative analyses | Distinct pairs after position flags | Largest bearing gap | Constraint on interpretation |
|---|---:|---:|---:|---|
| Michinmahuida, Lepué | 361 | 17 | 115° | Best angular coverage among the leading targets. [Alloway et al.](https://doi.org/10.1002/jqs.2976) describe widespread overthickening on accessible valley routes. |
| Reclus, R1 | 98 | 24 | 317° | Broad radial reach but a very narrow sampled sector. Recover cave, terrestrial and core records separately. |
| Mocho-Choshuenco, Neltume | 259 | 13 | 188° | Same analytical stations already link to [field records](../mocho-neltume/README.md). |
| Aguilera, A1 | 43 | 11 | 246° | Eight coarse positions. [Stern (2008)](https://doi.org/10.1007/s00445-007-0148-z) supplies much of the shared evidence. |
| Monte Burney, MB1 / MB2 | 123 / 79 | 10 / 11 | 286° / 338° | Multiple archive types and repeated source positions. |
| Hudson, Ho / H1 / H2 | 59 / 101 / 40 | 11 / 8 / 7 | 315° / 349° / 347° | Highly directional. Five Ho positions have multiple references. |

For eight volcanic centres the [screening origins](origins.csv) use the Smithsonian Institution Global Volcanism Program volcano summary coordinates. For each row the public URL is `https://volcano.si.edu/volcano.cfm?vn=` followed by its `gvp` number. The CSV includes the inspected HTML hashes. Distances and clockwise initial bearing gaps use these approximate origins once per exact numeric location. A single nonzero direction gives a 360° gap. A blank denotes absent position data or an unexamined origin. Layer attribution, original vent and actual azimuthal support still need case-specific investigation. `outcrop_points` uses the literal section field and includes marked excavations. The table is a search guide only.

## Controls from primary evidence

* **Mocho-Choshuenco.** Across the four existing surveys the 545 quantitative entries link to just 27 SD6 rows by section code. [The comparison](mocho.json) checks every link against the [workbook and A.6](../../sources/mocho-choshuenco/README.md). Only the spellings `130120_16` and `140114-3` need an alias. The latter occurs in the combined register ID `130111I09/140114-3`. Where the section field is empty, the sample prefix identifies `130106-08`. SD6-034 recovers the true location of the flagged 030114-1. Two thickness disagreements remain. For CLD182 the compilation gives 25 cm against 5 cm in SD6-032 and A.6. For 150114-7 the compiled 60–450 cm differs from 450–600 cm in both SD6-041 and A.6.
* **Coordinate conflicts.** Among the unflagged locations, 010300-1 is 28.94 km from SD6-025 but within 5 m of the differently numbered 020300-1 in SD6-250. The compiled 100114-5 lies 4.11 km from SD6-144 but 20 m from 100114-3 in SD6-145. For 150114-4 the discrepancy is 1.39 km from SD6-189. The [regional crosswalk](../../sources/mocho-choshuenco/fontijn/crosswalk.csv) lies within 37 m of SD6-025 and within 3 m of SD6-189 for the corresponding station names. This supports retaining the existing locations. In two additional records the compilation follows the conflicting SD6 position at 130114-1. The [Pirehueico audit](../mocho-pirehueico/README.md) explains the 7.48 km location adjustment and the distinction between the workbook's 145 cm and the more completely described section.
* **Reclús.** [Stern et al. (2011)](https://doi.org/10.5027/andgeoV38n1-a06), Table 2 and §3.3.2, give two layers at Vega Benítez. They consider the upper 24 cm probably redeposited, and the lower >40 cm primary. The compiled 24 and 40 lose both this distinction and the lower-bound qualifier. The associated published isopachs also warrant an [independent area check](../reclus-r1/area/README.md). At Laguna Potrok Aike, [Smith et al. (2019)](https://doi.org/10.1016/j.quascirev.2019.06.001) describe 18.20–18.25 m composite depth and give 5 cm in Supplementary File 2, sheet *Tephra in LPA*, row 54. Later prose gives 1.5 cm, which the compilation also carries. Resolve such contradictions before admitting a station.
* **Chaitén 2008.** Of 665 analytical records, 478 lack thickness. [Alloway et al. (2017)](https://doi.org/10.1016/j.quascirev.2017.05.011) account for 117 repeated 3 cm records at the one [Lago Teo bed](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/teo/README.md). The other 70 carry a common F-02 label and 3.5 cm. [Watt et al. (2013)](https://doi.org/10.5027/andgeoV40n2-a02) describe that roadside thickness on p. 219 with an Alfano citation, but §4 and Table 2 describe the 70 analyses as proximal materials including pumice and obsidian. They do not establish 70 local thicknesses, or tie every probe to the F-02 bed. The latitude in the text and Fig. 2 also conflicts with the mapped caldera vicinity. The [Chaitén survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/README.md) already retains the likely corresponding F02, with that same thickness, by direct Alfano station coordinates. No extra measurement follows.

## Recheck

The first two commands check the public summaries offline. To repeat the full source screen, retrieve the pinned [original CSV](https://raw.githubusercontent.com/consuelola/BOOM/6971f2dc2d5cf945006a06a680e35bda24564218/assets/Data/BOOMDataset.csv) in a local working directory outside the repository. Set `BOOM_CSV` to its path. [The receipt](overview.json) includes SHA-256 and Git blob identities. Both are checked before ingestion.

```bash
.venv/bin/python -m benchmarks.andes_boom
.venv/bin/python -m benchmarks.andes_boom_mocho
.venv/bin/python -m pytest -q tests/test_andes_boom.py
.venv/bin/python -m benchmarks.andes_boom --source "$BOOM_CSV"
.venv/bin/python -m benchmarks.andes_boom_mocho --source "$BOOM_CSV"
```

[Screening code](../../../benchmarks/andes_boom.py) · [Section linkage](../../../benchmarks/andes_boom_mocho.py)
