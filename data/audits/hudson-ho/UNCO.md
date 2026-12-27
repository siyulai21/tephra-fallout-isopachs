# Locating the Ho bed in Lago Unco

[Current eleven-section survey](POLLUX.md) · [Earlier inputs and ledger](https://github.com/siyulai21/tephra-fallout-isopachs/blob/bb9e0cd8e3077c2d956faf05f3087a1f28e83b70/data/audits/hudson-ho/README.md)

## Historical reconstruction · 26 December 2026

The [Unco revision](unco-provenance.json) has 9 stations. Angular Reach with regional flanks gives a median-map bulk volume of **22.329 km³**, compared with [22.170 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/hudson-ho/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/hudson-ho/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/hudson-ho/results/angular-reach+regional-flanks/report.json)

The median at PC1103 E is 47.04 cm against the observed 60 cm. Both editions use nine lake records and outer-only validation within the geographic and distance designs. There is no eligible quadrant score. The proxy correction leaves the western flank and near-vent thickness unconstrained.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Membership unchanged.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.724 (9) | 87.5% | — | — | — |
| Outer distance band | 0.935 (3) | 100.0% | — | — | — |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.726 (9) | 87.5% | — | — | — |
| Outer distance band | 0.940 (3) | 100.0% | — | — | — |

## One drive with two published positions

[Weller et al. (2014)](https://doi.org/10.1007/s00445-014-0831-9),
[Fig. 3](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00445-014-0831-9/MediaObjects/445_2014_831_Fig3_HTML.gif),
explicitly labels the radiograph **Lago Unco PC1103 E**. Ho
straddles T8 and T9 between the 17,300 and 17,440 cal yr BP markers.
The [drive transcription](drives.csv) of Table 2 gives T8 at 78 cm to
T9 at 38 cm. Keep the bounded 60 cm bed, once. The other 60 cm
reading in PC1103 D spans T8 at 30–90 cm and supplies no separate
control here.

[BOOM](https://github.com/consuelola/BOOM/blob/6971f2dc2d5cf945006a06a680e35bda24564218/assets/Data/BOOMDataset.csv)
locates both sets of samples in **PC1103 E**. Its [published dataset
description](https://doi.org/10.1016/j.quascirev.2023.108254) and
the [analysis crosswalk](analyses.csv) identify the compilation.
Record numbers below count the CSV header as 1.

| Records | Materials and cross-check | Latitude, longitude |
| --- | --- | --- |
| 11324–11326 | T8 UCIAMS-122978 and CAMS-159614 about 30 and 25 cm above Ho, T9 CAMS-159613 about 20 cm below Ho | −45.574722°, −71.718888° |
| 16378, 16424–16425 | T9 bulk ash and [Weller et al. (2015)](https://doi.org/10.1007/s00445-015-0991-2) CS-2612 in T8 and CS-2700 in T9 | −45.571848°, −71.716663° |

The dated-sample position falls in the lake. The chemistry position
falls on grassland. Use the former as a **lake proxy**, 364 m
southwest of the latter. This is a choice between published coordinates
for the same drive. It is not a relocation to a pixel centre.
The original paper identifies the core and bed. The decimal positions
come from the compiled records, not an independently surveyed GPS log.
The ash aliquot widths and organic sampling intervals do not measure
fallout.

## Independent spatial checks

For each position inspect [ESA WorldCover 2020](https://doi.org/10.5281/zenodo.5571936)
v100 and [2021](https://doi.org/10.5281/zenodo.7254221) v200 in
S48W072. Use the containing cell in the unresampled geographic
grid. For longitude λ and latitude φ the zero-based column and row are
`floor((λ + 72) × 12000)` and `floor((−45 − φ) × 12000)`. In a
241 × 241 cell window centred on that cell, take the shortest WGS84
geodesic from the reported point to a cell centre of opposite water
status. Class 80 denotes permanent water and 30 denotes grassland.

| Position | Row, column | Classes in 2020 / 2021 | Distances in 2020 / 2021 |
| --- | --- | --- | --- |
| Dates | 6896, 3373 | 80 / 80 | 76 / 66 m to non-water |
| Chemistry | 6862, 3400 | 30 / 30 | 161 / 180 m to water |

The two modern grids check location, not late-glacial shorelines.
The coarser GSHHG field remains land at both points. © ESA WorldCover
project 2020 and 2021, CC BY 4.0. Contains modified Copernicus Sentinel
data processed by the ESA WorldCover consortium.

Replaying all seven [withheld-point checks](positions.csv) on
[Fig. 2](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00445-014-0831-9/MediaObjects/445_2014_831_Fig2_HTML.gif)
first reproduced the earlier offsets of 79–474 m. Unco's own offset
increases from 79 m to 309 m after the move. All offsets now span
155–525 m. The regional station symbol therefore leaves genuine
position uncertainty. The core identifier and both water checks
carry more weight here than the regional map centre. No contour
was used.

## Scope of the review

At Mellizas the retained point is in water in both years. At El Toro
both candidate positions are in water on different lakes and the
original drive assignment remains decisive. No separate drive
position for the other repeated Ho readings was established.
The Shaman candidates do not resolve to permanent water in either
year. Retain the published whole-minute proxy rather than guessing a
core position in the intermoraine depression. This check supplies no
basis for revising the Shaman correlation. The forward search from
Weller, the Castor study and the upper Cisnes sequence, including
Spanish repository records, supplied no new separately measured bed.

The publisher’s Table 1 and 2 HTML pages were unavailable on this
pass. The retained editions in the [source manifest](provenance.json)
and local transcriptions were checked against the retrieved figures
and the six BOOM rows. The retrieved SHA-256 fingerprints match the
registered editions of BOOM, Fig. 2 and Fig. 3.
