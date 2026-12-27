# Futatsuzuka scoria and ash, Fuji (二ッ塚降下火砕物)

**Twelve sections give eleven measured totals and one minimum.** The 167 cm deposit at Tarōbō contains two logged packages. The survey reports just 8 cm at GS-FJ-23 on the southern margin. Their contrast is sharper than the fitted field can reproduce.

[Mapped case](../../../eruptions/fuji-futatsuzuka/README.md) · [Reported CSV](../../inputs/fuji-futatsuzuka-reported.csv) · [Fitting CSV](../../inputs/fuji-futatsuzuka-fitting.csv) · [Phase table](../../inputs/fuji-futatsuzuka-phases.csv) · [Locality ledger](localities.csv) · [Source hashes](provenance.json)

## Eruption and scope

This is the southeast flank eruption at about **70 cal BCE**. Small ancient falls are scarce in this catalogue. Among the previous 78 single-field estimates, just two of eleven below 0.15 km³ predate the Common Era. The Geological Survey of Japan (GSJ), AIST, assigns this event VEI 3 in Open File Report (OFR) 777, event 320, row 35. [Yamamoto et al. (2020)](https://doi.org/10.9795/bullgsj.71.517), pp. 562–564, §§5.8–5.9 and Figs. 39–41, give the current field correlation. OFR 732 Table 1 row 21 equates Ftz with I-21. [Takada et al. (2016)](https://www.gsj.jp/data/MISC/PDF/GSJ_MAP_MISC_012_2016_D.pdf), unit 42 (Sd-Ftz) and date 58 (Beta-155449), give the chronology. FJM402, carbon from soil immediately below the fall at Loc. 84, dates to 2050 ± 40 radiocarbon years BP. The calibrated range crosses into the Common Era. The catalogue age is approximate.

Include all of the primary fall from the two cones, through the full stratified lapilli succession and the finer ash on the eastern plain. No station assigns a separate thickness to each cone. Exclude cone construction, spatter, lava, flood deposits, older Gotembaguchi falls, S-23, SU-1, Akatsuka and the much younger **Nishi**futatsuzuka (Nft, I-29). The type section has 6 cm of soil between GG-7 and Ftz. No additional independently identified primary ash phase emerged from the section comparison.

## From the logs to one thickness per section

The [GSJ sources and reuse terms](../../sources/fuji-holocene/README.md) and [receipts](../../sources/fuji-holocene/upstream.json) cover the workbooks and crater geometry. I checked the 601, 702, 732 and 777 archives and their local workbook or crater members against those sources. The ledger is a derived transcription of all 233 OFR 702 Table 1 stations. Read row number as Loc. + 3. BI is thickness in cm, BJ is mean maximum clast diameter. A blank in BI gives no constraint. The four `n.d.` entries in BJ leave the corresponding BI values usable. BK and CC in the ledger preserve adjacent-event checks for S-23 and Nft.

| Loc. | Section evidence and decision |
|---|---|
| 71 | OFR 732 Table 3 sheet 011130-1, B19 then B18. Above soil at 518 cm depth, the lower 135 cm of coarsely interbedded scoria passes into 32 cm of finer alternations ending at 351 cm. The two packages sum to D18 and BI74. Exclude both overlying flood beds (20 and 23 cm). The type description, OFR 601 and the two logged contacts support a complete local stack. Possible loss at the flood contact motivates a minimum test. |
| 73, 74, 84, 110, 128, 212, 222 | OFR 732 B15, B12, B9, B9, B9, B11 and B12 respectively, on the sheets named in the CSV. Each bed has soil above and below. These are complete local totals. At 222 the sheet spells 191211-2 as 191211-02. A 12 cm soil separates 10 cm of Ftz from 6 cm of S-23. The two Shibanta sections have separate coordinates and logs. |
| 124 | B23 on 031101-1 gives 12 cm of coarse ash from 496 to 508 cm between S-23 and S-22. The logged unit, BI127 and Fig. 39 agree, but the description questions the source. Retain the bounded bed as complete with ambiguous attribution and unresolved pulse content. Test omission, a ceiling for mixing and a floor for loss. |
| 136 | The authors trace the alternations to the Gotemba interchange and explicitly describe the 8 cm medium to coarse ash bed there (§5.8). Infer a complete local section from that description and the unit inventory. Individual pulses are unresolved. |
| 141 | The original entry at 31029 reads **>80 cm**. Keep a partial, undivided section. Fit at 80 cm and score the lower bound as an exceedance. The open contact is unspecified. |
| 186 | BI189 records 8 cm in a stratigraphic survey that also resolved S-18, S-22 and overlying Nft at GS-FJ-23. The survey flags open intervals elsewhere, including 141. Infer whole local coverage here with less confidence because the contacts are unavailable. Both BJ189 and the independent Nft thickness are 4 cm. Neither enters the sum. |

The [13 rows](../../inputs/fuji-futatsuzuka-phases.csv) partition the fall. Tbase and Ttop refer only to the two local packages at 71. The finer alternations have no individual measured thickness series. No named package has the [eight distinct sites for a phase map](../../../docs/methods/joint-sps.md#which-deposits-qualify). The catalogue therefore publishes one whole-fall field.

## Checking identity and position

OFR 702 labels longitude W. Use **east** as shown by the station map and OFR 732 Table 2 rows 5, 6, 7, 12, 24, 33, 36, 41 and 51. The nine matches agree within 0.000002°. The printed precision in 702 controls. The other three positions also match the 2020 map. For an independent location check, compare the twelve station dots in Fig. 39, ignoring contours. A least-squares affine fit to the plotted marks, withholding one station at a time, gives errors of about 14–131 m. This checks identification. GPS error remains unquantified.

The table below gives reproducible visual checks. Pixel positions increase right and down from the upper left of each crop. On the GSJ PDFs use page 46 of the 2020 paper, crop (10, 20, 570, 405) points at 1.7 pixels per point, and page 8 of [Yamamoto et al. (2011)](https://doi.org/10.9795/bullgsj.62.405), crop (51, 77, 303, 225) at 3 pixels per point. The earlier Fig. 5 FTT panel combines several units. The two maps are successive interpretations. Match repeated stations once and retain the 2020 coordinates.

| Loc. order | 2020 station pixels, rounded | 2011 station pixels |
|---|---|---|
| 71, 73, 74, 84 | (321,262) (595,322) (669,358) (678,251) | (255,256) (529,316) (599,347) (611,247) |
| 110, 124, 128, 136 | (625,366) (427,214) (655,289) (763,403) | (553,354) (361,211) (585,281) (693,386) |
| 141, 186, 212, 222 | (320,310) (310,343) (701,201) (602,196) | No corresponding FTT marks |

The eight paired marks give 2011 affine offsets of approximately 45, 147, 8, 56, 115, 33, 42 and 109 m in order. For both checks use east and north scales 90.9 and 110.94 km per degree. Approximate dot centres account for several tens of metres. Use the logs to resolve the other five older marks.

- The 6 and 15 cm beds at 115 and 127 are S-23 in OFR 732 (030227-2 B7 and 090913-2 B23–25). Section 5.9 explicitly revises the 2011 assignment on K₂O and Zr evidence. The 6 cm map match alone is weak at about 335 m. The type log controls.
- The 37 cm at 120 in OFR 601 上高塚 B14 is now S-22 on 031029-2 B13. The older 18 and 23 cm marks near 125 and 126 match SU-1 in the new inventory, including B9 on 031101-3. Their map offsets are about 110, 56 and 58 m, respectively. No Ftz thickness survives the revision at these five stations.
- At 124 the old FTT assignment of 14 cm (601 大日堂 B23) and the underlying uncertain 7 cm of ash have been reinterpreted. Use only the current 12 cm. At 71, OFR 601 B20 and B19 reproduce the same stack in the earlier log. Its parenthetical S-23 label predates the split.

[Takada and Kobayashi (2007)](https://doi.org/10.9795/bullgsj.57.329) and [the companion study](https://doi.org/10.9795/bullgsj.57.409) require care at Tarōbō. Both Fig. 3 depictions use 041126-1, but their location maps use 021112-03 for this 1,440 m locality. The [column](../../sources/fuji-holocene/section-review/B10.png) shows about 155 cm to the base of the drawing (roughly 278 pixels at 179 pixels per metre). The [registered position](../fuji-hoei-revision/southern-trenches/positions.csv) is about 124 m from 011130-1, comparable to the [134 m maximum withheld registration error](../fuji-hoei-revision/southern-trenches/README.md). An independent exposure cannot be established. Test the graphic minimum as a replacement only.

For the source use the two closed rims in OFR 777 group C032. Close each ring and use its area centroid in a local equirectangular plane. Record 122 gives (138.772386534, 35.334665938) and 117 gives (138.778605827, 35.332635789). The midpoint represents the pair without assigning a mass ratio. Open arc 94 is close to 117 and supplies a further sensitivity check.

## Receiving archives and search limits

On 27 December 2026 I searched CiNii, Crossref, DataCite, PANGAEA and a paper collection for Futatsuzuka, Futatsutsuka, FTT, Ftz, I-21, S-24-4, Tarobo, Gotemba, 011130-1, FJM402, 31029 and GS-FJ-23. Japanese searches included 富士火山, 二ッ塚, 二ツ塚スコリア, 双子山, 御殿場, 層厚, 遺跡, 柱状図, トレンチ, ボーリング, 湿原 and 湖底. I followed the earlier eastern sections through OFR 601, the 2011 maps, the 2016 map explanation, OFR 702 and all 62 OFR 732 logs. Separate Ftz cells turn up at nine logged sites. The station map supplies the check for 136, 141 and 186. Unrelated archaeological place names and the western Futatsuyama cone do not identify this eruption.

- [Yamanaka YA-1 and YA-2](https://cir.nii.ac.jp/crid/1040000781761187584) and the [2023 lake and MF20-01 trench comparison](https://doi.org/10.1016/j.qsa.2023.100091) establish a regional sequence. I could check only the summary of the latter. Its age matches alone cannot distinguish Ftz from the nearby S-23 horizon. Seek explicit bed correlations and measured thicknesses in the full tables.
- The [Kawaguchi KA-1 and Yamanaka study](https://doi.org/10.14863/geosocabst.2021.0_194) and [Lake Motosu cores](https://doi.org/10.1016/j.sedgeo.2017.11.010) gave no independently attributable Ftz thickness. The roughly 2 ka mass transport at Motosu cannot serve as a fallout thickness.
- Searches for Ukishimagahara peat, buried beds on the eastern plain, and marine cores or cruises in Suruga and Sagami bays produced no further bed with a defensible identity and position. PANGAEA returned no match for either romanized cone name. Some DataCite queries timed out. Retain as leads the field sheet for 31029, the contacts at GS-FJ-23 and independent chemical identification of the Dainichidō ash.

## What controls the reconstruction

I fixed the evidence, two-cone proxy, scenarios and [seven splits](../../../eruptions/fuji-futatsuzuka/results/steered-phase-shapes/partitions.json) before fitting. I checked station predictions, the southern contrast, eastern reach, connectivity, withheld losses and coverage. I flagged volume shifts over 25% and changes to the support screen. The [35 runs](sensitivity.csv) use the primary SPS estimator with 720 bearings and 193 radii for the area screen. Areas use the continued median if a terminal fit exists. All runs with revised thicknesses are sensitivity tests only. The single-field publication uses the standard CLI unchanged.

**The eastern transect supports a fall blanket, but its volume is poorly constrained.** The 13.5 cm anchor encloses 0.03537 km³. Another 0.07133 km³ comes from the continuation, giving 0.1067 km³ bulk. The authors' minimum from the 16 cm contour is about 0.04 km³ bulk or 0.02 km³ dense rock equivalent. No published area or curve entered the fit. The native median gives 0.1013 km³. Integrating the two pointwise quartile surfaces gives 0.0520 and 0.2428 km³. There is no joint volume interval. [Alternative tails](../../../eruptions/fuji-futatsuzuka/results/steered-phase-shapes/volume-methods/volume-methods.csv) give 0.0927 km³ by segmented exponential, 0.360 by Weibull and an implausible 193 km³ by power law. The latter projects a very shallow decay across unsurveyed distances.

- The mapped median gives 63.8 cm at 71, 53.0 cm against the 80 cm floor at 141 and 37.4 cm against 8 cm at 186. Omitting Tarōbō raises the estimate to 0.171 km³ with sparse brackets. Omitting all three near-source sites leaves no supported anchor. Substituting the 2007 graphic minimum gives 0.108 km³. Moving the source to either closed rim gives 0.0920–0.1165 km³.
- Omitting 124 gives 0.1058 km³ and treating it as a ceiling gives 0.1093. The `old` test adds the five rejected northern assignments and substitutes 14 cm at 124 while keeping the modern southern sites. That deliberately mixed interpretation gives 0.0578 km³. The geochemical revision determines inclusion.
- Dropping the outer three sites gives 0.145 km³. Halving or doubling their thicknesses gives 0.0616 or 0.162 km³. Dropping the four intervening Gotemba sites gives 0.0633 km³. The 282° bearing gap includes 21.8% of mapped volume and overlaps the extrapolated tail.

All three displayed contours are nested. The 32 cm loop reaches too far south, the 16 cm loop misses both the 21 and 24 cm beds, and the 8 cm loop surrounds even the 4 cm bed. [Geographic, quadrant and distal holdouts](../../../eruptions/fuji-futatsuzuka/results/steered-phase-shapes/folds.csv) give mean absolute log errors of 0.713, 1.018 and 0.660. Nominal 95% intervals cover all measured tests, but two folds require radial prediction. With the near-source block withheld, the Tarōbō prediction is 20.7 cm with a 1.2–356 cm interval and the minimum at 141 has exceedance loss 1.642. With the outer band withheld, the 4 cm bed at 212 has a 13.5 cm median and 2.4–76.8 cm interval. Such wide intervals limit the value of full coverage.

Recheck the disjoint sums with `python -m benchmarks.minimum_fit_inputs --phase-sums fuji-futatsuzuka`. Run `tephra-isopachs fit fuji-futatsuzuka --output results/ftz-replay` in a fresh directory for the primary fit.
