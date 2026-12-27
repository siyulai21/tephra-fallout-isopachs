# Mount Fuji S-18 scoria fall

**S-18, approximately 550 BCE**, follows GSJ OFR 732 Table 1 row 34 and the [2020 synthesis](https://doi.org/10.9795/bullgsj.71.517). The survey includes attributed Msd summit ejecta. The later reassignment of some eastern profiles, incomplete summit sections and possible younger northeastern beds affect how this distribution should be interpreted.

[Reported observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-s18-gsj-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-s18-gsj-fitting.csv) · [Locality ledger](localities.csv) · [Archive](archive-sites.json) · [Provenance](provenance.json)

| Evidence | Count |
|---|---:|
| Locality and evidence rows reviewed | 283 |
| Measurements | 71 |
| Graphical intervals | 13 |
| Lower limits | 2 |
| Distinct fitting positions | 86 |
| Geolocated archive queries | 24 |

The [source inventory](../../sources/fuji-holocene/README.md) identifies reports, file hashes and field codes. The [historical evidence guide](../../sources/fuji-holocene/history/README.md) explains the search, repeated-site screen and geographic checks. All 233 localities of GSJ OFR 702 are accounted for. The 86 accepted IDs comprise 66 in that register, five further summit profiles, one additional OFR 732 locality, three trench intervals, seven intervals from Miyaji’s correlated sections and four Ōnuma exposures. These are counts of accepted IDs. Several have evidence from more than one source.

## Dating and correlation

FJM310 north of Namezawa, Loc. 67, is charcoal **within** S-18. Yamamoto et al. (2005) report Beta-159719 as 2440 ± 40 radiocarbon years BP after correction and a calibrated range of 770–400 BCE. The later GSJ papers confirm FJM310. OFR 606 gives a conflicting sample identifier. Two wood dates in lahars have different depositional contexts. In the [chronology register](../../sources/fuji-holocene/history/chronology.csv) the measurement, correction, sample position and published calibration are separate. The calendar label is approximate.

The [matched sections](../../sources/fuji-holocene/history/exposure-crosswalk.csv) document horizon changes. At Hirano east of Lake Yamanaka the former 49 cm S-18 is now called S-22. The 30 cm formerly assigned to S-17′ is now S-18. At Suyama, Loc. 139, the earlier tentative A or D designation became 4 cm of S-18. At Tomine, Loc. 202, the 7 cm over Om changed from Yu-2 to S-18. We use each bed once under its revised attribution and test the older correlations or omission. The [chemistry table](chemistry.csv) preserves SiO₂, K₂O, Y, Sr, sample and locality information as checks on attribution. Chemically similar products can occur in different beds.

[Kametani et al. (2023)](https://doi.org/10.18940/vsj.2023.0_183) report a markedly younger Yu-2-like bed in the northeast. [Their 2025 survey](https://doi.org/10.18940/vsj.2025.0_146) also distinguishes several northeastern scorias with overlapping compositions. This matters to the ordering of beds used to identify S-18. No direct station match establishes that the new beds replace the GSJ sequence at each named locality. The `without-northeast` comparison omits 70, 75, 169, 173 and 175 together. The alternative `historical-north` includes the earlier northern correlations held outside the principal data.

## Section-level adjudication

The [summit profiles](../../sources/fuji-holocene/summit-sections.csv) preserve the component beds and source IDs. Source position, thickness, contacts and clast diameter can jointly distinguish nearby stations.

| Issue | Evidence and choice |
|---|---|
| Kengamine | At 010825-5 the two beds give 150 + 260 = 410 cm. The OFR 702 reading of 390 cm with a 22 cm clast corresponds to the separate 010825-6 north of it, 250 + 140 cm. Use each once. |
| Subashiri descent and Dainichidake east | Loc. 60 has a discrete 100 cm bed below 80 cm of Arm. The published 350 cm and 40 cm clast match 020730-1. The latter section has 200 + 150 cm and a third unmeasured Msd bed. Preserve the 350 cm as a lower limit. |
| Fujiyoshida Station 9 and Kusushidake | 020729-3 gives 400 cm and a 100 cm clast. At 020729-4 the 490 cm total includes 100 + 120 cm of underlying Gnm. Only 270 cm is Msd. |
| Fujiyoshida Station 8 | The 300 cm reading in 020729-1 carries an explicit warning that slumping changed the thickness. Neither sign nor size of the change is determined. Exclude from the likelihood. |
| Ginmeisui | Five Msd beds including flattened bombs total 580 cm. Exclude Gnm below and the 130 cm phreatic deposits above. |
| Ōsawa head | Loc. 96 repeats latitude in the longitude field. GSJ OFR 626 p. 22 supplies the matching profile position, supported by sample IDs and unit totals. The separate unnumbered 430 cm near Izudake east lacks comparable confirmation. |

The `compiler-summit` comparison restores the three conflicting OFR 702 assignments and removes their neighbouring profiles. The terminal-bed comparison omits nine sections where a lower contact may be missing. The summit-wide test removes all 19 observations within 2 km of C036. Welding, local trajectory and bedding geometry matter for conversion to a fresh bulk deposit.

At Dainichidō **91 cm** resolves the 82 cm spreadsheet error. Both editions multiply 0.5 by 17 in a sum of seven subbeds. Their independent cumulative changes and the corrected sums agree. See the [formulae and exact cell addresses](source-checks.json). At Jigokudani the later bed, unit and 228–304 cm depth interval agree on 76 cm. The earlier 70 cm is tested. Loc. 213 records clay alteration and mixing at both contacts. The 8 cm host cannot supply a fall thickness there.

## Evidence recovered beyond the station table

* [Kōfuji NW, Loc. 173](east-review/README.md) adds a lower limit of 80 cm. [Figure 31](../../sources/fuji-holocene/plate-review/F31/YA20-F31-009.png) prints `>80`. The same site’s S-19 and S-22 readings and sample sequence constrain the match. Figure 31’s 8 cm near Inno could repeat the S-22 reading. It remains a separate hypothesis. [All eastern marks](east-review/map-checks.csv) include the companion S-19 and S-22 plates. The 85-site edition omitting Kōfuji is reproducible.
* [GS-FJ-5](../../sources/fuji-holocene/section-review/A04.png), [GS-FJ-7](../../sources/fuji-holocene/section-review/B01.png) and [GS-FJ-10](../../sources/fuji-holocene/section-review/B07.png) yield 3–8, 3–8 and 4–9 cm from the detailed and summary sections. GS-FJ-7’s mixed horizon above Yu-2 is separate from the lower marker. The unlayered scoria at GS-FJ-4 and mixed horizon at GS-FJ-8 are occurrences. The [trench readings](section-readings.csv) and [scale controls](section-controls.csv) allow both readings to be checked.
* [Miyaji (1988) sections](historical-sections.csv) and [geographic comparison](historical-positions.csv) supply additional graphic intervals. The correlation from 356 through the eastern sections is ambiguous enough to test omission of the three independent intervals at 930, 933 and 980. Suginasawa 573 repeats Loc. 115. We use the later complete 17 cm reading with sample SB04 and test the earlier section separately.
* The [Ōnuma records](ohnuma-sections.csv) include silt, peat and weathered tephra. At 361 the 11 cm table measurement and neighbouring 17 cm upper bed identify the section. At 953 S-18 is unexposed beneath gravel. The silt-hosted beds at 951 and 923 have distinct contacts. Their original packing and local redistribution remain unknown. The `without-lake-group` test removes all four accepted exposures while retaining Kōfuji. The earlier `without-ohnuma` survey omits Kōfuji as well.
* [Koyama’s road sections](koyama-sections.csv) and [regional comparisons](comparison-sites.csv) include disputed northern correlations, maximum grain sizes and distal peat markers. At Akayama Jinya and Nazukari neither the host depth nor the maximum grain size bounds primary thickness. The 2100 ± 120 BP peat date below NZ-d is also young relative to the Namezawa charcoal.

## Extent and volume

[Coverage](coverage.csv) and [directional support](sector-support.csv) show 38 quantified observations east and 15 southeast. The farthest eastern point is about 27.7 km away. Only two quantified observations lie southwest and both are within 0.38 km. A smooth continuation through those directions extends well beyond the evidence. The original Legros minimum calculations in [OFR 702 Table 2](source-checks.json) reach 0.2619 km³ at 16 cm. They use prior contour areas and a particular thinning assumption.

The [24 planned alternatives](sensitivity-plan.json) keep site IDs, source changes and input digests. Both lower limits are fitted at their thresholds under the [minimum-fitting convention](../../../docs/methods/reported-minimum-fitting.md). The reported limits and interval endpoints remain available for validation. The most useful further measurements would be independent correlations at Kōfuji and Hirano, documentation of the terminal summit contacts, and new flank sections southwest and west of the summit.
