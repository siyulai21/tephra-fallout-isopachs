# A repeated Hōei section, with a plausible link to KST04

Miyaji (1984), [Figure 3, p. 20](https://doi.org/10.18940/kazanc.29.1_17), draws seven longitudinal and seven transverse profiles. The two fourth columns match so closely in their internal structure that they likely show the same section. Their lower contacts also agree with KST04 in the later KML measurements. None of the drawings identifies a unique field locality. **Add no sites from the drawings.** Keep the 18 cm KST04 observation and test a competing 16 cm map reading. The decision about older Makuiwa beds depends on stratigraphy independently of this comparison.

[Fixed comparison protocol](PROTOCOL.md) · [Native scan measurements](../../../sources/fuji-hoei-revision/miyaji-columns/README.md) · [All sections](sections.csv) · [Input and result hashes](receipt.json) · [Reconstruction code](../../../../benchmarks/pacific_hoei_columns.py)

## Two nearly identical profile drawings

Profile L4 in panel A plots at 11.76 km. T4 in B plots at 79.99° along the arc at about 12 km. Each has 15 contacts above the base, counting the illustrated top. After converting each panel ruler separately, the maximum same-index difference is **1.58 cm**. The other 14 differences are below 1 cm. Among [all 49 profile pairs](profile-pairs.csv), the next closest is L7–T1 with a bidirectional nearest-contact gap of 7.47 cm and different contact counts. No shift, stretching or rotation entered this comparison. Geographic agreement along an approximate arc can therefore be checked at these columns, but the angle at 12 km does not specify the axis at every range.

The figures’ narrow printed lines and the original field uncertainties have different consequences. The [measured heights](sections.csv) preserve contact picks and conversion arithmetic. Each low and high endpoint moves both contacts and both vertical ruler endpoints by up to two pixels, about 0.6 cm per point. This only tests drawing precision for the two lowest intervals. Disturbance, exposure, bed identity and local thickness variability require other evidence. Original points at drawn tops with soil or weathering symbols can be truncated. At L1 the first interval is about 60.5 cm, and the next two extend across labelled 2 m breaks. Assuming 2 m **additional** per break gives 270 cm for the second band and 600 cm overall. The displayed heights alone would give 70 and 200 cm. Do not interpret either convention as a measured section total.

## Does the KML record resolve the contact sequence?

The [comparison plan](PROTOCOL.md) was recorded in commit `be7df34bd247ef90674ce56e3a3ed38f756e532d` with the coordinates and what we had already seen. Agreement at L4 and T4 was the reason for the search. Its rank among possible matches is descriptive and supplies no independent significance test.

Across [all 96 KML localities](stations.csv), require uninterrupted positive individual thicknesses from A through B, D or G. Keep T1 and T7 out because the drawings do not separate a basal pair. Where sufficient contacts remain, fix the first two cumulative thicknesses to the first two contacts and minimize the largest absolute cumulative difference over increasing assignments of the later contacts. A measured unit can contain several drawn subdivisions. Record ties and the first optimal path. In [all comparisons](comparisons.csv), `station_rank` compares different sites for the same drawing and `section_rank` compares drawings for the same site. Unscorable pairs retain empty ranks.

| Last included phase | Sites eligible | Pairs with enough contacts | KST04 worst gap at L4 | At T4 | KST04 rank at each |
|---|---:|---:|---:|---:|---:|
| B | 35 | 420 | 0.08 cm | 0.52 cm | 1 |
| D | 11 | 121 | 0.13 cm | 0.84 cm | 1 |
| G | 5 | 45 | 1.05 cm | 0.84 cm | 1 |

For KST04, L4 ranks first and T4 second through B and D. The order reverses through G. The next closest site through G, loc-id 6, has gaps of 8.08 and 8.52 cm. The KST04 A–G cumulative values are 18, 27, 64, 71, 86, 90, 92 cm. Both profiles have an intermediate drawn contact around 52 cm within the candidate 37 cm C interval. This independently observed subdivision agrees with the possibility of a composite C in the [grouped readings](../grouped-labels/README.md). The letters themselves do not occur in the drawing. The two drawings can repeat the same underlying field record and therefore give at most one such example.

### Full sequence and an alternative basal reading

[KST04 hypotheses](kst04.csv) use KML numerals, the later measured-axis J of 20.00372 cm and optional grouped increments of 7 at HI and 18 at KL. Even where two records arise from the same place, the subdivisions can differ.

| Basal choice | Included after G | Maximum gap at L4 | At T4 | Numeric subtotal | L4 top minus subtotal | T4 top minus subtotal |
|---|---|---:|---:|---:|---:|---:|
| KML 18 cm | None | 1.05 | 0.84 | 92.00 | 73.93 | 74.67 |
| B042 16 cm | None | 1.95 | 2.84 | 90.00 | 75.93 | 76.67 |
| KML 18 cm | J, M, N | 4.08 | 2.50 | 146.00 | 19.93 | 20.66 |
| B042 16 cm | J, M, N | 6.08 | 4.50 | 144.00 | 21.93 | 22.66 |
| KML 18 cm | HI, J, KL, M, N | 7.08 | 7.39 | 171.00 | −5.07 | −4.34 |
| B042 16 cm | HI, J, KL, M, N | 9.01 | 9.39 | 169.00 | −3.07 | −2.34 |

All lengths are cm. The plotted readings give 145.89 cm without the groups or 170.89 cm after adding both once. For a literal 16 cm substituted for the plotted 18.046835 cm these would become 143.84 and 168.84 cm. Adding the two groups brings the numeric sum closer to the top but worsens the fit to contacts. In particular a cumulative level at 99 cm under the 18 cm hypothesis falls midway between marks around 91 and 106 cm. The 16 cm option reduces the discrepancy at the top but increases it at basal and internal contacts. Identifying a wholly preserved original sequence from these totals would require the original pit logs and subdivision key.

## Position tests and competing links

The [geographic comparisons](positions.csv) use WGS 84 forward geodesics from the [opening location and craters II and III](../baba-2022/README.md) or the prior input origin at 138°45′ E, 35°20′ N. L uses due east as a broad reference and separately the T4 angle. T uses the plotted angles. Both transects may be schematic. Retain the nearest three in each survey, including the [KML](../../fuji-1707/layer-table.csv), [registered Figure 4B marks](../station-registration/README.md) and [GSJ records of surviving thickness](../gsj-review/README.md), plus targeted alternatives. No depth filter enters distance ranking. Figure 4B registration does use some candidate depth agreements. A label in the GSJ column is a candidate or trial, with no implication of acceptance. A KML total here comes from the measured HS plot, which can omit layers.

* From crater III, T4 falls 690 m from KST04 and 379 m from the geographically nearer KST05. KST05 carries 10 and 5 cm, with a worst cumulative gap of 11.48 cm through B at T4. KST04 is at 12.67 km and 80.71° from III, or 12.68 km and 83.89° from the opening. T4 misses KST04 by 1.08 km from that origin. The L4 profile width corresponds to about 10.92–12.60 km. Do not infer sub-kilometre chart accuracy. B042 lies roughly 101 m from KST04 under the map registration. Their 16 and 18 cm readings could reflect different exposures. GSJ 191211-2 at Shibanta nearby gives **80 cm** for the surviving sequence without a separated basal reading. No measured KST04 total can be recovered by averaging these numbers.
* The buried wood, approximate 2 km range and 60 cm basal interval at L1 fit B060, paired A036 (>450 cm) and KML 40 (MK-4). From crater III, the due-east comparison misses B060 by 535 m and MK-4 by 449 m. From the opening the offsets increase to 1.20 and 1.12 km. The later KML gives 340 cm B and components totalling 490 cm. The assumed L1 breaks do not reproduce those values. The [Makuiwa records](../makuiwa/README.md) and [later reassignment](../baba-2022/README.md) override a simple interpretation by colour. L1 offers no direct link to the MK-1 or MK-3 beds.
* The basal intervals at L2 and L3 both approach 25 cm. At L2 the equal-number B057 is more than 1 km away under either bearing from III. B101 and B103 are farther. At L3, B044 is within 0.85 km using the T4 angle from III. None resolves a named section. At L6 the 13.69 and 8.37 cm lower pair resembles loc-id 34 with 14 and 8 cm. It is first by the B score, but its 79.72 cm HS reading exceeds the illustrated 72.24 cm. B046 also reads 14.
* T3 (12.18 cm, total 230) resembles B026/A024 (12, 245) and loc-id 12. T5 (7.76, 113) resembles B054/A033 (8, 119) and loc-id 20. T6 (8.52, 157) resembles B063/A038 (8, 153), although the latter lies around 10.5 km from III and the possible later link at loc-id 18 has a far smaller HS reading. Distinguish survival and subtotal effects from geography. Ties involving thin or mixed sections and all remaining candidates stay in the tables.

## Reproduction

Run from the repository root. The unit tests exhaustively enumerate the ordered contact choices for every compared pair and check both counts and optimal paths against the dynamic program. The last command is optional when the [article](../../../sources/fuji-hoei-revision/miyaji-columns/README.md) and Poppler are available.

```sh
python -m benchmarks.pacific_hoei_columns --verify
python -m pytest -q tests/test_pacific_hoei_columns.py
python -m benchmarks.pacific_hoei_columns --verify --article /path/to/Miyaji1984.pdf
```
