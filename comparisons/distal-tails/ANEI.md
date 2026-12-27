# Why four An-ei accounts matter so much

[1779 P2 reconstruction](../../eruptions/sakurajima-anei/README.md) · [Field decisions](../../data/audits/Sakurajima-historical/anei/README.md) · [Reported readings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/sakurajima-anei-second-review-reported.csv) · [Distal comparison](README.md)

The 25 farthest stations are held out together. They include all five quantitative reports beyond Kyushu. The 72 training observations support a final exponential starting at **16 cm** and halving every **4.68 km of square root of area**. The first of the five reports is about 382 km away. Square root of area and distance from the vent are different coordinates. The complete survey can support a different slope.

Both methods miss the far ash. The direct map gives less than 0.0004 cm at all five places. On the exponential, the predictions correspond to many tens of halvings and have no useful physical precision. The numbers below diagnose the extrapolation. They do not imply that either map resolves a fraction of a grain.

| Report and Appendix entry | Distance (km) | Field evidence (cm) | Direct map (cm) | Exponential, natural log of cm |
|---|---:|---:|---:|---:|
| Murotsu port, 5 | 382 | 2.1 | 0.000365 | −62.49 |
| Tanabe, 8 | 504 | 3 | 0.000118 | −82.63 |
| Ise, 11 | 651 | 1.5–2.1 | 0.0000312 | −111.82 |
| Akechi, 15 | 750 | 0.04 | 0.0000117 | −137.26 |
| Tatsunokuchi, 21 | 806 | 0.6 | 0.00000780 | −148.77 |

## How sensitive is the comparison?

For the 18 held measurements, mean absolute log error rises from 2.482 to 24.498. The four distant point readings account for **98.7% of the increase**. Both predictions also fall short of the Ise range, which contributes no measurement error to this comparison.

* **Change the depths.** When the reported bed is thicker than both predictions, the difference in absolute log errors is just the log ratio of the predictions. It is identical even if all four depths shrink by a factor of ten. This robustness says nothing about whether the ash belongs there.
* **Omit the four from scoring.** The exponential still adds **0.373** to mean error across the remaining 14 measured beds. The magnitude depends strongly on which stations count. This exploratory deletion followed inspection of the errors and keeps the training set fixed.
* **Change the interpretation.** The five reports document a far-reaching fall, with different observers, accumulation surfaces and possible redistribution. If they were treated solely as occurrences, they would supply no quantitative loss targets. Their absence from training would still leave the northeastern extent unresolved.

## Reading the evidence

The director rechecked [Tsukui (2011)](https://www.jstage.jst.go.jp/article/kazan/56/2-3/56_KJ00007331765/_article/-char/en), Fig. 1b (p. 90), pp. 90–91 and the documentary appendix (p. 93) against the [five original-unit transcriptions](../../data/sources/sakurajima-historical/field-accounts.csv) and the [42-entry ledger](../../data/audits/Sakurajima-historical/anei/historical-records.csv). The retrieved article matched the [source digest](../../data/sources/sakurajima-historical/anei-review/source-receipts.json). The author labels the map in millimetres. We checked his compilation of the reports. The original Edo-period manuscripts were outside this reading.

The Murotsu appendix prints 七歩. The author's discussion on p. 91 reads 七分, seven bu or about 21 mm. We follow that explicit conversion. The article gives 378 km to Muroto. The representative port coordinate gives 382 km from the registered vent by WGS84 geodesic. Tanabe's one sun concerns accumulation on roofs, fences and vegetation. The additional places in entry 8 do not provide more depths. The Ise report gives five or seven bu. Keep the range instead of scoring its midpoint. At Tatsunokuchi, about two bu gives 6 mm. Settlement coordinates approximate the receiving locations.

At Akechi the account is a **volume per area**. Six to seven gō over a square six shaku on a side, using about 180 cm³ per gō and 30.3 cm per shaku as a scale check, gives about 0.033–0.038 cm. The article uses 0.4 mm. That is consistent with rounding near the upper end. The chosen point within the source range is uncertain. Retain its 0.04 cm conversion and the original quantity. Nearby entries 16–17 do not supply two more thicknesses.

**Decision.** Retain the five attributed records and flag the common dependence on documentary evidence. The article itself cautions about historical depths exceeding preserved sections. Seek original collection descriptions and independent dated sections along the gap to Shikoku. Neither a historical depth nor a missed site establishes the offshore area of the layer. No change to the accepted inputs, map or conditional volume limits.
