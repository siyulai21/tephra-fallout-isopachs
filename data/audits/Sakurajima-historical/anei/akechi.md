# An’ei fallout in Akechi, Gifu

[The 天神段 excavation](../../Sakurajima-Satsuma/nakao.md) confirms 3 cm for GSJ 1A-20. The phase register identifies N-18 sample 1. This site check leaves the An-ei survey unchanged.

## Akechi reconstruction · 26 December 2026

The [Akechi survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/sakurajima-anei-second-review-reported.csv) has 97 stations. Angular Reach with regional flanks gives a median-map bulk volume of **2.724 km³**, compared with [2.740 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/sakurajima-anei/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-anei/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-anei/results/angular-reach+regional-flanks/report.json)

The interpolated median at Akechi is 0.17 cm, above the historical range. The 4 cm overview ends well short of this station. Eight sites lie outside that contour and measured outer coverage remains below the nominal 95%. Preserving the reported range changes the effective measurement and interval counts.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Membership unchanged.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.668 (83) | 89.8% | 0.476 (5) | 0.219 (1) | 3.937 (8) |
| Quadrants | 1.483 (83) | 90.7% | 0.350 (5) | 0.229 (1) | 3.169 (8) |
| Outer distance band | 2.111 (17) | 82.4% | 0.545 (3) | — | 4.245 (5) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.704 (84) | 88.6% | 0.475 (5) | 0.219 (1) | 3.798 (7) |
| Quadrants | 1.494 (84) | 90.4% | 0.350 (5) | 0.230 (1) | 3.002 (7) |
| Outer distance band | 2.260 (18) | 77.8% | 0.545 (3) | — | 3.821 (4) |

[Tsukui (2011)](https://www.jstage.jst.go.jp/article/kazan/56/2-3/56_KJ00007331765/_pdf), Appendix 15, p. 93, gives a volume of ash over a known area at Akechi (六尺四方ニ凡六七合). Use the range, six to seven gō on a square six shaku on each side. With a conventional Kyō measure of 0.0064827 cubic shaku per gō and 1000/33 cm per shaku, the equivalent depth is

```
(6 to 7) × 0.0064827 × (1000/33) / 36 = 0.03274 to 0.03820 cm
```

Round outward to **0.03–0.04 cm** to allow for reporting precision and historical measures. The 0.4 mm on the compiled map (pp. 90–91, Fig. 1b) matches the rounded upper endpoint. This is a volume per area. It needs no density assumption.

Appendix 15 stops before dusk on 9 November. Appendix 16 reports activity into the evening in the same town without another quantified thickness. Keep one interval at `T11-15-AK` with partial section coverage and undifferentiated distal timing. Its upper bound applies to the observed interval. Later accumulation remains possible. No second site or zero is implied.

The [original audit](README.md) retains the 306-locality ledger. The [historical replay](../../../../benchmarks/sakurajima_historical.py) preserves the earlier reading and generates this edition with 83 measurements, eight ranges, five minima and one upper bound.

PDF SHA-256 `42503c029bdad91ec1ae82d2dff7a49c821b56fbf5a1d1df3827540854ffb841`.
