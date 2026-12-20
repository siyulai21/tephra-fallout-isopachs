# Hunga Tonga–Hunga Haʻapai

**Eruption age** 15 January 2022 · **Mapped fallout** Primary airfall, provisional western cap. [Dating reference](https://doi.org/10.1007/s00445-024-01744-6)

The median thickness map gives **2.06 km³ of bulk airfall**. Treat this as a provisional reconstruction. All 59 sites lie 57–100 km from the vent and **68% of the volume lies beyond the outermost site**. Counting a patchy dusting on distant roofs as an exact 0.01 cm reading reduces the estimate to 1.12 km³. The [comparison](../../data/audits/hunga-2022/RESULTS.md) shows where the volume changes.

## Principal thickness dataset

| Accepted sites | Measurements | Minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 59 | 51 | 3 | 1 | 4 |

The target combines primary fallout from the 15 January plume across its successive stages. Rain, wind, tsunami scour and uneven shelter may have removed or concentrated ash. The observations cannot resolve all stages separately. We use 58 island locations from [Kelly et al. (2024)](https://doi.org/10.1007/s00445-024-01744-6) and one western seabed location, the surface layer of [Tahi Moana core TM-6](https://doi.org/10.1029/2024GC011629). The western interpretation is uncertain. Using land alone gives 2.14 km³. We exclude precursor activity, tsunami sands and submarine current deposits. The estimate concerns the bulk fall deposit and excludes the rest of the erupted material.

[Observation atlas and site index](observations/README.md) · [Reported CSV](../../data/inputs/hunga-2022-airfall-reported.csv) · [Fitting CSV](../../data/inputs/hunga-2022-airfall-fitting.csv) · [Field audit and omitted stations](../../data/audits/hunga-2022/README.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 1.15 and 4.04 km³. Integrating coherent draws instead gives a median of 2.92 km³ and a **conditional 95% interval of 1.01–15.8 km³**. These assume the adopted evidence and model. Kelly and colleagues inferred 1.8 km³ from ocean colour on 17 January. They describe this as a minimum because coarse particles sink rapidly. Their calibration shares island observations with this fit. They inferred substantial deposition near the vent, where our survey has no depth measurements.

With equal weight per populated geographic block, the mean negative log score is 0.336. For 51 measurements the score is 0.131 and all fall inside nominal 95% preserved-bed intervals. All three minima also fall within the point intervals. Scoring minima separately as exceedances gives 2.086. In particular, the held-out median preserved depth at HT117 on Nomuka-iki is just 0.93 cm against a provisional minimum of 4 cm. Good coverage on the islands offers little assurance offshore.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Evidence challenges](../../data/audits/hunga-2022/RESULTS.md)

![Bulk volume by distance under alternative field interpretations](../../data/audits/hunga-2022/distance.png)

## Isopachs at three scales

![Hunga airfall with two resolved principal contours around the Tonga islands](results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses about 49,310 km² and all stations. The 2 cm footprint includes 52 stations. The regional maps use generalized shorelines. Use the [island close-ups](observations/README.md#island-detail-indexes) to locate the field sections. The three views share the same stations because the entire survey occupies a narrow distance band. [Contour support](results/wrapped-angular-covariance/support.json.gz)

**Geological review. Defer interpreting the affected feature.** Only fragments of 1 cm show, and 2 cm clips east while enclosing the conditional 1.5 cm ceiling on Tongatapu. The 2 cm loop passes between Tongatapu and thinner beds on ʻEua, while 1 cm clips east and south with only provisional core TM-6 to the west. The 1–2 cm ovals span a 147° northern sampling gap and 1 cm reaches 164 km east despite a 100 km survey radius. Check seabed records along the eastern and southern 1 cm rim and verify how the Neiafu roof dusting was measured.

### Direction and field support

The largest gap between station bearings spans 147.3° clockwise from 260.1°. It accounts for **0.487 km³ (23.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 170 km | 115.5° | 0/51 | 0/3 | 0 | 0 |
| 2 | 102 km | 114.0° | 0/39 | 0/3 | 6 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Area curves showing too few consecutive supported contours for the three thinning laws](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

The multi-segment exponential, power law and Weibull calculations all lack enough consecutive supported contours. We publish the whole-Earth integral alone and leave those estimates blank. [Contour tests](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Calculation record](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
