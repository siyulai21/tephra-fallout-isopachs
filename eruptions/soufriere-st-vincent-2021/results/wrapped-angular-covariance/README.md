# La Soufrière, St Vincent, April 2021 · Wrapped angular covariance

**Eruption age** 9–22 April 2021 CE · **Mapped fallout** Preserved U1–U7 fallout with early-unit minima. [Dating reference](https://doi.org/10.1144/SP539-2022-292)

The whole-Earth median thickness map integrates to **0.0301 km³** of bulk airfall. The integrals of the pointwise 25th and 75th percentile maps are **0.0202–0.0478 km³**. Coherent whole-deposit draws give a conditional 95% interval of **0.0161–0.255 km³**.

![Median thickness isopachs at proximal, intermediate and full-deposit scales](deposit.png)

Solid isopachs show median thickness in centimetres. Contours carry numbers where there is room between observation symbols and neighboring lines. Circles show point thicknesses, including fitted minima. Downward triangles show upper limits, and squares show ranges. Marker fills use the plotted contour breaks across all three frames. Ranges use their lower endpoint for colour. The 1 cm outline encloses 67 of 73 accepted records. The 16 cm innermost level encloses the vent and 12 modeled records in the same footprint. The volume integral includes thinner fallout beyond the plotted footprint. [Complete contour support audit](support.json.gz)

[Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral and rendering record](deposit.json)

## Thickness–area extrapolations

![Thickness versus square root of area and bulk fallout volumes](volume-methods/thickness-area.png)

[Four bulk volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Volume calculation details](volume-methods/volume-methods.json)

## Direction and field support

The largest gap between station bearings spans 115.2° clockwise from 263.6°. It accounts for **0.00588 km³ (19.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.3 km | 73.5° | 2/23 | 1/46 | 1 | 0 |
| 2 | 13 km | 72.0° | 4/19 | 1/42 | 0 | 0 |
| 4 | 9.46 km | 72.0° | 4/12 | 0/39 | 2 | 0 |
| 8 | 6.45 km | 72.0° | 2/7 | 3/21 | 0 | 0 |
| 16 | 3.65 km | 73.5° | 0/1 | 0/9 | 0 | 0 |

## Geographic validation

The equal-block geographic negative log score is 0.758. For the 95% preserved-bed intervals, mean coverage is 98.6% for held-out point records. Each geographic block with point records has equal weight in this mean. Point records include any reported minima fitted at their lower bounds.

[Fit and numerical checks](report.json) · [Held-out predictions](heldout.csv.gz) · [Site fits](measured-sites.csv.gz) · [Archive predictions](archive-probes.json) · [Artifact checksums](artifacts.json)
