# Mount Tambora eruption · Wrapped angular covariance

**Eruption age** April 1815 CE · **Mapped fallout** Preserved fallout sequence including basal F-1. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=264040)

The whole-Earth median thickness map integrates to **52.2 km³** of bulk airfall. The integrals of the pointwise 25th and 75th percentile maps are **34.1–81.9 km³**. Coherent whole-deposit draws give a conditional 95% interval of **35.8–146 km³**.

![Median thickness isopachs at proximal, intermediate and full-deposit scales](deposit.png)

Solid isopachs show median thickness in centimetres. Contours carry numbers where there is room between observation symbols and neighboring lines. Circles show point thicknesses, including fitted minima. Downward triangles show upper limits, and squares show ranges. Marker fills use the plotted contour breaks across all three frames. Ranges use their lower endpoint for colour. The 2 cm outline encloses 67 of 68 accepted records. The 16 cm innermost level encloses the vent and 46 modeled records in the same footprint. The volume integral includes thinner fallout beyond the plotted footprint. [Complete contour support audit](support.json.gz)

[Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral and rendering record](deposit.json)

## Thickness–area extrapolations

![Thickness versus square root of area and bulk fallout volumes](volume-methods/thickness-area.png)

[Four bulk volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Volume calculation details](volume-methods/volume-methods.json)

## Direction and field support

The largest gap between station bearings spans 50.8° clockwise from 162.7°. It accounts for **5.15 km³ (9.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 605 km | 267.0° | 0/12 | 0/53 | 0 | 0 |
| 4 | 465 km | 268.5° | 4/8 | 0/52 | 1 | 0 |
| 8 | 337 km | 268.5° | 1/3 | 0/43 | 0 | 1 |
| 16 | 197 km | 270.0° | 1/2 | 0/29 | 0 | 1 |

## Geographic validation

The equal-block geographic negative log score is 1.311. For the 95% preserved-bed intervals, mean coverage is 94.0% for held-out point records. Each geographic block with point records has equal weight in this mean. Point records include any reported minima fitted at their lower bounds.

[Fit and numerical checks](report.json) · [Held-out predictions](heldout.csv.gz) · [Site fits](measured-sites.csv.gz) · [Archive predictions](archive-probes.json) · [Artifact checksums](artifacts.json)
