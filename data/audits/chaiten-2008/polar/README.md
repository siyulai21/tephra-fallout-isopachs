# Chaitén station coordinates and polar distances

Use the published UTM positions for these stations. The other two columns in [Alfano (2011), Tables A3.1 and A3.2, pp. 82–83](https://doi.org/10.13097/archive-ouverte/unige:18489) give azimuth and distance from the vent. Together they describe a largely similar pattern at a different scale. **The printed polar distances are too short by a typical factor of about 1.15 relative to the grid.** A single change of scale cannot explain all of the disagreements. Do not multiply the catalogue coordinates by that factor.

Two readings of the [tables](../../../sources/chaiten-2008/Alfano-thesis-sites.csv) agree in all 69 station names and all 276 numerical entries. One used positioned cells and the other read the page text in order. The author gives zone 18G. The internal check uses the printed metre coordinates directly. It requires no datum conversion, modern vent, eruption model or thickness observation.

## Which description agrees with the mapped sites?

For every station form two complex numbers, with real part east and imaginary part north, in metres. Let $p$ be the printed UTM position and $q=1000r(\sin\theta+i\cos\theta)$ for the tabulated range $r$ in km and azimuth $\theta$ clockwise from north. Fit $p=t+sq$ with one translation $t$ and one scale and rotation $s$. Use the coordinate-wise median of $(p_j-p_i)/(q_j-q_i)$ over distinct vectors, then the coordinate-wise median of the offsets $p_i-sq_i$. The robust fit uses every usable pair. Under literal grid bearings and distances, hold $s=1$ and fit the offset alone.

| Stations used | Scale magnitude | Median error with offset alone | With similarity | On other table with similarity |
|---|---:|---:|---:|---:|
| Both tables, 69 | 1.1493 | 1,178 m | 38 m | — |
| Southeast, 30 | 1.1466 | 600 m | 33 m | 128 m |
| North, 39 | 1.1501 | 446 m | 34 m | 44 m |

The all-site rotation is −0.051° counterclockwise. The estimated origin describes the relationship between columns only. Each independent table reproduces the scale approximately. Re-estimating the transform without each station in turn gives a median error of 39.4 m.

| Station | Error predicting its position from polar values, station withheld | Distance from UTM to registered Figure 1 mark |
|---|---:|---:|
| RA09 | 300 m | 84 m |
| RA08 | 1,577 m | 79 m |
| RM02 | 2,266 m | 35 m |
| F11 | 437 m | 48 m |

These are all the discrepancies above an exploratory 150 m threshold chosen after inspecting the results. The next largest is 115 m. The largest UTM to map distance among all 69 is 170 m. Map symbols cover about 220 m across. This cross-check uses the [registered Figure 1 marks](../figure-sites.csv) prepared before the thesis was recovered. Both published descriptions may rely on common survey records. Agreement identifies the more consistent representation and supplies no independent estimate of GPS error.

## Could rounding alone reconcile the tables?

Distances between pairs eliminate translation and rotation. Suppose each value is rounded to the nearest 0.1 km and 0.1° and each axis to the nearest metre, allowing that full tolerance even for northings printed to 0.1 m. A polar point can move at most $e_i=50+2|q_i|\sin(0.025°)$ metres by the triangle inequality. For a pair set $D=|p_i-p_j|$, $R=|q_i-q_j|$, $E=e_i+e_j$. A common scale must be at least $\max(0,D-\sqrt2)/(R+E)$ and, when $R>E$, at most $(D+\sqrt2)/(R-E)$.

* The unit scale conflicts with 2,289 of 2,346 pairs, including 2,028 of 2,080 after excluding the four flagged positions.
* Even after those exclusions, F20–F27 requires a scale of at least 1.1521, while D19–F20 requires at most 1.1384. The necessary ranges have no common value.

Pairs sharing stations are dependent. The counts describe discrepancies, without an inferential sample size. These bounds test a single planar similarity with specified rounding. They do not distinguish undocumented map measurements, varying reference points or transcription problems in the original. No new coordinates, depth estimates or correction to the underlying geography follow from the scale estimate.

Run `python -m benchmarks.andes_chaiten_polar --verify` for the [station residuals](station-check.csv) and [aggregate checks](diagnostic.json). The first two numeric predictions for each site exclude that site's polar and UTM values when estimating the transform, then apply it to that site's printed polar vector. Deltas are printed UTM minus predicted coordinate.
