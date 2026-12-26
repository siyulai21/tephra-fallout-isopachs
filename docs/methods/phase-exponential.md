# Exponential tails for Steered Phase Shapes

**Research comparison.** Can the area of a thin isopach follow a prescribed exponential while the map retains its turning axis and narrow crest? This test changes spatial predictions and integrated volumes together. It has no input from Regional Reach. [Published maps](regional-flanks.md) retain their existing method.

## Reproduce a fit

From the repository with the package installed, use the [experimental Python interface](../../src/empirical_isopach/models/phase_exponential.py).

```python
from pathlib import Path
from empirical_isopach.core.phases import read_phases
from empirical_isopach.models import phase_exponential
from empirical_isopach.visualization.deposit_integrals import within_cells

table = read_phases(Path("data/inputs/tambora-phases.csv"))
names = ("F1", "F2", "F3", "F4", "F5", "F6", "SU_F5")
fit = phase_exponential.fit(table, names, mode="protected")
print(fit.model.withheld, fit.abstention)
for name, unit in fit.named.items():
    print(name, unit.law and unit.law.screen, within_cells(unit.grid())[0])
if fit.excess:
    print("Unassigned", within_cells(fit.excess.grid())[0])
print("Mapped sum", within_cells(fit.total_grid())[0])
```

For a single survey pass fitting observations and vent latitude to `phase_exponential.fit_single(data, latitude, mode="protected")`. For either API, `fit.logs(xy)` returns natural log cm in `fit.model.names` order, followed by unassigned ash if estimated. `fit.total_log_cm(xy)` sums the column thicknesses. Grid nodes store log₁₀ cm. The default mesh has 193 radii through the antipode and 240 bearings. Set `resolution=(385, 480)` to check sensitivity, including reselection of contours.

## Fit and transform

1. Fit [Steered Phase Shapes](phase-transport.md) with flank thinning, the [narrow crest correction](phase-continuation.md#narrow-plumes) and local observation operators. Passing `None` as the volume explicitly disables the scalar penalty and any remainder. A phase lacking its own spatial support stays unmapped. For Mazama use `split_lobes=("LPU", 67.5, "ELPU", "NLPU")`. The measured lower pumice constrains one sum. Partition its endpoints by fitted shares **only** for the two conditional contour screens.
2. Apply the [catalogue contour selection](wrapped-volume.md#selecting-contours-before-fitting-a-tail) to each component separately. Keep the longest run of five or more quarter-octave ranks with three distinct positions bracketing each side, resolved area, no Earth rim contact and at least half the perimeter in the survey hull. Retry with brackets alone if needed. The complete table is in `unit.screening`. Choose the number of exponential segments by outward rank forecasts. Use the final positive decay rate k.
3. Let z be the original log thickness and x(z) the square root of the area of **all** columns at least that thick. Keep columns at and above the join t₀ unchanged. Else set log thickness to ln(t₀) − k [x(z) − x(ln t₀)]. This [monotone relabeling](../../src/empirical_isopach/thickness_area/continuation.py) preserves the order of nested shapes, including holes and detached patches. A contour at a particular thickness can move. A pre-existing bulge can persist at a different label. The slope can change at the join.
4. Freeze those mapped phases. Recompute the unassigned fit against the transformed background in linear thickness, respecting ranges, limits, minima and complete versus partial sections. Only bounded positive differences establish the excess corridor and screen its ranks. These residuals are conditional on the phase reconstruction. They do not identify co-ignimbrite ash. Apply the same continuation rule to that fit. Sum the maps once. The sum of differently shaped phases need not obey a single exponential.
5. Compare the integrated node map with `law.core_km3 + law.tail_km3`. The latter adds complete columns inside the join to the analytic integral of 2x t₀ exp[−k(x−x₀)] from x₀ to the square root of Earth's area, times 10⁻⁵. The map uses four angular quadrature nodes per cell, exact radial area crossings and a lookup with 2,049 log-thickness knots. Interpolation after relabeling and interpolation before relabeling differ at finite resolution. Direct point predictions use the shape and lookup.

## Four comparisons

| Mode | Join and slope |
|---|---|
| `native` | Locally calibrated control. Keep the original shapes, including their intrinsic thin-bed behavior. No additional radial attenuation or closure. |
| `screened` | Start the fitted exponential at the thinnest selected rank. With no eligible band keep the native map and return no law. This can change predictions at real sites beyond the selected band. |
| `protected` | Delay the join until it is at least as thin as both the analytic and gridded native predictions at every positive direct site. For excess include positive minima when locating the join. Keep the screened rate. With no band, label the scenario **geometry-only** and use the local secant below. |
| `terminal` | Same protection, always use the native slope over the last inward octave in thickness, shortened to half the available log span if necessary. This exploratory secant tests whether the screened slope belongs to a more proximal regime. |

A segment count of zero denotes a model-derived secant. It provides no independent slope estimate. A missing law retains the original field, for example when a protected join meets the rim. The protected modes preserve positive predictions of the component being relabeled. They can still change background thickness at undifferentiated sites, the subsequently fitted excess and the number of eligible residuals. Inspect the excess **before and after** its own transform to distinguish these effects.

## Development evidence on 7f28c468

Use the full catalogue as one-field stress tests and separately use the phase registers. Keep an entire coordinate together, refit after removal and score qualifiers separately. These data informed development.

* Of 59 surveys, 54 pass the component support rule. Thirty-four registers yield 114 named fields and 20 allow an unassigned fit in the protected run. Of these 188 fields, 56 require the geometry-only fallback. Five surveys lack sufficient bounded evidence. Sparse named phases never gain invented measurements.
* For the protected run, the largest relative difference between the gridded component integral and its analytic target is 1.24%. The largest area discrepancy is 1.89% over tested levels below each join (0.1, 0.01, 0.001 and 0.0001 cm and 0.5 and 0.05 times the join). This checks numerical consistency only.
* Compared with native fits, the protected scenario reduces unassigned volume beyond the farthest section radius in 13 of 20 cases. Aira drops from 256 to 43 km³ outside that circle. Ilopango rises from 1.14 to 33.63 km³. The terminal comparison there illustrates the coupling. Native unassigned volume is 9.62 km³. Changing the named maps and refitting excess raises it to 73.60 km³ before its own continuation reduces it to 70.93 km³. A circle and an area rank describe different boundaries. Never treat both volumes as observed.
* On removing the outer quarter by distinct chart radius, mean absolute log error for measured single phases rises from 0.663 to 1.061 with the screened join and 0.869 with protection (659 of 699). For measured totals at ALL or undifferentiated sections with a fitted excess, the corresponding errors are 0.902, 1.578 and 1.356 (333 of 757). Missing predictions are excluded from paired errors. The follow-up terminal variant, motivated by this failure, recovers part of the loss (0.727 on named phases and 1.013 on sections). On single surveys the four errors in the same order are 0.830, 4.014, 2.818 and 1.238 (897 of 954). Treat these as development comparisons.
* The Mount St. Helens 1980 one-field experiment still places five of seven measured beds ≥1 cm at 390–440 km inside the 1 cm contour and encloses two thinner beds there. In the protected run the join is about 0.0053 cm. At ordinary levels ≥0.1 cm across all components the native and protected meshes each have three ≥90° outward turns at 2% of perimeter. Inward turns ≥20° rise from three to eight. Shape preservation at equal area does not guarantee equal flags at standard thicknesses.

Keep these alternatives experimental. Agreement with any separate volume estimate cannot validate thin contours beyond sampling. In particular, micrometre overlays illustrate the extrapolation assumption. Independent distal sections are needed to test it.
