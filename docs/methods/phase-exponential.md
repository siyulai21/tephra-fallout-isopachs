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
fit = phase_exponential.fit(table, names, mode="micro")
print(fit.model.withheld, fit.abstention)
for name, unit in fit.named.items():
    print(name, unit.law and unit.law.screen, within_cells(unit.grid())[0])
if fit.excess:
    print("Unassigned", within_cells(fit.excess.grid())[0])
print("Mapped sum", within_cells(fit.total_grid())[0])
```

For a single survey pass fitting observations and vent latitude to `phase_exponential.fit_single(data, latitude, mode="micro")`. For either API, `fit.logs(xy)` returns natural log cm in `fit.model.names` order, followed by unassigned ash if estimated. `fit.total_log_cm(xy)` sums the column thicknesses. Grid nodes store log₁₀ cm. The default mesh has 193 radii through the antipode and 240 bearings. Set `resolution=(385, 480)` to check sensitivity, including reselection of contours.

## Fit and transform

1. Fit [Steered Phase Shapes](phase-transport.md) with flank thinning, the [narrow crest correction](phase-continuation.md#narrow-plumes) and local observation operators. Passing `None` as the volume explicitly disables the scalar penalty and any remainder. A phase lacking its own spatial support stays unmapped. For Mazama use `split_lobes=("LPU", 67.5, "ELPU", "NLPU")`. The measured lower pumice constrains one sum. Partition its endpoints by fitted shares **only** for the two conditional contour screens.
2. Apply the [catalogue contour selection](wrapped-volume.md#selecting-contours-before-fitting-a-tail) to each component separately. Keep the longest run of five or more quarter-octave ranks with three distinct positions bracketing each side, resolved area, no Earth rim contact and at least half the perimeter in the survey hull. Retry with brackets alone if needed. The complete table is in `unit.screening`. Use the thinnest selected rank as a ceiling on the join. Mark an absent band as geometry-only. The slope in this experiment always comes from the local model geometry.
3. Let z be the original log thickness and x(z) the square root of the area of **all** columns at least that thick. Keep columns at and above the join t₀ unchanged. Else set log thickness to ln(t₀) − k [x(z) − x(ln t₀)]. This [monotone relabeling](../../src/empirical_isopach/thickness_area/continuation.py) preserves the order of nested shapes, including holes and detached patches. A contour at a particular thickness can move. A pre-existing bulge can persist at a different label. The slope can change at the join.
4. Freeze those mapped phases. Recompute the unassigned fit against the transformed background in linear thickness, respecting ranges, limits, minima and complete versus partial sections. Only bounded positive differences establish the excess corridor and screen its ranks. These residuals are conditional on the phase reconstruction. They do not identify co-ignimbrite ash. Apply the same continuation rule to that fit. Sum the maps once. The sum of differently shaped phases need not obey a single exponential.
5. Compare the integrated node map with `law.core_km3 + law.tail_km3`. The latter adds complete columns inside the join to the analytic integral of 2x t₀ exp[−k(x−x₀)] from x₀ to the square root of Earth's area, times 10⁻⁵. The map uses four angular quadrature nodes per cell, exact radial area crossings and a lookup with 2,049 log-thickness knots. Interpolation after relabeling and interpolation before relabeling differ at finite resolution. Direct point predictions use the shape and lookup.

## Where extrapolation starts

Use `mode="native"` for the local control, including the intrinsic shape model's thin-bed behavior. The only new continuation is `mode="micro"`. It places an upper limit of **100 µm (0.01 cm)** on t₀, a sensitivity assumption motivated by the ultra-distal question. It is neither a universal preservation threshold nor evidence that every eruption has exponential fallout at this scale.

* Delay the join through the thinnest analytic and gridded predictions at positive direct sites, including minima and lower range endpoints. For the excess, include positive differences at partial sections here. They can delay the join but cannot establish the corridor. Combining the ceiling, site protection and any screened rank means taking their minimum in cm.
* Estimate k from the positive secant of −ln T against √area over the last inward octave, from 2t₀ to t₀, shortening the step to half the available log span if needed. This is the local thinning rate implied by the fitted shape. No scalar volume, radial taper or prior about co-ignimbrite source fractions enters the continuation.
* Return no law and retain the incoming shape if the join reaches the antipodal rim or a positive slope cannot be resolved. A law preserves positive predictions for the component being relabeled. It can still change the named background at undifferentiated sites. Refitting the residual can change even its inner contours. Check `fit.excess.native` before and `fit.excess.grid()` after its own continuation.

## Development evidence on 7f28c468

These comparisons informed development. For each of the 59 registered inputs test both the single-survey geometry and the separate phase register. Keep every coordinate together, withhold the outer quarter by distinct chart radius, refit all steps and pool absolute natural-log errors on the same eligible measured rows. Exclude abstentions from paired means. Score ranges, upper limits and withheld minima separately as distances to the permitted interval.

| Measurement | Paired / available | Native | Below 100 µm |
|---|---:|---:|---:|
| Named phase, pooled branches counted once | 659 / 699 | 0.6628 | 0.6639 |
| Section with ALL or undifferentiated evidence and a mapped excess | 333 / 757 | 0.9018 | 0.9016 |
| Single-field survey | 897 / 954 | 0.8296 | 0.8533 |

**Scope and precision.** Fifty-four surveys pass direct support. Five lack sufficient bounded evidence. Thirty-four registers yield 114 named fields and 20 also support an excess. Of 188 fields, 183 take a law, 56 relying on shape alone without an eligible rank band. Five proposed joins touch the rim (Millennium, Aira, Taupō and Campanian surveys and Aira excess). Across the continued fields the maximum relative integral discrepancy is below 0.05%. The maximum area error is below 0.65% over tested levels below each join (0.1, 0.01, 0.001 and 0.0001 cm and 0.5 and 0.05 times the join).

**Geological review.** On the three standard scales the 1980 Mount St. Helens survey retains the narrow distal corridor. Five of seven measured beds ≥1 cm at 390–440 km stay enclosed at 1 cm, as do two thinner beds. The join is 0.0053 cm. Across all components, both meshes resolve 1,676 of 1,678 levels at ≥0.1 cm. At 2% of perimeter each has three ≥90° outward turns (St. Helens, Millennium excess, Askja D) and three ≥20° inward turns (Campanian and Shikotsu excess). Across 1, 10 and 100 µm, closed resolved contours increase from 495 to 508 of 564. Retain the open edges and bends as warnings. A resolved loop can still be unsupported.

**Volume sensitivity.** The median absolute relative change in unassigned volume is 1.38%. The closest comparison with a previous closure target is only a diagnostic. Across the 19 positive remainders the mean absolute log-volume difference falls from 0.711 to 0.681. Aira still has about 256 km³ of extrapolated excess beyond its most distant section. Thin-end consistency alone leaves the underlying discrepancy largely unresolved.

**Rejected wider extrapolations.** Starting immediately at the thinnest screened contour and fitting the catalogue's segmented exponential worsened outer named-phase error to 1.061. Protecting fitted positive sites reduced that error to 0.869, and a local terminal slope gave 0.727. The corresponding measured section errors were 1.578, 1.356 and 1.013. At Ilopango, replacing named tails and refitting the unassigned component with a local slope lifted its volume from 9.62 to 73.60 km³ before its own continuation reduced it to 70.93 km³. These broader joins are excluded from the implementation.

Keep the micrometre continuation experimental. It provides finite-area shape and volume diagnostics at a small prediction cost. Independent distal constraints are needed before adopting it for published products.
