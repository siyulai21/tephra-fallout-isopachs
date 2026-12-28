# Reading contour support

Two screens answer different questions. Both use the same fitted field. These signed survey diagnostics use the reported threshold. In [section SPS](section-evidence.md) a minimum can support the thick side of a rank extension and cannot prove the thin side. [Observation rules](reported-minimum-fitting.md)

| File in a case result | Question | Evidence |
|---|---|---|
| `support.json.gz` | Can a complete local band survive geographic deletions? | Whole perimeters, component and hole brackets, local gaps, grid refinement and four geographic deletions |
| `volume-methods/contour-selection.csv` | Which area ranks can constrain the thinning laws? | Distinct stations and row IDs on both sides, area refinement, Earth rim and perimeter fraction inside the survey hull |

The [local audit](../../src/empirical_isopach/contour_support.py) builds a [mesh](../../src/empirical_isopach/support.py) and counts brackets using only observations fitted as points. Ranges and upper limits inform the field but supply no stations to those two checks. Each policy records failures by level and tests consecutive levels, with intermediate checks. An optional continuation needs at least three contours spanning a factor of two. The audit reports geometric sensitivities. It supplies neither crossing probabilities nor a preferred global volume.

The [rank table](../../src/empirical_isopach/thickness_area/contours.py) can count ranges and upper limits when their endpoints establish a side consistent with the mapped thickness. It uses all modeled locations for the hull. A contiguous run can qualify even when the local audit selects no band. A hull may span large unsampled gaps. Check the selected screen, fraction of volume beyond the outer anchor and infinite-plane divergence flag alongside the finite Earth integral. [Rank selection and tail rules](wrapped-volume.md#selecting-contours-before-fitting-a-tail) · [Reading all four volumes](../OUTPUTS.md#thicknessarea-extrapolations)
