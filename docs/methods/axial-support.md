# Does a long lobe have support along its length?

**Development experiment on [3e0fef8](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3e0fef8fe54666f1d266177a14b17a8d844f5bc1). Keep the published SPS reconstruction.** At Laacher See the unassigned field reaches 1,321 km at its 0.3665 cm join. The farthest inferred positive residual projects only 526 km along that bearing. Of the published 33.93 km³, 28.01 lies inside the join and 5.92 outside. The unsupported reach already affects the mapped core. Changing the external exponential alone cannot explain a several-fold difference here.

## A continuous directional requirement

Start with the [ordinary SPS support band](supported-isopachs.md). At each candidate thickness use the native superlevel area A and the outermost crossing r on each equal-area chart bearing. Let p be the largest projection of any component training position onto that bearing, including zero for the vent. Require, on every bearing with a crossing,

$$ r-p \leq \frac{A}{\pi r}, \qquad \frac{p}{r} \geq 1-\frac{A}{\pi r^2}. $$

These are equivalent. The allowance is the half-width of a centered ellipse of area A and long radius r. For a vent-centered circle the extra requirement vanishes. For a centered 3:1 ellipse the stations must reach at least two thirds of the long radius in projection, and for 5:1 they must reach four fifths. A transverse station contributes little. An oblique station can still count. Displacement from the vent also matters. The limiting direction can turn with thickness.

One half-width is a geometric hypothesis. A coastline, preservation boundary or a genuinely unmeasured distal deposit can all produce short projections. There is no inferred zero, wind observation, eruption-specific threshold or target volume. For an unassigned component the positions come from the inferred positive residuals. Complete sections without excess still enter the preceding joint fit.

Search inward on the existing connected quarter-octave ranks. Bracket the first change of sign of the largest excess reach and solve between ranks in log thickness. Keep one full octave for fitting. Mark a move that exhausts this range with a positive gap as `limited`. Sparse and one-sided tiers, five-rank bands and failed area checks retain their original continuation. The projection requirement varies continuously with elongation. Rank eligibility, a switch of connected band or a topological change can still cause jumps. The exported remaining gap uses refined area quadrature.

## Separate the join from the slope

Freeze the native SPS fields, sparse-bed assignments, offsets and calibration reference. Apply the experiment after fitting, independently to each single field, named component and remainder. Sum the transformed thicknesses and volumes once. The two choices share the same join.

* **Geometry** fits an anchored line in log thickness against square root of area, with up to nine equally spaced log levels spanning up to two octaves inward. The [segmented exponential](steered-single-field.md) sets both the thinner contour areas and the volume beyond the join.
* **Conditioned** permits a newly steeper initial slope to relax toward its original rate. Minimize the component's robust observation loss outside the new join with the existing bounds, log offset and one total weight per distinct position. Add a quadratic penalty on log rate centered on the geometry fit with scale log(√2), the segment stretch. This is a regularization choice. Flatter refits remain uncorrected. Reusing inferred residuals does not provide independent phase evidence.

Run in separate empty directories from a checkout with the package installed.

```sh
python -m empirical_isopach.cli sections laacher-see --output reference
python -m empirical_isopach.cli sections laacher-see --axial-support geometry --output width
python -m empirical_isopach.cli sections laacher-see --axial-support conditioned --output conditioned
```

Inspect `fields.json` under `experiment.changed_fields` for scaled joins, gaps, shifts in quarter-octaves and rates per km. The original calibration decisions precede this change. Sparse-bed budgets describe the resulting fields.

## Results and decision

Of 282 component and single fields across 103 eruptions, 94 moved in 54 eruptions. Sixteen reached the inward limit with an unresolved gap. All 103 reference single volumes and 51 joint sums matched the catalogue to rounding. Numerical quadrature of the projected field agreed with the analytic volumes within five parts per million across the 94 affected fields and all three versions.

| Field | Published / new join (cm) | Tip reach at those joins (km) | Published (km³) | Geometry (km³) | Conditioned (km³) |
|---|---:|---:|---:|---:|---:|
| Laacher See unassigned | 0.3665 / 1.1982 | 1,321 / 614 | 33.93 | 26.52 | 33.51 |
| Glacier Peak G single | 1.1892 / 1.6724 | 1,405 / 796 | 70.91 | 41.88 | 52.04 |
| Novarupta 1912 unassigned | 1.1742 / 5.6648 | 1,541 / 459 | 46.96 | 16.91 | 37.13 |

The join columns compare **different thicknesses**. At a fixed 0.5 cm, Laacher See's unassigned reach is 1,058 / 776 / 1,044 km in table order. The two new slopes put 2.22 and 9.21 km³ outside the very same 1.1982 cm line. Joint sums are 36.69 / 29.29 / 36.27 km³ at Laacher See and 48.56 / 18.51 / 38.72 km³ at Novarupta. Omitting the nearest Glacier Peak G position (G09-116-ALL) gives 89.73 km³ under all three options. A precise join cannot repair that sensitivity to proximal coverage.

Use `surveys.primary` for each registered table, the four location blocks and the separate outer quarter of unique radii in `surveys.folds`. Refit each training register at 161 × 240, then apply each continuation to the same fitted components. Full fits use 289 × 480. Score `validation.records` by mean absolute natural-log distance from the reported value or allowed interval, including one-sided bounds. Rows are pooled within each design. Availability is identical across alternatives. These 515 overlapping holdouts are development comparisons.

| Held out | Scored / eligible | Published | Geometry | Conditioned |
|---|---:|---:|---:|---:|
| Single, blocks | 8,911 / 8,986 | 0.6391 | 0.6625 | 0.6294 |
| Single, distal | 2,197 / 2,252 | 1.0875 | 1.1813 | 1.0492 |
| Joint, blocks | 6,136 / 8,986 | 0.5936 | 0.6046 | 0.5848 |
| Joint, distal | 1,620 / 2,252 | 1.1410 | 1.1787 | 1.0991 |
| Attributed packages, blocks | 5,421 / 6,774 | 0.7926 | 0.8034 | 0.7894 |
| Attributed packages, distal | 886 / 953 | 0.7239 | 0.7433 | 0.7082 |

**Prediction.** Decline the geometry-only rule. All six means worsen. Defer the conditioned rule despite six better averages. With the distal quarter withheld, Kurile Lake joint loss rises from 0.6045 to 0.8131 over 24 sections. Its unassigned join exhausts the band and the refitted slope flattens, *increasing* the tail. Askja 1875 goes from 0.1887 to 0.3391 over 47 sections with a slope that remains too steep. These are errors on withheld thicknesses. Neither test identifies the true volume beyond all observations.

The conditioned fit improves distal joint error in 24 of the 51 scored eruptions, leaves 11 unchanged within 10⁻⁷ and worsens 16. Laacher See improves from 0.3415 to 0.3070. Novarupta changes from 1.3168 to 1.3208. Glacier Peak G single changes from 0.4543 to 0.4561. Larger single-field regressions include Kelud 2014 (0.8258 to 0.9294) and Aso-4 (0.8949 to 0.9938). No eruption received a special rule.

**Geometry and geology.** Check displayed levels plus 0.1, 0.25, 0.5 and 1 cm where present. For the 94 affected fields at matched levels neither variant adds a flagged contour under a 45° inward or 90° outward turn check at 1%, 2% and 5% of perimeter. All tested individual contours are single vent-enclosing loops. Existing sharp turns remain. Smooth geometry alone misses the retreat at Makushin Driftwood, where the width rule reduces the rows inside the displayed footprint from 83/85 to 61/85. The conditioned fit recovers 85/85. The next test needs independent evidence on distal sampling opportunity and a joint test of the support boundary and slope. Keep both options experimental.
