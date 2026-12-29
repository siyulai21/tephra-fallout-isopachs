# Does a long lobe have support along its length?

**Draft only.** The [directional trial](#thin-only-beyond-the-surveyed-front) is the latest comparison. Production estimates are unchanged.

**Initial experiment on [3e0fef8](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3e0fef8fe54666f1d266177a14b17a8d844f5bc1). Keep the published SPS reconstruction.** At Laacher See the unassigned field reaches 1,321 km at its 0.3665 cm join. The farthest inferred positive residual projects only 526 km along that bearing. Of the published 33.93 km³, 28.01 lies inside the join and 5.92 outside. The unsupported reach already affects the mapped core. Changing the external exponential alone cannot explain a several-fold difference here.

## A continuous directional requirement

Start with the [ordinary SPS support band](supported-isopachs.md). At each candidate thickness use the native superlevel area A and the outermost crossing r on each equal-area chart bearing. Let p be the largest projection of any component training position onto that bearing, including zero for the vent. Require, on every bearing with a crossing,

$$ r-p \leq \frac{A}{\pi r}, \qquad \frac{p}{r} \geq 1-\frac{A}{\pi r^2}. $$

These are equivalent. The allowance is the half-width of a centered ellipse of area A and long radius r. For a vent-centered circle the extra requirement vanishes. For a centered 3:1 ellipse the stations must reach at least two thirds of the long radius in projection, and for 5:1 they must reach four fifths. A transverse station contributes little. An oblique station can still count. Displacement from the vent also matters. The limiting direction can turn with thickness.

One half-width is a geometric hypothesis. A coastline, preservation boundary or a genuinely unmeasured distal deposit can all produce short projections. There is no inferred zero, wind observation, eruption-specific threshold or target volume. For an unassigned component the positions come from the inferred positive residuals. Complete sections without excess still enter the preceding joint fit.

Search inward on the existing connected quarter-octave ranks. Bracket the first change of sign of the largest excess reach and solve between ranks in log thickness. Keep one full octave for fitting. Mark a move that exhausts this range with a positive gap as `limited`. Sparse and one-sided tiers, five-rank bands and failed area checks retain their original continuation. The projection requirement varies continuously with elongation. Rank eligibility, a switch of connected band or a topological change can still cause jumps. The exported remaining gap uses refined area quadrature.

## Separate the join from the slope

For the first two variants freeze the native SPS fields, sparse-bed assignments, offsets and calibration reference. Apply the experiment after fitting, independently to each single field, named component and remainder. Sum the transformed thicknesses and volumes once. The two choices share the same join.

* **Geometry** fits an anchored line in log thickness against square root of area, with up to nine equally spaced log levels spanning up to two octaves inward. The [segmented exponential](steered-single-field.md) sets both the thinner contour areas and the volume beyond the join.
* **Conditioned** permits a newly steeper initial slope to relax toward its original rate. Minimize the component's robust observation loss outside the new join with the existing bounds, log offset and one total weight per distinct position. Add a quadratic penalty on log rate centered on the geometry fit with scale log(√2), the segment stretch. This is a regularization choice. Flatter refits remain uncorrected. Reusing inferred residuals does not provide independent phase evidence.

Run in separate empty directories from a checkout with the package installed.

```sh
python -m empirical_isopach.cli sections laacher-see --output reference
python -m empirical_isopach.cli sections laacher-see --axial-support geometry --output width
python -m empirical_isopach.cli sections laacher-see --axial-support conditioned --output conditioned
python -m empirical_isopach.cli sections laacher-see --axial-support weighted --output weighted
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

## Follow-up on the same draft

The first alternatives move the entire continuation even if only a small tip lacks support. A trial contraction of the interval between joins still hurt Askja and Mount St. Helens. The follow-up `--axial-support weighted` keeps the published curve when the gap remains unresolved. For a resolved shift it uses two continuous quantities.

1. At the published join, solve for the maximum permitted radius on each bearing, $b=(p+\sqrt{p^2+4A/\pi})/2$. The fraction of the radial envelope outside that limit is $U=\sum(r^2-b^2)_+/\sum r^2$. This is a measure of exposure to extrapolation. A detached patch or hole can make the envelope larger than the deposit.
2. The regular segmented law stretches successive length scales by √2 per fourfold decrease in thickness. At the earlier join $t_1$ compare its local geometric rate $k_1$ to the smooth envelope of the published rate $k_0$ at $t_0$. Set $w=U[1-(k_0(t_1/t_0)^{1/4}/k_1)^2]_+$. The square compares areas associated with the two thinning lengths. This weight expresses a modeling choice.

Keep native SPS inside the earlier join. At each common square root of area outside it, average published and conditioned **log thickness** with weights $1-w$ and $w$. Use native inverse-area knots between the joins and the union of exponential breakpoints through the finite Earth limit. Integrate each segment analytically and invert the same curve for the maps. Never average the two volumes. The export includes distances from the earlier join in square-root-area units, the corresponding natural-log drops and the first segment rate.

### Does the change survive a different prediction test?

The original development comparisons improve slightly in all six pooled means. The largest deterioration in any eruption mean falls from 0.2086 with conditioning to 0.0344 with weighting (Kelud, 35 distal sections). The Kurile Lake and Askja distal joint errors become 0.6045 and 0.2105. A further test holds out all locations from the 87.5th percentile of distinct radii outward, including ties. This test overlaps the distal quarter and uses the same eruptions. The weights were set before scoring it.

| Mean absolute log error | Weighted blocks | Weighted outer quarter | Outer eighth, published → weighted | Scored / eligible eighth |
|---|---:|---:|---:|---:|
| Single | 0.63846 | 1.08591 | 1.06658 → 1.06765 | 1,135 / 1,151 |
| Joint | 0.59339 | 1.14019 | 1.32481 → 1.32512 | 827 / 1,151 |
| Packages | 0.79237 | 0.72384 | 0.77476 → 0.77486 | 319 / 353 |

All three new pooled losses rise slightly. At Upper Scoriae 1 the model already underpredicts all six outermost sections and the single-field error rises from 4.3744 to 4.5030. Calbuco single rises from 1.0118 to 1.0759 over 35. Separately, [Nisyros Lower Pumice](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8935fd5517a6645c3b638d361f2075146cc96a9f) triggers no change in the full fit or any of its six holdouts. It supplies no test of an active correction.

### Map and integration checks

Weighting changes 49 individual fields in 34 eruptions. Including sums and subtotals gives 81 affected maps. I compared the near-vent view, station extent, displayed contours and thin continuation. Every one of the 459 tested individual contours formed a single loop enclosing the vent. The 458 matched levels retained the same 35 sharp-turn flags. The extra level added none. No displayed footprint lost more than one row. Analytic volumes and quadrature of the affected individual fields agree within six parts per million. These checks address shape and numerical consistency. Smooth lobes can still extend well past the data.

### Where the volume lies

Hold the original tip direction fixed. In the vent-centered equal-area chart, integrate beyond the perpendicular line through the farthest projected component site. Intersect each radial cell with that half-plane before quadrature. This region can include part of the mapped core and exclude part of the exponential tail. Its volume is a sensitivity diagnostic. There is no evidence that all of it must be removed.

| Field | Station projection (km) | Published beyond (km³) | Weighted beyond (km³) | Weighted whole field (km³) | 0.5 cm tip, published → weighted (km) |
|---|---:|---:|---:|---:|---:|
| Laacher See unassigned | 526 | 7.56 | 7.45 | 33.81 | 1,058 → 1,053 |
| Glacier Peak G single | 696 | 55.21 | 52.85 | 68.29 | 2,485 → 2,427 |
| Novarupta 1912 unassigned | 424 | 31.00 | 27.04 | 42.51 | 2,278 → 2,094 |

At Laacher See using all sections moves the line to 722 km and leaves 6.31 km³ of published unassigned ash beyond it. At the other two eruptions the line stays fixed. At Glacier Peak G the weighted estimate still places 77% of its volume ahead of every site. **Keep the experiment in draft.** It reduces the largest initial prediction failures while leaving substantial volume unconstrained. A more defensible selection would need evidence about sampling opportunity along the lobe and how the axis thins relative to the flanks.

## Thin only beyond the surveyed front

The previous alternatives move a whole contour when a single sector is weak. The **directional** experiment uses the earlier supported contour as a check, keeps the original join thickness and shortens the unsupported tip. It applies separately to a single field, each named component and any residual or pooled field after calibration. Offsets, phase assignments and the calibration reference stay fixed. Run e.g.

```sh
python -m empirical_isopach.cli sections novarupta-1912 --axial-support directional --output trial
```

**Evidence required.** Require a resolved crossing under the width rule above. Estimate a unit direction from the centroid of the additional radial envelope between the join thickness $t$ and the next thicker quarter octave. A symmetric ring has no direction. In the vent-centered equal-area chart, write $s,y,r$ for forward, transverse and radial distance. Let $R$ be the forward projection of the contour tip along this direction, $p$ the greatest site projection, $w=A/(\pi R)$ the equivalent half-width, $D=R-p$ and $f$ the original volume fraction outside the join. Require $R>p>0$.

Use the lower and upper endpoints $L,U$ of the component evidence before applying the common log offset. A measurement has coincident endpoints. A missing lower or upper bound contributes no thick or thin evidence respectively. Write $[x]_0^1$ for clipping to the unit interval. Evaluate two distances, giving a full vote at one octave of contrast.

$$ I=\max_i [\log_2(L_i/t)]_0^1(s_i-\sqrt{y_i^2+w^2})_+,\qquad O=\max_i [\log_2(t/U_i)]_0^1(r_i-p)_+. $$

$I$ needs thick evidence along the axis. $O$ needs a thinner site farther out radially than the entire survey reaches in projection. A sparse survey ending everywhere together supplies no such contrast. Inferred positive residuals are conditional evidence. The gain is zero until $E=fD\min(I,O,(D-w)_+)/w^2$ exceeds one, then $g=1-1/E$. This is a dimensionless prior on unsupported extension. The thresholds and transition scale were explored on these data.

**Change to the field.** Let $q=(r+s)/2$ and $F=\max_i q_i$. The parabola $q=F$ encloses all component positions and opens away from the growing tip. Subtract $(1+z^4)^{1/4}-1$ from native natural-log thickness, with $z=g[\max(0,\cos\theta)]^2(q-F)_+/(2w)$ and $\theta$ measured from the growth axis. Project the radial increment onto the growth direction and the correction back onto the bearing. This suppresses the penalty sideways and behind the vent. This matches value, slope and curvature at the boundary and approaches linear log thinning far outside. Using a full diameter and fourth power reduces sensitivity close to the last site. An earlier quadratic transition increased Novarupta's forward joint error by 0.052. The rule acts on grid nodes, so interpolation across the boundary and changes to area ranks can still affect station predictions.

**Map and volume.** Recompute the actual areas and segmented continuation. Retain the original field if the reselected join thickness changes or the fit fails. A plain refit increased the reverse 0.1 cm extent at Glacier Peak G from 175 to 310 km in an earlier trial. To prevent this redistribution, take the smaller of the published and refitted log-thickness conversions at each common native log level. Include both sets of area knots, segment boundaries and intersections. Express that envelope as linear segments in the new square root of area. Use the same profile for analytic integration to the Earth cap and contour inversion. Sum final fields once. The nominal thickness at the join stays fixed even though the enclosed area can shrink.

### Development checks on [2c4600d](https://github.com/siyulai21/tephra-fallout-isopachs/tree/2c4600d2312a829be41b7a434a313043324f39bc)

| Bulk volume (km³) | Published | Directional | Beyond original station plane (km³) | 0.5 cm tip (km) |
|---|---:|---:|---:|---:|
| Glacier Peak G single | 70.91 | 41.70 | 55.21 → 26.01 | 2,485 → 1,727 |
| Novarupta single | 31.90 | 25.62 | — | 1,633 → 1,312 |
| Novarupta unassigned | 46.96 | 29.92 | 31.00 → 13.96 | 2,278 → 1,372 |
| Novarupta joint | 48.56 | 31.52 | — | — |
| Sakurajima Satsuma joint | 7.49 | 7.19 | — | — |
| Laacher See unassigned | 33.93 | 33.93 | 7.56 → 7.56 | 1,058 → 1,058 |

The plane uses the original longest bearing defined above, independently of the growth direction. Novarupta's named subtotal stays at 1.60 km³. Only four of 285 fields change in 104 full fits, including Satsuma's unassigned component. Laacher See's farthest inferred residual is almost axial (527 km) and exceeds the join thickness. No thinner residual extends beyond that projection. Farther partial sections such as LST-018 and LST-434 cannot cap the remaining fallout. Keep its unsupported reach visible as a limitation.

**How selective is it?** Of 285 fields, 94 have an eligible width gap, 78 resolve it while retaining a slope octave, 75 have a positive forward overrun and 33 have both thickness contrasts and more than one width of overrun. Four exceed unit exposure. The three Glacier Peak G and Novarupta values range from 1.84 to 2.64. Satsuma unassigned has 1.16. The highest inactive value is 0.43. The gap between these values does not establish an optimal cutoff. The cases motivating the rule dominate its active sample.

**Prediction.** Refit 1,159 overlapping training splits at 161 × 240. Alongside the blocks, distal quarter and eighth, withhold one in five positions by seeded permutation, each occupied 90° quadrant starting at 22.5°, and the outer quarter of positions in the most populated 90° sector (centers every 10°). Select sectors by position alone. Keep repeated positions together. Four additional quadrant masks left no training data. These are development tests, including tests used to choose the transition.

The largest pooled increase in mean absolute log error was 0.00000099 (joint forward, 1,202 of 1,699 eligible). Novarupta forward joint error increased from 0.623086 to 0.623148 over 19 sections. The largest single increase was 0.00459. Only 11 of 53,332 scored comparisons changed by more than 10⁻⁷. Package errors were unchanged. Most withheld observations cannot distinguish these extrapolations.

**Station sensitivity.** In another 54 tests on these four eruptions at 289 × 480, remove the nearest position and the five most distant positions one at a time, then the outermost tenth in projection along each of eight compass bearings. Skip duplicate masks. Without angular weighting, withholding Novarupta’s northeastern edge raised joint error by 0.0325. This motivated the squared forward cosine. With that change the worst increase is 0.00081 (0.56556 to 0.56637 over 14 sections). These overlapping tests informed development too.

**Maps.** Review the near vent, stations, full displayed footprint and thin continuation through 0.1 cm for every changed map and sum. All 42 checked individual contours remained single loops enclosing the vent. The existing 32 cm Novarupta unassigned turn flag remains. No extra sharp flags or losses in counts inside displayed footprints appeared. The thinner contours are rounder at the tip. Across 61 levels and three grid resolutions no tested bearing expanded beyond numerical precision. At 289 × 480, analytic and quadrature volumes agree to one part per million for the affected components.

**Decision.** Keep this as an opt-in experiment. The broad reach beyond the last sites remains uncertain. Removing G09-136 or G09-116-ALL alone switches off the correction, yielding 65.56 or 89.73 km³ for Glacier Peak G after refitting. The former removes a thin flank constraint. The latter leaves five bracketed ranks, too few to move the join while retaining a full slope octave. At Glacier Peak G, 62% of the revised estimate still lies beyond the station plane. A more stable estimate needs additional constraints on the supported thinning trend or a way to propagate uncertain station coverage. Neither crater size nor a published volume entered fitting.
