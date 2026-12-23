# Joint reconstruction from phase and whole-deposit observations

**Development method.** The published reconstruction remains [Angular Reach + gap thinning](gap-thinning.md). Here a phase means a traceable, non-overlapping package of primary fallout. Delayed settling can give it different boundaries from an eruptive pulse. The sum represents the whole eruption only if the declared partition covers the whole target. Shape review applies to **each phase**. A sum of individually plausible fields can have several axes.

For a suspected package with few or no separate measurements, see [inferring a missing fall from sums](latent-fall.md).

## Run a reconstruction

Use the [phase register](../NEW_ERUPTION.md#phase-table-columns) by catalogue slug or give a reviewed CSV following [the template](../../templates/phases.csv). Declare all the units covered by ALL. Resolve aliases, overlapping sources, incomplete sections and alternative observations in the field audit first. Never concatenate a survey with its component table. The ordinary `fit` command accepts a register of standalone totals only (verified ALL or undifferentiated, one row per section). Use `joint` for named components. The commands never append a companion to a published survey.

```sh
tephra-isopachs joint vesuvius-pollena-472 --phases 472_PRIM 472_ASH \
  --exclude DV472-146-E --output results/pollena-lake
tephra-isopachs joint spurr-1992 --phases Jun Aug Sep \
  --output results/spurr-dates
```

At Pollena the exclusion keeps Pozzonuovo US2 in place of the alternative US1. For a separate sensitivity add `--minimum-section AEC-T5b --minimum-section LGM-BDEJ` and use a fresh output. This treats two disjoint beds at Trench 5b as at least 26 cm and a lake bed as at least 3.5 cm, conditional on primary deposition and no focusing. The baths share a proxy position with the theatre but contribute nothing in this scenario. At Spurr the five-centimetre preserved bed constrains the sum. Use `--no-undifferentiated-as-total` to compare with the three independent fields.

### What can change one phase?

| Register evidence | Effect on a phase |
|---|---|
| Certain A | Fits the geometry and base thickness of A. A blank for B says nothing about B. |
| Certain A+B | Jointly adjusts the selected fields through their predicted sum at this location. |
| `ALL` with `cumulative_all`, including unknown or ambiguous attribution | Constrains the full sum once. The observed thickness, limit or range gives no phase shares. |
| Explicit alternatives such as A or A+B, written `A\|A+B` | One likelihood averaged over the listed interpretations with equal initial weights. The conditional weights describe this model, with no independent stratigraphic authority. |
| Unknown named subset or ambiguous local unit without alternatives | Retained as unresolved by default, even if the observed bed itself is complete. |
| Standalone `undifferentiated` bed (default) | One event for the sum of all declared phases, conditional on preservation. Keep the original measurement, minimum, range or ceiling. |
| Explicitly audited unresolved primary beds within one `--minimum-section` | Sum only the lower endpoints within this physical section once as a whole-deposit minimum. This option asserts disjointness and event attribution. Never apply it to potentially overlapping beds or different localities. |

[Observation handling](../../src/empirical_isopach/core/phases.py) aligns evidence IDs after the spatial sort, checks section positions, rejects overlapping phase operators within a section and preserves the source checksum. No nearest-site joins. Fit [reported minima at threshold](reported-minimum-fitting.md), retain upper and interval events, and evaluate withheld minima separately as exceedances. The phase table cannot establish that a sequence is exhaustive or that two IDs are distinct physical exposures.

### Whole beds by default

At Pollena, the 3.5 cm lake bed constrains the full sum once. To omit it for a sensitivity test, run

```sh
tephra-isopachs joint vesuvius-pollena-472 --phases 472_PRIM 472_ASH \
  --exclude DV472-146-E --no-undifferentiated-as-total --output results/pollena-resolved
```

The default selects literal `Phases=undifferentiated` in distal or subset rows. The previous positive flag still works. **Exclude known partial packages first.** Other uncertain names and explicit alternatives keep their own interpretation. An audited `--minimum-section` takes precedence. Never drop a neighbouring row to turn a component into a total. The command rejects such exclusions. Keep original source classifications. The assumption does not establish completeness.

`review.json` records assumed IDs in `assumed_totals` and their original measurement, limit or range in `assumed_total_constraints`. On the sum map coloured symbols represent totals. Circles include minima fitted at threshold, squares show range lower endpoints and downward triangles show upper limits. Grey dots locate other constraints.

### A known total with uncertain phase attribution

`SequenceScope` identifies the material measured. `ThicknessCompleteness` describes that measurement. An uncertain phase correlation leaves a verified cumulative measurement usable. In [Oldoinyo Lengai](../../data/audits/oldoinyo-lengai-2007/README.md), all 19 ambiguous cumulative logs match the published section entries, including 17 measurements and two ranges. The survey already includes them. The joint reader now retains them when selecting these cumulative records from the companion. Keep the other 410 unassigned beds under their audited section rules.

Both `fit` and `joint` accept standalone cumulative rows regardless of attribution. The joint report separates `cumulative_constraints` from assumed totals and preserves source attribution. Turning off the undifferentiated assumption leaves cumulative records in place. A competing interpretation such as `A|ALL` still contributes one mixture event. A component marked complete can constrain a section minimum after audit. An upper limit on a component cannot cap the whole deposit.

## Model and limits

1. Fit the gap-thinning base separately to each phase's certain direct observations. The base log-cm field is its latent median on the source-centred equal-area chart. Each phase gets its own survey, angular gaps and transport. Require the existing training check for multiple fields (six point records, four distinct positions and two-dimensional support per phase). This is a computational floor. It cannot establish identification. With a single declared phase named readings, verified totals and assumed totals go directly to the original fit.
2. [Jointly calibrate](../../src/empirical_isopach/models/joint.py) on the remaining interpretable rows only. For phase k with base log thickness z and median direct log point value p use

$$
g_k(z)=z+a_k+b_k\tanh((p_k-z)/2),\qquad T_k=\exp(g_k).
$$

   The offset shifts thickness and the second coefficient changes the contrast between thick and thin beds. Use independent zero-centred Gaussian penalties of scales log(2)/2 and log(2), with coefficient bounds $|a| \leq \log 2$ and $|b| \leq 1$. Thus the derivative stays in [0.5, 1.5]. Each updated line follows a level of the original phase field. The correction cannot introduce a peak, bend a lobe independently or repair a wrong axis. A different level can still expose a bad shape.

3. For alternative S predict log(sum of T over S) with log-sum-exp. Use Gaussian log-cm densities or event probabilities with working discrepancy log(2), adding any supplied log SD in quadrature. This factor-of-two scale is an explicit regularization assumption. Average probabilities before taking logs. Minimize penalized negative log likelihood from zero and one offset start per involved phase. Nonlinear sums and alternatives allow competing local optima. There is no second pass over direct observations. Without shared rows the corrections vanish.
4. [Map and integrate](../../src/empirical_isopach/models/joint_review.py) on 193 radii through the antipode and 240 bearings from north. At every node sum centimetres, never logarithms. Integrate each phase's bilinear log surface on the complete WGS84 equal-area disk and sum volumes. Independently integrating the interpolated summed grid checks discretization because interpolation and addition need not commute.

Inspect `phase-*.png` in declaration order and `sum.png` at all three scales. These are diagnostic plots in km. `fields.npz` stores radii, axis scale, vent, names, phase and summed log10 cm. `review.json` records evidence, omissions, calibration, volumes, gap fractions and the [geological screens](contour-naturalness.md). The local rank counts linearly independent derivatives of fixed-assignment shared log sums only, before penalties. A single such total supplies at most one direction for the 2K calibration parameters. Even full rank cannot identify an unmeasured lobe.

These are conditional point reconstructions. A sum of phase medians need not equal a posterior median of the sum. The model supplies neither a joint volume interval nor calibrated predictive coverage. Volume can move opposite to a local thickness change. Always inspect the independent sum, distant extrapolation and missing phases before interpreting volume.

## Which registers support a split?

At `e7c071f5`, 5 of 40 catalogue entries declare a `phases_file` (990 rows). All five parse. The other 35 lack that registration. The inventory alone cannot establish how many phases an eruption had.

| Audit | Rows / sections | Decision for this experiment |
|---|---:|---|
| [Pollena](../../data/audits/vesuvius-pollena-472/README.md) | 182 / 127 | 105 main and 72 late ash observations on the 123 accepted sections. Four other sections include an alternative and uncertain local beds. |
| [Spurr](../../data/audits/spurr-1992/README.md) | 69 / 69 | 12 June, 24 August, 32 September and one conditional minimum. No verified annual total. |
| [Novarupta](../../data/audits/novarupta-1912/LAYERS.md) | 154 / 95 | Two verified totals and five alternative memberships. B and F include subunits. A raw list of codes would double count. |
| [Tambora](../../data/audits/tambora-1815/sequence/README.md) | 154 / 143 | Explore F1 through F4 only. F5 and F6 have one direct reading each. Local SU_F5 differs from regional F5. The 17 undifferentiated beds cannot establish a complete sequence. |
| [Oldoinyo Lengai](../../data/audits/oldoinyo-lengai-2007/README.md) | 431 / 146 | Keep the existing section reconstruction. Of 429 survey beds, 410 lack assignments and 19 are ambiguous aggregates. Bed order cannot link explosions across sections. |

## Development comparison

Use the registers at the revision above. Prior [phase studies](../../comparisons/phase-fields/README.md) and knowledge of these surveys informed the experiment. None of these results establishes independent validation.

### Can distal totals help when their component labels are hidden?

Match Pollena's accepted Di Vito survey by section ID. All 37 unqualified totals equal the two complete measurements at that exposure. Keep the remaining 86 section minima separate. In each training split sort the complete pairs by WGS84 equal-area radius, keep the nearer floor(n/2) pairs resolved and replace each farther pair by its one verified sum. Use the remaining component measurements at their actual locations. Refit everything within the split. The independent sum sees the still-visible labels alone. The labelled control keeps all training labels. The single-field comparator uses the current gap-thinning method on the corresponding principal survey sections.

Hold out whole locations using four [geographic folds](../../src/empirical_isopach/core/validation.py), three occupied east/north quadrants, or the outer quarter (radius ≥ 75th percentile). No additional buffer. The quadrant test is unbalanced, with 97, 22 and 4 held sections. Use absolute natural-log error averaged over measured totals only. Each scheme reuses sites.

| Withheld | Complete totals | Single field | Independent sum | Joint | All labels | Joint within factor two |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 37 | 0.290 | 0.353 | 0.290 | 0.339 | 34 |
| Direction | 37 | 1.349 | 0.565 | 0.587 | 0.595 | 28 |
| Outer quarter | 10 | 0.690 | 0.624 | 0.429 | 0.628 | 9 |

The geographic RMSE in log cm increases from 0.426 for the single field to 0.479 for the joint field. Directional MAE increases slightly against independent phase fits. For geographic, directional and outer splits respectively the joint central prediction reaches **47/86, 51/86 and 8/21** reported section minima, compared with 44, 14 and 5 for the single field and 45, 51 and 5 for independent phases. Many minima still escape prediction. Treat these counts as threshold checks only.

For 72 geographic main-bed measurements, mean absolute log error changes from 0.895 independently to 0.773 jointly. For 42 late-ash measurements it changes from 0.612 to 0.609. Outer-quarter main and ash errors change from 1.040 to 0.791 and 1.057 to 1.023. The improvement is concentrated in the main sequence.

### Counterexamples

* **Novarupta.** Exploratory regrouping into AB, CD, E, FG and H from the [layer audit](../../data/audits/novarupta-1912/LAYERS.md). Within S1–8, PP15, PP24, PP25 and PP45 combine only identified components at that section. Require both A and B, C and D, F and G for their respective sums. Keep reported minima and use F1+G as a minimum at S5. Keep E and H as sampled, omit possible aliases S37, S76 and S84. Use the ambiguous CD or CD+E at S5–8, FG+H at S3 and S8, FG+H or ALL at S82 and only two certain totals (PP21 and S9). This gives 46 direct, two bundle, five alternative and two total operators. Withhold both totals and predict **73.1 and 3.91 cm** against **23 and 24 cm**. Withhold just one at a time and predict **105.5 and 2.86 cm**. Even fitting both gives **85.2 and 7.26 cm**. The four CD assignments stay within one percentage point of equal weight. Withhold this reconstruction. A single level transformation per phase has little leverage to correct opposing directional errors.
* **Known volume.** Three synthetic lobes with changing axes use log thickness log(A) − r(1 − w cos(azimuth − bearing))/b, with (A cm, b km, w, bearing in degrees) of (70,12,0.65,70), (40,21,0.5,155), (25,8,0.4,265). At an equatorial vent give each 16 direct stations at logarithmically spaced radii 1.5–35 km and angles 2.4i + 0.6k radians, counting from zero. Add 18 stations at 44–90 km linearly spaced, angles 2.4i + 0.13, cycling ALL, ALL, A+B, and B or B+C (true B+C when i mod 8 = 3). The exact planar sum of 2πAb²/(1−w²)^(3/2) is **3.280 km³** after conversion. The omitted tail beyond Earth is negligible. On 97 × 120 nodes, independent and joint estimates are **3.448 and 2.809 km³**. At 72 equally spaced bearings offset by 0.03 radians, mean absolute log error at 40, 50, 65, 75, 85 and 100 km drops from 0.556 to 0.547. At 3, 8, 16, 24 and 32 km it rises from 0.036 to 0.091. More information about the sum can worsen volume recovery.

### Phase maps and decisions

Review the proximal, regional and full frames and every doubling contour, including 0.1, 0.25 and 0.5 cm. On 193 × 240 grids, the following counts use [2% chords](../ADDING_METHOD.md#quantifying-contour-shape). Empty bearings indicate missing support. A clear shape screen alone cannot certify a phase.

* **Pollena.** With all available survey labels, the two direct fields integrate to 0.808 and 0.467 km³. Applying just the theatre minimum gives a sum of 1.507 km³, just the lake 1.358 km³, and both 1.571 km³ (1.048 main and 0.523 ash). Even with both, predictions are only 12.2 and 2.68 cm against the 26 and 3.5 cm thresholds. In both end cases all 22 phase levels close. Eight inward turns ≥20° and none ≥45° occur on the main sequence, with a proximal northwest shoulder away from the best sampled northeast line. The late ash is smooth but spreads south of the sampled flank. Its 0.1 cm reach grows from 302 to 315 km. **Withhold the volumes.**
* **Spurr.** Adding the one minimum reduces the sum at the pit from 18.94 to 14.91 cm but raises the integrated sum from 0.916 to 0.965 km³. June contributes 0.668 km³ with a broad northward tail, August 0.0765 with some distant eastern beds outside 0.1 cm, September 0.220 with a pointed proximal flank. All 27 joint phase levels close, with two inward turns ≥20°, none ≥45° and one outward ≥90°. June and September place 68% and 72% of volume within their widest unsampled arcs (339° and 322°). The separate axes are informative. **Withhold the magnitudes.**
* **Tambora.** For a partial diagnostic select only the 128 certain F1–4 singleton rows (including the F1 ceiling). The direct fields close at all 34 levels. F1 has a displaced maximum about 4.7 km west, F2 a broad northwest lobe. F3 has a narrow eastern shoulder and F4 an expansive two-sided skirt. F3 and F4 have two and three inward turns ≥20°, none ≥45°. F4 peaks 19 km from the vent and reaches 452 km at 0.1 cm despite sparse distal phase control. Its 3.80 km³ dominates the **5.11 km³ partial sum**. This cannot estimate complete Tambora fallout. Do not attach full-sequence beds to this truncated partition.

Across these three diagnostic sums the discrepancy between interpolating the total and adding the phase integrals is below 0.02%. This measures interpolation sensitivity only. **Adopt the joint route for development.** Keep published maps, observations and estimates unchanged. Before promotion, test additional independently mapped cumulative sections and phase-specific distal bearings, calibrate predictive uncertainty, and challenge spatial reallocations against the adverse Novarupta and synthetic results.

### Follow-up experiment with undifferentiated beds

Use the same phase geometry in each pair. A omits the undifferentiated beds. B uses the current default and adds them once as full-deposit constraints. Only the joint coefficients change. Volumes are exploratory integrals in km³. The initial Novarupta comparison uses 97 radii by 120 bearings. The others use 193 by 240.

| Target | Added rows | A | B | What changed |
|---|---:|---:|---:|---|
| Novarupta, five packages above | 57 | 12.16 | 19.27 | Both coefficients reach the upper bounds in AB, CD and H. |
| Tambora, F1, F2, F3 and pooled late fall | 17 | 6.48 | 19.99 | The late package alone rises from 5.08 to 18.32 and hits both bounds. |
| Spurr, three falls | 1 | 0.916 | 0.965 | The 5 cm minimum gives the same threshold fit as above. |
| Pollena, two packages | 1 | 1.275 | 1.358 | The lake prediction rises from 2.11 to 2.35 cm. The local archaeological beds remain unresolved. |

For Novarupta use all `undifferentiated_distal` rows alongside the 55 operators. Exclude K192 and PP67 because the sources describe partial packages. Including even those two in a stress test gives 18.34 km³. Withhold both verified totals together in each scenario. At S9 the prediction improves from 3.91 to 19.85 cm against 24 cm, while at PP21 it worsens from 73.08 to 194.66 cm against 23 cm.

For Tambora the new partition covers late fallout explicitly. Keep F1–3 and replace F4 by **40 minima** for the F4 and later package. Use each F4 thickness as a minimum, adding the 20 cm at SC01 only to its co-logged 3.5 cm. Add the separate 1 cm near Sanggar as a minimum. Fit the three Suhendro lower bounds on the full sum. Leave T7S1 and TB141/142 out because of possible overlap. The late field has no direct measurement of its complete thickness. Its 0.1 cm reach grows from 605 to 879 km. It cannot separate late transport directions.

Partition only the added beds by the same four geographic folds and refit the calibration without each block. All other evidence stays fixed. This tests agreement with the assumed interpretation. At Novarupta the mean absolute natural-log error on 52 measured beds drops from 2.057 to 1.919, yet the count within a factor of two falls from 19 to 10. At Tambora the error drops from 2.435 to 1.414 with only 2 of 15 within a factor of two in either run. Neither B fit predicts any of the four held ranges. The held sums reach two of three minima. **Withhold these reconstructions from publication.** A drop in average error cannot resolve the conflicting verified totals, saturated parameters and unsupported phase geometry.


### Distance-dependent sharing and exponential volume guidance

At `9ef74f38`, test one Angular Reach + gap thinning background on section sums or defensible minima. Partition the adjusted field into positive shares. Compare fixed directional freedom to freedom varying with the number of direct phase sites near each log radius. Test exponential volumes from evidence-screened thickness–area ranks separately. Use the same four geographic folds per register, keeping each position together.

* On 187 measured totals in eight multiphase surveys, mean absolute natural-log error was 0.9881 for the unadjusted base, 0.9958 fixed, 0.9963 adaptive and 0.9906 with volume guidance. On the 89 distal totals at or beyond the training 75th distance percentile the errors were 0.8885, 0.9473, 0.9487 and 0.9407. Use this comparison only for the study partitions. The single field cannot predict individual components.
* On 1,350 measured targets including phases and subsets, fixed and adaptive sharing gave 0.7796 and 0.7778. Fuji accounts for 91% of that improvement. Only seven of 43 phase volumes matched after rescreening. The recombined Tambora field gave 67.25 km³ against its 44.66 km³ guide. Neither is a revised estimate.
* At vent, regional and full scales both sharing variants detach Mazama basal ash and overextend Novarupta AB and CD. Adaptive sharing splits Fuji C. Sharp inward turns of at least 45° increase from two to five across phases. In the sum, Spurr's 0.1 cm reach grows from 390 km in the base to 778 km with adaptive sharing.

**Reject both sharing variants and forced volume matching for the fitting pipeline.** Keep the existing spatial model. The three single-field controls retained their registered median maps. These are development comparisons.
