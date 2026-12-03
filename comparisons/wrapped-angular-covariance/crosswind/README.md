# An-ei's western shoulder and extrapolation across thirteen eruptions

The recovered Sakurajima An-ei comparison exposed a bend that westward reach alone missed. Smoothly turning contours can extend different distances, and a shorter western limb can still flatten at the vent meridian. The figure follows the same sections in the three fields. The tabulated crossings come directly from each posterior median. [An-ei comparison](anei-contours.png) · [Original teal overlay](reference/anei-mixedgap.png) · [Direct boundary coordinates](anei-crossings.csv) · [Turning angles and east–west distances](anei-turns.csv)

![Earlier release, recovered teal fit and revised fit at two An-ei scales](anei-contours.png)

The earlier overlay's dashed lines came from the first wrapped release. The left column above uses the immediately preceding source-continuation release. The recovered teal fit agrees with the archived ray table within 0.034 km on the twelve east and west comparisons at 2–128 cm. At five positions from half a western radius west to half a western radius east, each boundary crossing is the first outward transition from a source-connected region. The four chord angles measure how quickly the boundary turns. A local reversal of that turn quantifies the flattening at this particular shoulder. Other eruptions can have geologically supported inflections. [Archived directional crossings](reference/anei-mixedgap-rays.csv) · [Replayed exploratory field](reference/anei-mixedgap-posterior.npz)

| An-ei field | West, 4 cm (km) | East, 4 cm (km) | Four northern chord angles, west to east | Reverse turn at 2 / 4 / 8 cm | Due east, 2 cm (km) |
|---|---:|---:|---|---|---:|
| Previous release | 12.68 | 42.78 | 8.9° → 1.1° → 3.7° → 11.8° | 16.4° / 10.7° / 4.5° | 110.13 |
| Earlier mixedgap fit | 11.11 | 32.21 | 31.6° → 22.3° → 15.3° → 9.6° | 0.0° / 0.0° / 0.0° | 65.81 |
| All-bearing continuation | 11.54 | 38.65 | 26.0° → 15.5° → 10.5° → 9.2° | 0.0° / 0.0° / 0.0° | 116.28 |

## What the An-ei survey supports

P2-L26 has an 85 cm bed 0.86 km west and 2.08 km south of the reference point. It is the sole section west of that meridian. Several eastern sections at about 29–38 km report 1–4 cm, with a locally thicker 15 cm section. The distant observations bearing at least 2 cm lie farther toward the east-northeast. An eastward reach is justified, while the exact due-east thinning rate and western limit both depend heavily on continuation. A long, plausible-looking plume can still predict the wrong bed in the next unsampled sector. [An-ei data and facies](../../../eruptions/sakurajima-anei/README.md)

With P2-L26 withheld, all 73 training sections lie east of the vent. The previous 4 cm western reach grows from 12.68 to 14.13 km and the reversal increases from 10.7° to 13.2°. The revised western reach moves from 11.54 to 11.59 km and all three northern contours still turn continuously. The correction therefore survives removal of the one western observation. Local thickness is a different matter. The two omitted-site fits predict preserved beds of 191 and 203 cm respectively for the measured 85 cm bed. This omission is also the independently fitted southwestern quadrant deletion. [Western-section omission](anei-western-omission.csv) · [Named sections and forecasts](named-sites.csv)

## How the field changes

The previous source-scale law increased dilution only on the upwind half-plane. Its value and first two derivatives agree at the boundary, yet its fitted median developed a visible flat shoulder. The earlier teal trial applied continuous angular dilution to an entire transport field with an equal-weight alternative that could persist to long distances. We reconstructed that trial, tested finite-source dilution, and allowed persistent and finite behavior to compete. Each alternative is a joint field across Earth. Source-local observations update an independently mapped source contribution where geological evidence supplies a deposit area. The historical Sakurajima outlet hulls locate possible sources without assigning an areal thickness excess. No contour points enter the likelihood. [Field equations and source rules](../../../docs/methods/wrapped-angular-covariance.md) · [Volume and contour selection](../../../docs/methods/wrapped-volume.md)

The final study field, `crosswind-polar`, carries a smooth source-scale cubic term across both sides of the transport axis in every component. The alternative means receive combined prior odds equal to the fraction of unexplained angular variance on the opposing ray. This keeps a reference transport component even across wholly unsampled bearings. The intermediate `crosswind-scales` version recovered the An-ei shoulder but worsened the sparse northwest Changbaishan deletion. The final form retains a continuous An-ei shoulder and reduces that loss. [Alternative volume screens](alternative-global-volumes.csv) · [Alternative fit and quadrature receipts](alternative-packet-receipts.zip) · [Independent-run agreement](independent-runs.csv)

## Observations and validation

The thirteen audited surveys contain 1,772 records. Each geographic comparison uses the same input bytes, row identifiers, buffers, withheld sets and observation likelihood targets for directional, spherical-mixture, nested and both compared wrapped fields. A published minimum enters as a point at its reported value. An upper bound contributes its cumulative probability and an interval contributes the probability between the observed endpoints. Coverage is evaluated only at point measurements. Log scores are averaged first within each held-out block and then across blocks and eruptions. The paired uncertainty range resamples whole eruptions 10,000 times. All numerical failures enter the tables. [Input identities and worker revisions](study.json) · [Exact training and test rows](partitions.json) · [Site forecasts](heldout.csv.gz) · [Scores and solver status by fold](blocks.csv)

The Campanian and Laacher See second field reviews replaced the 128- and 136-row inputs respectively. The new comparisons use 194 and 149 rows. YTT uses the Lake Malawi 0.1 cm ceiling in every model. Thirty-six newly executed peer folds cover these three editions. The other ten eruptions retain their original, signed peer forecasts on identical survey rows. The two regional controls cover the observation hull. Their hull integrals and their pooled point coverage have different meanings from global volume and equal-block coverage. [Field audits](https://github.com/siyulai21/tephra-fallout-isopachs/pull/80) · [Peer solver receipts](peer-receipts.json) · [Peer diagnostics and forecasts](peer-diagnostics.zip) · [Regional controls](regional-controls.csv)

## Predictive tests

Lower negative log predictive scores are better. A dagger marks a family with at least one geographic solver warning on that input. Coverage is the equal-block proportion of withheld point readings inside the revised 95% preserved-bed interval.

| Eruption | Previous wrapped | Revised wrapped | Directional | Spherical mixture | Nested footprints | Revised 95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Aso-4 | 1.214 | 1.214 | 1.278 | 1.682 | 1.443 | 96.6% |
| Changbaishan B-Tm | 1.410 | 1.420 | 1.543 | 1.473 | 1.383 | 95.0% |
| Campanian Ignimbrite | 2.324 | 2.316 | 2.007 | 2.426 | 1.945 | 78.7% |
| Ilopango TBJ | 1.709 | 1.708 | 1.732 | 1.796 | 1.794 | 92.5% |
| Laacher See | 1.619 | 1.616 | 1.656 | 1.769 | 1.965 | 97.6% |
| Mazama | 1.220 | 1.211 | 1.379 | 1.360 | 1.301 | 93.1% |
| Minoan | 1.525 | 1.526 | 1.597 | 1.598 | 1.675 | 94.0% |
| Pinatubo Layer C | 0.969 | 0.968 | 0.889 | 0.899 † | 1.350 | 94.9% |
| Sakurajima An-ei | 1.798 | 1.789 | 1.843 | 2.330 | 1.837 | 87.5% |
| Sakurajima Bunmei | 1.504 | 1.481 | 1.368 | 1.792 | 1.505 | 90.8% |
| Sakurajima Satsuma | 0.962 | 0.962 | 0.993 | 1.359 | 0.963 | 100.0% |
| Tambora | 1.350 | 1.352 | 1.437 | 1.600 | 1.520 | 95.8% |
| Youngest Toba Tuff | 1.629 | 1.629 | 1.546 | 1.478 † | 1.536 | 90.5% |

| Holdout | Previous wrapped | Revised wrapped | Change in score | 95% eruption-bootstrap interval | Lower score |
|---|---:|---:|---:|---:|---:|
| Distal | 1.6177 | 1.6045 | -0.0133 | -0.0430 to +0.0026 | 6/13 |
| Geographic | 1.4795 | 1.4764 | -0.0031 | -0.0074 to +0.0005 | 9/13 |
| Quadrants | 1.6193 | 1.6032 | -0.0161 | -0.0443 to +0.0041 | 6/13 |

The revised wrapped geographic intervals cover 92.9% of point events on an equal-eruption, equal-block basis. Across all three test designs, 114 of 114 wrapped training fits pass the recorded regional numerical checks. Full-data and held-out diagnostics, with every warning, are preserved. Four quadrants are attempted per case subject to nonempty training and test sets. The distal test withholds the outer station group. [Scores and point coverage](scores.csv) · [Paired uncertainty](paired-summary.csv) · [Fit diagnostics](fit-checks.json)

The equal-eruption geographic scores are 1.476 for the revised wrapped field, 1.479 for the preceding wrapped field, 1.482 for directional, 1.555 for nested and 1.659 for spherical mixture. The paired geographic interval includes zero. The spherical runs retain a solver warning in one Pinatubo and one YTT block. [Matched controls and cautions](scores.csv) · [Regional model reports and predictions](regional-receipts.zip)

An-ei and Changbaishan informed the geometry choice. On the other eleven surveys, eight geographic scores improve. Their mean loss changes by −0.0038 in geographic blocks, −0.0155 in quadrants and +0.0012 in distal blocks. The northwest Changbaishan deletion holds out four sections, including the 0.64 cm Quanyang peat ceiling and the 0.06 cm Sihailongwan lake ceiling. The mean block loss is 1.791 for the previous field, 2.446 for interpolation-variance weighting, and 1.850 for the revised field. The previous and revised preserved-bed medians at Quanyang are 5.22 and 7.07 cm. Both extrapolate too much material into that sector when the archives are absent. [Four held-out sites](btm-northwest.csv) · [Alternative model forecasts](alternative-heldout.csv.gz) · [Every alternative block](continuation-sensitivity.csv)

## Three-scale field review

The upper row on each plate shows the preceding continuation, the lower row the revised fit. Both use the same geographic windows, survey, contour levels, colors and markers. Panel counts give the number of sites in view. Sites beyond the outer mapped footprint, including YTT’s Lake Malawi archive, also enter the fit and the held-out tests. Labels identify the named sites that fall in a plotted window. Line style follows the repository’s continuation convention. [Thirteen-eruption atlas](thirteen-eruptions.pdf) · [Fitted and geographically withheld named sections](named-sites.csv)

At Pinatubo, the minimum fitted median over the first 6 km west of the vent is 14.21 cm. The 13 cm contour no longer doubles back across that transect. At An-ei and Bunmei, the revised 128 cm boundary crosses every 5° ray once within 10 km of the source. Along the complete perimeter, the sharpest local turn in the opposite direction was 27.2° at An-ei and 56.9° at Bunmei in the original wrapped release. The preceding source-continuation fit and the present revision both turn consistently around these two thick contours. The measured change between those two versions at An-ei is on the thinner western shoulder. [Pinatubo transect](source-transects.csv) · [An-ei and Bunmei 128 cm boundaries](sakurajima-128.csv)

| Eruption | Proximal, intermediate and distal geometry |
|---|---|
| [Sakurajima An-ei](maps/sakurajima-anei.png) | The thick loops enclose the source without a northeastern spur. At intermediate scale the northern and southern limbs turn continuously into the eastern plume. The thin northeastern closure extends beyond the measured stations. The isolated point west of the vent supplies little information about that closure. |
| [Sakurajima Bunmei](maps/sakurajima-bunmei.png) | The 128 cm line rounds both flanks of the source. The progressively elongated intermediate curves open around the eastern groups and the full map forms a single east-northeast footprint. The distal western closure lies beyond the sampled flank. |
| [Sakurajima Satsuma](maps/sakurajima-satsuma.png) | An asymmetric north–south proximal loop expands into a broader field with a steeper northwest edge. The intermediate and outer curves retain their smooth southeastward opening. Offshore sectors between the bounding stations remain conditional. |
| [Pinatubo Layer C](maps/pinatubo-1991-layer-c.png) | The proximal surface spans the unsampled vent. The 13 cm west transect tests the small feature that ordinary doubling levels skip. Intermediate and distal curves expand over the marine sites to the west. Several negative and bounded stations test the northern and eastern margins. |
| [Aso-4](maps/aso-4.png) | The broad proximal loop and east-to-northeast medial trend persist. The outer southern arc extends into a sparse marine sector. The 15 cm core southeast of the vent and neighboring thin or bounded cores support caution about its reach. Some southern fallout is measured. |
| [Changbaishan B-Tm](maps/b-tm.png) | Source-local thick loops give way to a steep west side and a long eastern field. There is a shallow change in curvature on the northern medial shoulder. The northwestern lake and peat deletions show how sensitive this flank is to actual archive coverage. |
| [Youngest Toba Tuff](maps/ytt.png) | The thick source-area contours follow the northwest–southeast lake axis. The medial contours open across Sumatra and the full field rounds the southwestern marine sector without an isolated southern spur. The proximal window contains just one measured location. |
| [Ilopango TBJ](maps/ilopango-tbj.png) | The thick contours enclose the caldera. The northern side stays steeper through the intermediate window as the thin field broadens southeast. Thickness at an unsampled point north of the caldera still depends on the assumed continuation. |
| [Laacher See](maps/laacher-see.png) | The proximal and intermediate loops open east and northeast. The full field wraps broadly southwest of the well-sampled northern and eastern flanks. The southern archives constrain individual locations while the southwestern continuation remains weakly identified. |
| [Campanian Ignimbrite](maps/campanian-ignimbrite.png) | Closely packed, nearly round source-area contours open into a northeast-elongated field. The regional median joins Mediterranean and eastern European stations in a broad footprint. A single smooth eastern tail conceals substantial disagreement with the Black Sea core. |
| [Mazama](maps/mazama.png) | The rim and the small northeastern shoulder are resolved separately from the broad medial deposit. The western isopachs sweep past the 0.5 cm Bolan Lake section, 112.5 km west and 101.8 km south of the vent. No isolated southwest tail is apparent in the full field. |
| [Minoan](maps/minoan.png) | The western 4 and 8 cm limbs follow broad arcs across the island observations. The intermediate field opens toward the east and the low offshore contours have a smooth closure. At the full scale the offshore reach has sparse station control. |
| [Tambora](maps/tambora.png) | The compact thick loop expands into broad, rounded western intermediate curves. The full offshore contours extend hundreds of kilometres between very few measurements. The smooth western closure has weak geographic control in this 26-site survey. |

## Global airfall volumes

Volumes are cubic kilometres of bulk primary airfall. The first column integrates the pointwise median thickness on Earth. For the other three estimates, the same survey-majority screen selects contiguous, bracketed contours of the regional field. The calculation keeps the mapped regional volume inside the outer selected contour, adds the fitted distal tail out to Earth’s physical area and restores the integrated local excess once. Each fit also reports the stricter and looser contour screens and whole-profile extrapolations. [All principal values and tail terms](global-volumes.csv) · [Selection and source rules](../../../docs/methods/wrapped-volume.md)

| Eruption and thickness–√area plot | Direct | Multi-segment exponential | Power law | Weibull |
|---|---:|---:|---:|---:|
| [Aso-4](../../../eruptions/aso-4/results/wrapped-crosswind/volume-methods/thickness-area.png) | 559 | 504 | 1.04e+03 | 581 |
| [Changbaishan B-Tm](../../../eruptions/b-tm/results/wrapped-crosswind/volume-methods/thickness-area.png) | 31 | 31.4 | 186 | 45.4 |
| [Campanian Ignimbrite](../../../eruptions/campanian-ignimbrite/results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/thickness-area.png) | 473 | 482 | 2.24e+04 | 243 |
| [Ilopango TBJ](../../../eruptions/ilopango-tbj/results/wrapped-crosswind/volume-methods/thickness-area.png) | 37.4 | 31.8 | 737 | 35.7 |
| [Laacher See](../../../eruptions/laacher-see/results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/thickness-area.png) | 18.8 | 17.7 | 41.5 | 17.4 |
| [Mazama](../../../eruptions/mazama/results/wrapped-crosswind/volume-methods/thickness-area.png) | 102 | 91.7 | 470 | 104 |
| [Minoan](../../../eruptions/minoan/results/wrapped-crosswind/volume-methods/thickness-area.png) | 29.2 | 26.2 | 214 | 24.2 |
| [Pinatubo Layer C](../../../eruptions/pinatubo-1991-layer-c/results/wrapped-crosswind/volume-methods/thickness-area.png) | 5.42 | 5.24 | 40.4 | 5.08 |
| [Sakurajima An-ei](../../../eruptions/sakurajima-anei/results/wrapped-crosswind/volume-methods/thickness-area.png) | 4.28 | 6.53 | 43.3 | 43.3 |
| [Sakurajima Bunmei](../../../eruptions/sakurajima-bunmei/results/wrapped-crosswind/volume-methods/thickness-area.png) | 0.596 | 0.379 | 9.4 | 0.8 |
| [Sakurajima Satsuma](../../../eruptions/sakurajima-satsuma/results/wrapped-crosswind/volume-methods/thickness-area.png) | 7.21 | 5.56 | 699 | 4.93 |
| [Tambora](../../../eruptions/tambora/results/wrapped-crosswind/volume-methods/thickness-area.png) | 119 | 108 | 251 | 104 |
| [Youngest Toba Tuff](../../../eruptions/ytt/results/wrapped-crosswind/volume-methods/thickness-area.png) | 1.62e+03 | 1.51e+03 | 2.22e+03 | 1.55e+03 |

The new Campanian survey admits thickness–area ranks from 26.91 to 13.45 cm under the majority rule. The power-law exponent against square-root area is 0.393. With that exponent the area integral diverges on an infinite plane. Truncation at Earth’s finite surface still puts 99.5% of the resulting volume outside the outer fitted contour. This extreme extrapolation is poorly constrained by the deposit. Withholding the measured 0.1 cm BSC_721 bed yields a 3.76 cm preserved-bed median there. Laacher See’s 0.165 cm withheld prediction at Plansee carries 95.4% probability below the audited 0.8 cm ceiling. [Black Sea and ceiling omissions](campanian-ignimbrite-audit-deletions.csv) · [Plansee and all five interpreted ceilings](laacher-see-audit-deletions.csv)

## Calibration and limitations

Ten frozen sampling networks pair with fourteen specified deposit truths, including indistinguishable observed networks with different unsampled fans. The fits see only the observations. The tests compare overlap at four thickness levels, latent-field interval coverage and the known volume against whole-field posterior draws.

| Continuation | Mean contour intersection/union | Nominal 95% latent coverage | Nominal 95% volume coverage |
|---|---:|---:|---:|
| upwind-continuation | 0.785 | 91.0% | 9/14 |
| crosswind-continuation | 0.788 | 91.4% | 10/14 |
| crosswind-scales | 0.787 | 90.9% | 9/14 |
| crosswind-polar | 0.780 | 88.4% | 9/14 |

Persistent and finite dilution trade distal reach against local curvature. The finite-only alternative sends An-ei’s due-east 2 cm crossing to about 179 km. The earlier teal field closes it at 65.8 km. Neither observation density nor a smooth outline establishes the true edge. A measured nondetection requires an inspected horizon, a defensible detection threshold, correlation to the eruption and a preservation argument. Unsampled azimuths stay conditional. The wrapped field can carry overlapping fans and changes in axis with thickness, but a total thickness field alone cannot separate individual eruptive phases or identify their winds.

The five misses have distinct causes. When only local stations sample a diffuse 120 km³ deposit, the upper volume endpoint is 104.8 km³. Adding distant stations places the same truth inside 113.2–136.8 km³. Two empty-sector networks each admit both a 33.6 km³ deposit and a 72.8 km³ deposit with an unseen fan. Their intervals contain the smaller truth and miss the larger one. On both multi-lobe networks the lower endpoints, 53.5 and 53.6 km³, sit just above the 52.4 km³ truth. The pointwise thickness quartile integrals and the variation among four thinning laws answer different questions. They do not establish a single calibrated uncertainty interval for eruption volume. The source excess, unobserved flanks, fitted angular spectra and distal thickness–area exponent remain consequential. [Frozen inputs](../known-inputs) · [Revised known-deposit outcomes](known-crosswind-polar.csv) · [Previous fit and sensitivities](../source-continuation/README.md)

The revised continuation is a fit option. The three-scale comparison and loss on withheld data support the change to An-ei’s shoulder. The small paired geographic difference, the northwestern peat overprediction and the synthetic volume undercoverage limit the evidence for adopting one continuation across all deposits.

## Reproduction

Run commands from the repository root. Every registered source partition and each outer split is recomputed using training evidence alone. Each native directory contains a portable posterior, site forecasts, source geometry, refinement diagnostics, contour decisions, a three-scale map and all four volume calculations. The following commands reproduce an individual field and its survey deletions.

```sh
tephra-isopachs global sakurajima-anei --geometry wrapped-angular-covariance --wrapped-continuation crosswind-polar --output results/anei-crosswind
python -m benchmarks.wrapped_angular.crosswind sakurajima-anei crosswind-polar --native results/anei-crosswind --output results/crosswind-fields
python -m benchmarks.wrapped_angular.crosswind_sections \
  --released eruptions/sakurajima-anei/results/wrapped-source-continuation/posterior.npz \
  --reference comparisons/wrapped-angular-covariance/crosswind/reference/anei-mixedgap-posterior.npz \
  --candidate results/anei-crosswind/posterior.npz --output results/anei-turning --omit-western-section
python -m benchmarks.wrapped_angular.crosswind_atlas --candidate crosswind-polar --output results/crosswind-atlas/maps
python -m benchmarks.wrapped_angular.crosswind_audits campanian-ignimbrite crosswind-polar --output results/audit-deletions
python -m benchmarks.wrapped_angular.crosswind_audits laacher-see crosswind-polar --output results/audit-deletions
python -m benchmarks.wrapped_angular.verify_crosswind
```

For YTT, pass the [archived 0.1 cm fitting edition](../source-continuation/inputs/YTT_second_review_minimum_fit.csv) to the native command. To rebuild a geographic control, use the [peer deletion runner](../../../benchmarks/wrapped_angular/peer_deletion.py) with its signed fitting edition. The worker identities, exact event files and posterior hashes identify each deployment. Raw posterior packets are retained for the wrapped fields. The [preceding source-continuation study](../source-continuation/README.md) preserves the earlier fits and their release identities.
