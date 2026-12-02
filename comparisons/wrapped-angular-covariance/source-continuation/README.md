# Source continuation in the wrapped angular model

Pinatubo’s 13 cm indentation and the two Sakurajima deposits’ 128 cm protrusions have different causes. At Pinatubo, the original field dipped below 13 cm and recovered within the disk between the vent and the first station. At Sakurajima, the original model spread a local thickness excess over a polygon connecting possible flank outlets. An-ei also has a much broader western shoulder that persists when the local excess is removed. The revised fit changes the field used for prediction and volume at every location. The contour renderer draws that field directly. [Model equations](../../../docs/methods/wrapped-angular-covariance.md) · [Earlier trials, including rejected maps](trials/README.md)

![Original and revised contours around Pinatubo, Bunmei and An-ei. Both fits use the same vent and observations.](target-contours.png)

| Observation | Explanation from the fitted fields |
|---|---|
| Pinatubo, 13 cm west of the vent | The nearest observation is 8.71 km away. On the west ray, the original fit crossed 13 cm at 1.48 and 2.66 km. It reached 12.29 cm between the crossings. Continuing the radial correction through the unobserved disk gives a minimum of 14.21 cm over the first 6 km and removes both crossings. The original regional field alone gave 11.01 cm at the vent. Adding an unconstrained source excess raised the vent to 15.15 cm and created the inner crossing. The revised fit also conditions its source excess on the available local sections. |
| Bunmei, 128 cm northeast and southwest | The original polygon contribution displaced the regional crossing outward by 0.64 km at 34° and 0.57 km at 230°. No quantitative section lay inside the mapped source neighborhood. Treating the hull as evidence of possible outlet locations removes that contribution on both rays. |
| An-ei, 128 cm northeast | The source-polygon contribution pushed the original crossing out by 0.24 km at 20°. The 85 cm P2-L26 section, 0.86 km west and 2.1 km south of the reference vent, now conditions regional thinning. Its predicted primary median falls from 193 to 141 cm. Substantial bed-to-field disagreement remains at this station. |
| An-ei, western shoulder | Along the west ray the median 4 cm crossing contracts from 17.32 to 12.68 km, and the 8 cm crossing from 12.70 to 9.46 km. The eastern 4 cm reach changes from 42.28 to 42.81 km. Revised western quartile-field crossings span 6.46–26.92 km at 4 cm and 5.18–16.44 km at 8 cm. The only measured section west of the vent lies less than 1 km west. The mapped extent beyond it remains conditional. |

Distances in the table come from root finding on the portable posterior. Bearings run clockwise from north. The Sakurajima source displacements compare the original joint field with the regional part of that same posterior. They isolate the effect of adding the local excess. [Posterior transects](sections.csv) · [Pinatubo with and without the original source excess](trials/pinatubo-source.csv) · [Mapped outlets and source evidence](../historical-sakurajima.md)

## Matched observations and tests

The thirteen datasets contain 1,693 sites. Both wrapped fits use each eruption’s identical site values, coordinates, bounds and train/test row IDs. A reported minimum contributes its stated thickness as a point. The likelihood integrates an upper limit or a two-sided range over the permitted values. We refit the transport mixture, covariance, sampling radius, directional coverage and local source component inside each training fold. Geographic scores average the four buffered block means equally. The compass and outer-distance deletions test different failures. Coverage refers to withheld point measurements. [Per-fold scores](blocks.csv) · [Wrapped solver diagnostics for every deletion](fold-numerics.csv) · [Per-eruption scores](scores.csv) · [Wrapped predictions for every held-out site](heldout.csv.gz) · [Comparator site scores](peer-heldout.csv.gz) · [Inputs, source partitions and numerical checks](identities.json)

The signed YTT edition contains the same 109 localities as the preceding fit. The Lake Malawi upper limit at T063 changed from 2 cm to 0.1 cm following the shard-count audit. Both wrapped versions in this study use 0.1 cm. Twelve eruptions have matched directional, spherical-mixture and nested geographic controls. For YTT the available controls use the 2 cm edition, so we also fitted the revised wrapped model on all four folds of that edition for a separate five-way comparison. [Audited study input](inputs/YTT_second_review_minimum_fit.csv) · [Lake Malawi source audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d5dca93d3616bda1d446e73524165807b5ab3d52/data/audits/YTT/second-review/malawi-profile.md) · [Matched 2 cm comparison](preceding-ytt.csv) · [Immutable release identities](../../../archive/2026-12-02-wrapped-source-continuation/previous-revision.json)

## Geographic predictive performance

Across thirteen eruptions the equal-eruption geographic negative log score moves from 1.6006 to 1.6011. Seven eruptions improve. The paired change is +0.0005 with a 95% eruption-resampling interval from −0.0085 to +0.0099. Compass-deletion scores move from 1.5978 to 1.5889 and distal-deletion scores from 1.5896 to 1.5846. The original and revised geographic 95% point coverages are 91.9% and 91.7%. Distal coverage is 88.1% for both. Both complete fits pass the regional solver checks on all thirteen surveys. All 226 populated deletion fits across the two versions pass the training-only likelihood, effective sample size and independent-scramble checks. The comparison supports a targeted geological correction. It gives little evidence of a general geographic forecasting advantage over the original wrapped fit. Select this continuation with `--wrapped-continuation upwind-continuation` on the normal `global` or `compare` command. The original wrapped fit remains the default. [Paired summary](paired-summary.csv) · [Scores by observation kind](observation-kinds.csv)

| Eruption | Original wrapped | Revised wrapped | Directional | Spherical mixture | Nested footprints | Revised 95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Aso-4 | 1.219 | 1.214 | 1.278 | 1.682 | 1.443 | 96.6% |
| Millennium (B-Tm) | 1.407 | 1.410 | 1.543 | 1.473 | 1.383 | 95.8% |
| Campanian Ignimbrite | 3.754 | 3.797 | 1.959 | 2.130 | 2.731 | 68.0% |
| Ilopango TBJ | 1.712 | 1.709 | 1.732 | 1.796 | 1.794 | 92.5% |
| Laacher See | 1.719 | 1.727 | 1.733 | 1.864 | 2.201 | 91.3% |
| Mazama | 1.212 | 1.220 | 1.379 | 1.360 | 1.301 | 93.1% |
| Minoan | 1.525 | 1.525 | 1.597 | 1.598 | 1.675 | 94.0% |
| Pinatubo, Layer C | 0.970 | 0.969 | 0.889 | 0.899 | 1.350 | 95.5% |
| Sakurajima An-ei | 1.837 | 1.798 | 1.843 | 2.330 | 1.837 | 87.5% |
| Sakurajima Bunmei | 1.499 | 1.504 | 1.368 | 1.792 | 1.505 | 90.8% |
| Sakurajima Satsuma | 0.962 | 0.962 | 0.993 | 1.359 | 0.963 | 100.0% |
| Tambora | 1.362 | 1.350 | 1.437 | 1.600 | 1.520 | 95.8% |
| Younger Toba Tuff | 1.629 | 1.629 | — | — | — | 90.5% |

For the twelve current editions with all controls, mean geographic scores are 1.479 directional, 1.599 revised wrapped, 1.642 nested and 1.657 spherical. In Campanian Ignimbrite’s eastern block, only 2 of 31 point observations fall inside the revised 95% interval. Its four-block coverage is 68.0%, compared with 70.2% originally. Two Campanian spherical holdouts also carry native numerical warnings. The earlier YTT spherical comparator carries a chain-energy warning in fold 2. Both remain in the comparison. A blank peer diagnostic records a historical event table without a matching fold-status receipt. The older comparison retains its published qualifications. On the earlier YTT edition the same-site geographic scores are 1.471 spherical, 1.538 directional, 1.559 nested, 1.611 original wrapped and 1.611 revised wrapped. [Peer forecasts and recorded numerical flags](peer-heldout.csv.gz) · [YTT on the 2 cm Malawi edition](preceding-ytt.csv)

## Three-scale review

Original and revised panels share their window, stations, thickness levels and colour scale. The labels count sites in view. The nine secondary revised grids use 113 radii and 120 bearings. The four full native releases use their production grids. The Pinatubo and Sakurajima transect tests evaluate the posterior directly at the stated coordinates. Visual review assessed curvature, spacing, changes of orientation between levels, and the extent beyond measured sections. [All thirteen paired plates in one PDF](thirteen-eruptions.pdf) · [Targeted overlay](target-contours.png)

| Eruption and three-scale plate | Proximal, intermediate and full-deposit interpretation |
|---|---|
| [Aso-4](maps/aso-4.png) | The broad proximal 64 cm arc continues through the island and core stations. Medial contours retain a shorter south side, and the distal fan turns northeast. The sparse southern cores leave the southern footprint conditional. |
| [Millennium (B-Tm)](maps/b-tm.png) | The compact summit contours open into a broad western arc at intermediate scale. They pass continuously into the eastward, slightly south-curving distal deposit. The outer eastern end remains poorly sampled. |
| [Campanian Ignimbrite](maps/campanian-ignimbrite.png) | The near-source thick contours retain their asymmetry. The intermediate saddle connects the southern proximal deposits to the long northeast-trending outer field. The eastern holdout exposes a major prediction failure despite that visual continuity. |
| [Ilopango TBJ](maps/ilopango-tbj.png) | The nested thick contours around the caldera connect to smoothly spaced intermediate levels. The steeper northern side and broad southeast-trending distal ellipse persist. |
| [Laacher See](maps/laacher-see.png) | The proximal high-thickness oval remains displaced slightly east of the vent. Medial levels open along the northeast axis and the full field extends toward the distant northeastern stations. |
| [Mazama](maps/mazama.png) | The closed rim contours and downwind proximal shoulder remain. The medial western contours sweep past the Bolan Lake constraint without turning back southwest, and the full deposit extends northeast. |
| [Minoan](maps/minoan.png) | The western proximal and medial arcs remain broad across the measured islands. The outer curves widen gradually and retain the eastward ellipse. Individual stations introduce no visible kink in the 4 or 8 cm western side. |
| [Pinatubo, Layer C](maps/pinatubo-1991-layer-c.png) | The vent-scale 13 cm loop disappears. The larger west-side intermediate arc and the western offshore deposit retain their orientation. The targeted overlay resolves 13 cm between the standard doubling levels. |
| [Sakurajima An-ei](maps/sakurajima-anei.png) | The 64 and 128 cm curves cross the northeast source sector smoothly. The intermediate western shoulder contracts while the broad eastern fan and its distal orientation toward Honshu persist. |
| [Sakurajima Bunmei](maps/sakurajima-bunmei.png) | The opposing thick-curve hooks disappear. Near-vent loops widen smoothly into the easterly intermediate fan and elongated distal footprint. The west is sparsely constrained. |
| [Sakurajima Satsuma](maps/sakurajima-satsuma.png) | The central 32 cm curve encloses the reference vent and the nearby thick sections. The intermediate ovals rotate into the northwest–southeast full footprint with no narrow shoulder developing between levels. |
| [Tambora](maps/tambora.png) | The 64 cm loop near the vent opens smoothly into the broad western intermediate arc. The low contours retain their wide, rounded offshore reach. Only 26 stations constrain the entire fit. |
| [Younger Toba Tuff](maps/ytt.png) | The 256 cm contour follows the northwest–southeast source region. The 32 cm medial arc stays continuous across southwest Toba and opens into a broad distal northwest fan. Southwestern and remote oceanic extents remain uncertain. |

## Revised volumes

Each direct estimate integrates the pointwise median thickness over the whole Earth. The bracket gives integrals of the pointwise 25th and 75th percentile surfaces. Each classical estimate retains the mapped regional core, attaches the specified thinning law at the outermost eligible contour and adds the local excess once. The support rule and the fitted ranks are identical across the three curve families within a case. A site-bracket fallback is identified explicitly. [Contour selection and integration rules](../../../docs/methods/wrapped-volume.md)

| Eruption and thickness–√area plot | Whole Earth, km³ [Q25–Q75 maps] | Segmented exponential, km³ | Power law, km³ | Weibull, km³ | Fitting band, cm |
|---|---:|---:|---:|---:|---:|
| [Pinatubo, Layer C](../../../eruptions/pinatubo-1991-layer-c/results/wrapped-source-continuation/volume-methods/thickness-area.png) | 5.42 [4.32–6.94] | 5.24 | 40.3 | 5.08 | 0.297–13.5 |
| [Sakurajima Bunmei](../../../eruptions/sakurajima-bunmei/results/wrapped-source-continuation/volume-methods/thickness-area.png) | 0.586 [0.366–1.05] | 0.37 | 11.5 | 0.627 | 19–152 |
| [Sakurajima An-ei](../../../eruptions/sakurajima-anei/results/wrapped-source-continuation/volume-methods/thickness-area.png) | 4.02 [1.89–10] | 4.71 | 13.1 | 13.1 | 2.38–152 (site brackets only) |
| [Younger Toba Tuff](../../../eruptions/ytt/results/wrapped-source-continuation/volume-methods/thickness-area.png) | 1,621 [1,075–2,505] | 1,508 | 2,220 | 1,551 | 2–22.6 |

The power laws in these four cases diverge on an infinite plane. Their reported volumes use the finite area of Earth. An-ei’s fitted Weibull scale is unidentified and reaches the power-law limiting form. Its two equal estimates are one tail behaviour. An-ei’s coherent 95% volume interval spans 1.70–188 km³ and Bunmei’s spans 0.42–17.4 km³. Numerical convergence of the integrals leaves considerable uncertainty about which distal law is geologically appropriate. [An-ei parameters and diagnostics](../../../eruptions/sakurajima-anei/results/wrapped-source-continuation/volume-methods/volume-methods.json) · [Bunmei integration diagnostics](../../../eruptions/sakurajima-bunmei/results/wrapped-source-continuation/report.json)

## What the sampling can identify

A sharp bend inside a wholly unobserved central disk can arise from the radial basis alone. The revised isotropic basis matches value, slope and curvature at the nearest observation. The transport mean and angular terms still allow a real downwind peak. Locations of possible outlets carry no measurement of deposit thickness between them. A mapped active ring or independently measured continuous source with local sections retains its separate local excess. When an areal source has no local section in a training fold, the revised reference estimate conditions on regional fallout alone. The original fit measures sensitivity to a prior-only excess.

The additional upwind thinning uses one angular-support weight for each candidate transport direction. It disappears at the vent, along the crosswind boundary and in the far field. A sparsely sampled opposing sector can therefore narrow close to the source while retaining a distal fan informed by measurements. Sampling direction alone cannot identify a missing fan. The model can give a nearby station on one bearing more influence than its radial extent warrants. Directly inspected archives with site-specific recognition limits can test a predicted boundary. [Transport term and derivatives](../../../docs/methods/wrapped-angular-covariance.md) · [Archive evidence protocol](../../../docs/methods/archive-evidence.md)

## Deposits with known synthetic volumes

Ten frozen sampling networks give fourteen distinct network–truth pairs, including alternative continuations that produce the same observed data. Across four thickness levels and two independent quadrature scrambles, mean area intersection over union rises from 0.769 to 0.785. Mean pointwise 95% coverage over ground with at least 0.5 cm of true fallout stays near 91%. The median ratio of integrated median-map volume to known volume changes from 0.998 to 0.994. The nominal 95% coherent-field volume interval covers eight of fourteen truths in the original and nine in the revision on each scramble. The scrambles measure numerical repeatability on the same truths. They provide fourteen geological tests. The interval undercovers uncertainty about unknown deposits and tails. [Revised tests](known-volume.csv) · [Original tests](../known-volume.csv) · [Frozen observations and evaluation fields](../known-inputs)
