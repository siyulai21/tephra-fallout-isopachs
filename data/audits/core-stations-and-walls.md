# Core positions and excavation profiles

31 December 2026 UTC · [Earlier edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e0941f2abbf95105c4f95d908037e23129ef38b3) · [Revised inputs](https://github.com/siyulai21/tephra-fallout-isopachs/commit/6336304976fccdf91b697436478c595472713052)

**68 distinct readings changed.** The register gains 43 readings at 42 sections. Of 23 relocated cores, five also have revised thicknesses or limits. One phase association became tentative and one patch was withdrawn. The master survey gains 25 rows and loses one. The 17 Kikai additions belong in the full reconstruction. Its 189-point opening survey keeps its original scope.

## Bulk volume and coverage

Volumes in km³ come from the section-based SPS maps. The Single tail is the part beyond the join. Joint includes unassigned ash. The final columns show the outer displayed contour in cm and the number of modeled section positions it encloses, counting separate sections that share a proxy.

| Field evidence | Single | Single tail | Joint | Single coverage | Joint coverage |
|---|---:|---:|---:|---:|---:|
| [Sakurajima Satsuma](sakurajima-satsuma/osumi.md) | 8.130 → 7.798 | 4.187 → 4.198 | 9.072 → 8.902 | 8 · 149/152 | 4 · 150/152 |
| [Kikai Akahoya](kikai-akahoya/ishibachidani.md) | 135.913 → 135.735 | 35.570 → 35.649 | 168.284 → 168.170 | 1 · 413/424 | 1 · 408/424 |
| [Los Chocoyos](los-chocoyos/README.md) | 703.530 → 681.731 | 365.779 → 362.740 | 698.016 → 775.822 | 1 · 99/100 | 1 · 100/100 |
| [Mount St. Helens](mount-st-helens-1980/ECOLOGY.md) | 1.788 → 1.826 | 0.486 → 0.501 | 2.013 → 2.054 | 0.5 · 260/357 | 0.5 · 266/357 |
| [Tajogaite](tajogaite-2021/CORAZONCILLO.md) | 0.03259 → 0.03274 | 0.01252 → 0.01261 | 0.03397 → 0.03408 | 0.5 · 285/288 | 0.5 · 285/288 |
| [Shikotsu](shikotsu-1/tokachi-1972.md) | 354.005 → 353.742 | 44.419 → 44.325 | 200.709 → 202.182 | 8 · 430/444 | 8 · 422/444 |

## Matched holdouts

Mean absolute log errors for unchanged measured sections, with paired counts in parentheses. Lower is better. Apply the revised four geographic blocks and outer quarter separately to each register by SectionID. Keep all beds at a section together. P34 is available for training only in the earlier register. Refit at validation resolution (161 × 240) and pair whole-section errors by fold and section for each model. Exclude changed targets, ignoring differences in citation and site text alone. Joint may lose support in a training fold. These are development comparisons. The [published scores](../../comparisons/joint-scores.csv) and [case pages](../../eruptions/README.md) use each edition’s own folds and eligible targets.

| Deposit | Single blocks | Single outer quarter | Joint blocks | Joint outer quarter |
|---|---:|---:|---:|---:|
| Satsuma | 0.907 → 0.912 (67) | 1.453 → 1.531 (16) | 0.723 → 0.701 (21) | 0.975 → 0.982 (16) |
| Kikai | 1.389 → 1.388 (122) | 1.442 → 1.536 (74) | 1.189 → 1.193 (122) | 1.186 → 1.185 (74) |
| Los Chocoyos | 1.225 → 1.272 (43) | 0.886 → 0.915 (15) | 1.217 → 1.301 (38) | 0.778 → 0.774 (15) |
| Mount St. Helens | 1.270 → 1.261 (218) | 1.750 → 1.726 (67) | 1.408 → 1.403 (168) | 1.688 → 1.678 (67) |
| Tajogaite | 0.535 → 0.536 (263) | 1.063 → 1.081 (72) | 0.574 → 0.572 (263) | 1.139 → 1.143 (72) |
| Shikotsu | 0.648 → 0.654 (233) | 1.691 → 1.663 (57) | 0.725 → 0.728 (233) | 2.164 → 2.185 (57) |

The two Single distal improvements are Mount St. Helens and Shikotsu. At Los Chocoyos the published Single distal score barely changes (0.812 on 23 measurements to 0.811 on 20). Error increases on the 15 unchanged targets. The largest individual increase there is at RC13-140. For the six unchanged Shikotsu distal minima, mean Single violation falls from 2.454 to 2.380. Kikai’s four distal minima worsen from 1.583 to 1.668 and its 13 intervals from 0.669 to 0.720. The five Kikai upper limits improve from 0.037 to 0.013.

## What controls the result

Each comparison changes only the specified evidence on a copy of the revised phase register and uses the default section reconstruction. Pairs give Single / Joint volume in km³. The evidence decisions preceded the fits.

**Los Chocoyos.** V28-140 adds 2 cm. U1319A adds a tentative 2–3 cm Y8 correlation with discrepant iron. P34 was a 1 × 3 cm patch within lutite. Omitting the two additions gives 691.3 / 778.8. Omitting only U1319A gives 676.7 / 766.1. Reverting the 23 positions gives 692.0 / 798.0. Reverting the five thickness decisions at their improved positions gives 696.5 / 695.6. Removing the two existing Caribbean 1 cm beds G16 and G17 together gives **1030.5 / 981.5**, exceeding the 20% sensitivity threshold in both reconstructions. Independent Caribbean constraints matter more than resolving either new core alone.

**Exploratory checks on individual cores.** Replacing the V18-340 (P05) minimum of 8 cm beneath mixed sediment with the earlier 5.5 cm alone gives 685.5 / 708.1. Much of the Joint increase depends on this contact. Restoring P04 from 2 to 4 cm gives 707.6 / 818.1. Removing just G17 gives 873.4 / 838.5. These responses interact and cannot be added. Only 52.8 of 775.8 km³ is resolved as H.

**Satsuma.** Fourteen nearby Haramura verticals constrain one excavation. Omitting the group gives 8.147 / 9.123. Keeping just J13 or just J19 there gives 8.224 / 9.208 or 8.120 / 9.122. Treating all twelve bounded IX sections there as partial gives 8.059 / 8.870. The location and number of profiles matter more than the new Takayoshi B host ceiling (7.869 / 8.940 without it). The tail grows slightly despite the fall in total volume.

**Kikai.** The 17 partial sections include seven opening pumice intervals. Keeping just ISH3, FUN3 and TYBH6 among the additions gives 136.272 / 168.501. Leaving the seven unassigned gives 135.735 / 168.181. Omitting the disturbed U1428A core gives 133.233 / 163.021. Each group shares an excavation location, limiting spatial independence.

**Mount St. Helens.** The new forest plots and three colony estimates constrain the May 18 total. Removing the two deep plots gives 1.809 / 2.037. Removing the July pair gives 1.810 / 2.035. Further checks using a minimum for DR, half the surviving DP threshold, or minima for both July estimates give 1.831 / 2.060, 1.820 / 2.047 and 1.826 / 2.059 respectively. The location conflicts at SP and SR remain unresolved.

**Tajogaite.** The two disjoint beds at DSLP-7 supply one local minimum of 24.5 cm beneath lava. The Single map gives about 13 cm there. Removing this section returns the earlier volume. Keep the property location and the incomplete middle bed explicit.

**Shikotsu.** Omitting the Biratori interval restores both earlier volumes. Reverting only S222’s tentative phase link has no effect at the displayed precision. Two full texts became accessible after the [Tokachi search](shikotsu-1/tokachi-1972.md). [Sekine et al., pp. 93–95, Figs. 5–7](https://nagoya.repo.nii.ac.jp/record/26272/files/092-097_2016.pdf#page=2) show Spfa1 below flow deposits at Fujino. The OKP1 leader reaches a thin horizon at the boundary. The adjacent 20+ cm bracket cannot securely be assigned to the fall bed alone. The OKP2 pollen and dating samples likewise do not isolate its thickness. [Gai et al. (2021), NP02](https://doi.org/10.1029/2021JB022068) confirm the existing 7 cm layer at 220–227 cm. Keep the deeper 391–395 cm bed separate.

## Map and download checks

Compared Single and Joint sums at full, regional and near-vent scales with the sites toggled. The displayed levels close as single loops. Satsuma extends southeast offshore. Kikai has a slight inward bend in Single. Sparse marine control leaves long extrapolations in both. At Los Chocoyos the nested inner contours overlap closely, while Gulf and Caribbean support is sparse. The Mount St. Helens maps extend east with a broader proximal shoulder in Joint. Both miss the 95% coverage target at the 0.5 cm display floor. Tajogaite extends southwest over the sea. Shikotsu has a large offshore lobe and a 152 km³ gap between the models. The Biratori proxy alone cannot resolve that uncertainty.

All six Joint maps retain their supported layers. The Atlas returned all 66 added or revised sections by ID. The evidence downloads match 2,070 register rows and the master download matches 10,163 survey records with citations. [Calbuco](calbuco-2015/ROMERO.md) remains an audit only. The two map offsets do not support transferring both stacks to the candidate sampled sections.
