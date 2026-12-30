# New field sections in Kyushu, Alaska and Nicaragua · 30 December 2026 UTC

## Comparison plan

Use [the preceding catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ae0f2a4b660dd50675555a69a5e51dfd98dfa661)
and the registered Steered Phase Shapes options. Compare bulk volume, terminal
contribution, retained layers and mapped contours. Compare section errors on
the new spatial blocks and outer quarter with identical held-out old sections
in both editions. Report bound violations separately. Do not use scores or
agreement with an expected volume to decide which observations to keep.

* [Kikai](kikai-akahoya/excavations.md) — omit the nine sections, omit Kiriki,
  retain only its east face or only T9 there, omit Kawakubo, mark Tachizuka and
  Kawakami partial, or restrict additions to sections with named opening beds.
  Check omission of Kawakubo A and Nekozuka for disturbance.
* [Aira](aira-osumi/hagigamine.md) — omit the new section or weaken its minimum to 25 or 15 cm.
* [Aniakchak](aniakchak-1931/FIELD.md) — omit either or both sites, reduce the
  Cobweb threshold to 1 cm as a stress test or treat the pit as a 200 cm minimum.
* [Cerro Negro](cerro-negro-1995/collectors.md) — omit the scoria cap if clinker
  is responsible or halve the inferred primary share as a stress test.
* [Reventador](reventador-2002/towns.md) — retain qualitative reports outside
  the fit. A town report alone supplies no detection threshold.

## Published results

The field reports add 23 readings at 13 sections. Kikai contributes 19 readings at nine sections, including three walls at one site proxy. Its historical 189-point Unit A survey excludes the later ash. Use the [phase CSV](../inputs/kikai-akahoya-phases.csv) and the [whole sections](../../docs/sections/kikai-akahoya.json) for the new Kikai evidence. Four additional survey rows bring the [master](../all-observations.csv) to 9,754. The Atlas master download supplies their full references.

Volumes are bulk km³. The tail is already included in Single. Joint is an alternative reconstruction. No vent moved or previously supported layer disappeared.

| Eruption | Sections added / revised | Single | Single tail | Joint |
|---|---:|---:|---:|---:|
| [Aira](../../eruptions/aira-osumi/README.md) | 1 / 0 | 310.598 → 310.657 | 113.134 → 113.243 | 301.996 → 301.766 |
| [Aniakchak](../../eruptions/aniakchak-1931-t1/README.md) | 2 / 0 | 0.33860 → 0.33122 | 0.10631 → 0.09730 | 0.65412 → 0.53408 |
| [Cerro Negro](../../eruptions/cerro-negro-1995/README.md) | 1 / 0 | 0.0058737 → 0.0058416 | 0.0014669 → 0.0014672 | – |
| [Kikai](../../eruptions/kikai-akahoya/README.md) | 9 / 0 | 131.733 → 132.114 | 33.997 → 34.169 | 178.912 → 161.685 |

**Kikai D is newly mappable but weakly constrained.** Nine named ash readings support [the layer](https://siyulai21.github.io/tephra-fallout-isopachs/#kikai-akahoya/D). Of 18.584 km³, 17.846 (96%) comes from extrapolation beyond the 11.88 cm join. The broad offshore contours have little direct support. The mapped subtotal increases from 6.21 to 24.88 km³ and unassigned fallout decreases from 172.70 to 136.80. The subtotal therefore compares different groups of beds. A0 and A2 remain pooled. Local Kiriki and Kawakami labels do not establish regional correlations.

Aira retains an eastward thick core with a broad distal envelope. The model predicts 731 cm at Hagigamine, where only the first 30 cm of exposed depth is required. Aniakchak's near-vent contours still rely on truncated exposures, with just two complete logs. The joint map covers T1 and T2. The two T3 minima cannot resolve its footprint. Cerro Negro's westward lobe has no thin-side control. All 86 sections supply minima.

## Matched predictions

Each entry gives common section count and previous → current mean absolute natural-log error. Lower is better. Hold out every bed at each current test position together. Apply the same section IDs to the prior edition, train each edition separately and compare unchanged sections with predictions in both. Use the publisher's 161 × 240 validation grid and segmented fields. These are development comparisons. The outer quarter overlaps the four spatial blocks.

| Evidence | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Aira | 96 · 0.824 → 0.824 | 60 · 0.567 → 0.567 | 96 · 0.784 → 0.784 | 60 · 0.550 → 0.551 |
| Aniakchak | 1 · 0.187 → 0.083 | 1 · 0.638 → 0.652 | 1 · 0.121 → 0.295 | 1 · 0.183 → 0.061 |
| Cerro Negro minima | 85 · 0.148 → 0.147 | 22 · 0.495 → 0.493 | – | – |
| Kikai | 114 · 1.420 → 1.458 | 64 · 1.133 → 1.755 | 114 · 1.362 → 1.137 | 64 · 1.305 → 0.931 |

Cerro Negro scores only shortfall below a minimum. The other rows use measurements. On the same splits Aniakchak Single shortfall at 57 old minima changes from 0.732 to 0.684 and at 15 outer minima from 0.713 to 0.702. Kikai Single shortfall falls from 0.124 to 0.114 at 202 minima but rises from 1.809 to 2.315 at the three outer minima.

The published splits and eligible samples change with the inventory. Compare the following measured-section results with the matched scores above. Aniakchak now scores two measured logs on blocks and still just one on the outer quarter.

| Published scores | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Aira | 0.824 → 0.824 | 0.567 → 0.567 | 0.784 → 0.784 | 0.550 → 0.551 |
| Aniakchak | 0.213 → 0.330 | 0.373 → 0.652 | 0.156 → 0.380 | 0.439 → 0.061 |
| Kikai | 1.402 → 1.428 | 1.290 → 1.755 | 1.361 → 1.109 | 1.375 → 0.931 |
| Cerro Negro minima | 0.156 → 0.145 | 0.495 → 0.493 | – | – |

Phase predictions have additional gaps. On blocks, measured packages scored 162/183 for Aira, 24/24 for Aniakchak and 235/320 for Kikai. Kikai lacks predictions for all four package ranges and one upper limit. For D only Tachizuka was predictable, 10.97 cm against 35 cm. Withholding five D sections in block 1 or three in block 3 left too little support to predict the omitted beds.

## Local sensitivity checks

Use the registered options on alternative phase tables. These diagnostic volumes are in km³, Single then Joint. Omitting all additions recovers each previous fit.

* At Kikai, omitting Kiriki gives 131.734 and 160.640. Retaining only the east face there gives 132.278 and 161.883, or only T9 gives 131.983 and 161.409. Omitting Kawakubo gives 131.654 and 155.941. Treating the two complete plateau profiles as partial gives 132.297 and 161.227. Keeping only additions with named opening pumice gives 131.951 and 159.890. Omitting Kawakubo A and Nekozuka gives 131.975 and 155.884.
* At Aira, replacing 30 by 25 cm gives 310.652 and 301.756. At 15 cm the estimates are 310.634 and 301.715.
* At Aniakchak the Half Cone pit accounts for most of the joint change. Without it the estimates are 0.33779 and 0.65359. As a minimum the pit gives 0.34605 and 0.65738. Omitting Cobweb gives 0.33178 and 0.53408. Weakening it to 1 cm gives 0.32415 and 0.53408.
* At Cerro Negro the model predicts 16.24 cm at La Mula. Halving the conditional bound gives 0.0058174. If clinker explains the cover, omission gives 0.0058737.

### Exploratory follow-up on Kikai

On the same 64 outer measurements the native Single error improves from 1.381 to 1.304 but the segmented prediction deteriorates from 1.133 to 1.755. The mean signed log error moves from −0.761 to −1.509. For example, at KH76-2-7 (12 cm), the withheld fit predicts 3.43 cm before extrapolation and 0.027 cm after, down from 5.44 and 0.100. These are withheld predictions, distinct from the published full fit. Omitting Kiriki still gives 1.762 and adding only Kiriki to the prior data gives 1.741. No single trench explains the shift. The joint outer score improves, with only three outer minima to check shortfall.

### Other field checks

* [Shikotsu](shikotsu-1/map-registration.csv) — [Yamagata (2000), Fig. 4](https://juen.repo.nii.ac.jp/record/4757/files/kiyo19_2-04.pdf#page=4) prints 55 and 114 cm at Y00-003 and Y00-004. Refitting the [existing transformation](../../benchmarks/japanese_caldera_field_maps.py) with the 13 lake shoreline controls alone moves the picks by 1.12 and 1.25 km. The latter ends up 1.80 km from S020. Neither station can be uniquely reconciled with S020 inside the existing 3.5 km screen. Keep both outside the fit.
* [Sunset Crater](https://doi.org/10.1007/s00445-026-02042-z) — Fig. 2 omits upper ash from the overview pits. The drawings do not demonstrate additional complete totals. No change.
