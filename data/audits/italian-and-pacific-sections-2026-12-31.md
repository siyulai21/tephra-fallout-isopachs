# Italian and Pacific fallout sections · 31 December 2026

Seven existing surveys gain **34 sections** and retire **three probable repeats**. Eight more sections change in place. These **45 decisions** count each physical site once. The [master table](../all-observations.csv) grows from 10,468 to 10,499 observations. The phase tables replace ten Italian readings with 19, add 31 elsewhere and revise Calbuco C32 in place. Net growth is 40 phase readings. No vents moved.

## Field decisions

| Survey and primary evidence | Change and main uncertainty |
|---|---|
| [Campanian Ignimbrite](Campanian-Ignimbrite/occurrence-review/rosi.md) | Pair two maps by station. Resolve six undivided logs, replace the Voscone minimum, retire three probable repeats and add three southern exposures. The 130 cm at Voscone comprises two measured packages. The sum bounds the whole deposit from below. |
| [Hudson 1991](hudson-1991/PHASES.md) | Nine Phase II intervals from road distances around Lago General Carrera give conditional minima for the entire event. The original odometer origin and road alignment remain uncertain. |
| [Mazama](Mazama/LAKE-TRANSECT.md) | One 1–10 cm interval at Wigwam River and three conditional ceilings in Oregon soil profiles. No individual phase is secure. |
| [Aira](aira-osumi/itai.md) | Four nearby excavation columns exclude redeposited ash. Biwa BB55 measures 44 cm in a separate core. Lake focusing remains possible. |
| [Shikotsu](shikotsu-1/imai.md) | Eleven ranges and one open base at Mukawa (≥164 cm). The ledger also retains seven held stations and twenty sample occurrences without a usable log. |
| [Calbuco 2015](calbuco-2015/VALLE_ULMOS.md) | C32 may represent B+C+D at the pass. The nearby C33 has the same thickness. Keep a single 0.50 cm observation here with ambiguous attribution. |
| [Sunset Crater](sunset-crater-1085/README.md) | Cinderhill MU20 contributes ≥114 cm under a local retention assumption. Downslope movement could inflate the deposit. |

## Published changes

Compare [the previous catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a27fabade74b5f4deccc6ffa17bcdc64aa78ce2f) with the updated [whole sections](../../comparisons/principal-volumes.csv) and [joint fits](../../comparisons/joint-volumes.csv). Volumes are bulk km³. Tail is the percentage of current single-field volume beyond the join. Errors are mean absolute log distances on measured whole sections after extrapolation. Smaller values mean closer predictions. Scores in this table use each release's own eligible sections and folds.

| Survey | Single | Joint | Tail | Single spatial blocks | Single outer quarter | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Campanian | 475.571 → 473.868 | 373.339 → 374.382 | 30.7% | 1.467 → 1.643 | 0.842 → 0.866 | 1.885 → 1.790 | 0.720 → 0.693 |
| Hudson | 6.849 → 6.356 | 5.675 → 5.638 | 45.3% | 0.416 → 0.419 | 0.512 → 0.490 | 0.415 → 0.437 | 0.443 → 0.444 |
| Mazama | 142.412 → 142.324 | 141.069 → 140.999 | 24.6% | 0.846 → 0.857 | 0.792 → 0.792 | 1.090 → 1.105 | 0.773 → 0.774 |
| Aira | 289.299 → 290.775 | 269.741 → 267.822 | 31.9% | 0.788 → 0.806 | 0.535 → 0.540 | 0.727 → 0.714 | 0.557 → 0.563 |
| Shikotsu | 359.737 → 358.813 | 201.032 → 198.739 | 12.4% | 0.640 → 0.627 | 1.433 → 1.234 | 0.660 → 0.670 | 1.844 → 1.862 |
| Calbuco | 0.35637 unchanged | 0.32318 unchanged | 20.6% | 0.692 unchanged | 0.939 unchanged | 0.642 unchanged | 1.119 unchanged |
| Sunset | 0.66151 → 0.65840 | 0.49425 → 0.49436 | 38.1% | 0.710 → 0.744 | 0.175 → 0.244 | 0.550 → 0.550 | 0.798 → 0.798 |

### Same targets and folds

For a local comparison, take each new section mask from [the publisher](../../scripts/publish_phases.py) back to the previous phase table by SectionID. Withhold Italia60 with 31, 61 with 30 and 63 with either 15 or 16. Reconstruct each training set with the same primary settings at 161 × 240 validation resolution. Pair the section errors by fold, ID, constraint kind and field, keeping only unchanged records apart from names and citations. No parameter changes followed these checks. These comparisons reuse evidence from development.

* Campanian measured block error rises from 1.482 to 1.643 on 137 common single-field targets. T1-TR172-42 in block 1 has the largest change (+0.971). The joint spatial score also worsens on the same 124 eligible targets (1.848 → 1.902), despite the improvement in the published comparison with 137 current targets. The single-field minima and ranges worsen from 0.302 to 0.408 and 0.874 to 1.071. Joint range error rises from 1.098 to 1.155. Distal changes are smaller. Of 374.4 km³ joint volume, 360.8 remains unassigned.
* Hudson has 97 paired block measurements (0.419 → 0.419 single, 0.433 → 0.437 joint). On 27 matched distal measurements the single score improves from 0.495 to 0.490. Block minima worsen on 52 targets (1.488 → 1.546 single and 0.671 → 0.724 joint). Check N02, N08 and core PC0607B before treating the road survey as independent corroboration.
* Shikotsu's single distal improvement holds on 62 common targets. S197 improves by 1.054. Joint distal measurements worsen slightly and six joint minima worsen from 3.513 to 3.543. Aira’s paired single distal mean improves from 0.535 to 0.529 on 65 measurements, but its 26 spatial intervals worsen from 0.230 to 0.261. Mazama changes by less than 0.02 on each paired mean. Calbuco is numerically unchanged.
* Sunset has only three measured block targets and two outer targets. SC039 contributes the largest deterioration in both. Mean block error against 105 common single-field minima rises from 0.149 to 0.191. Joint errors barely change. No single-field volume moves by 10%.

### Sensitivity to interpretation and location

Local checks vary one assumption at a time in copies of the phase tables and call the same section reconstruction. Values below are single / joint bulk km³. The released estimates use the field decisions above.

* **Campanian.** Omit the three new southern exposures for 477.80 / 373.90 or shift them to the printed grid for 473.15 / 374.32. Restore old Voscone alone for 473.96 / 374.31 or reinstate all three potential repeats for 472.66 / 371.38. Withhold both northern ambiguous sites for 473.30 / 372.82, or Tufarella alone for 473.71 / 373.74.
* **Hudson.** Omitting the nine bars reproduces 6.849 / 5.675. Moving the two mileage origins together to the lower or higher alternatives in the road audit gives 6.457 / 5.409 and 6.130 / 5.594. Position matters even when every thickness is held fixed.
* **Mazama.** Without Wigwam the result is 142.31 / 140.93. Using only its 10 cm ceiling gives 142.32 / 141.03. Omitting all three new soil ceilings gives 142.40 / 141.13.
* **Aira.** Omit BB55 for 290.21 / 266.26, all four Itai profiles for 289.90 / 271.54 or retain only O16 at Itai for 290.05 / 269.58. The four columns sample a single excavation area.
* **Shikotsu.** Omitting Imai 11, 19, 31 and B gives 357.23 / 198.99. Omitting all twelve recovers 359.74 / 201.03.
* **Calbuco and Sunset.** Removing the C32 correlation reproduces both released volumes. Weakening MU20 to the 12 cm visible against the scale gives 0.65833 / 0.49436. Dropping MU20 gives 0.66151 / 0.49425.

## Publication checks

All seven cases retain their supported joint components. The Atlas showed the 42 added or revised sites with the expected readings, directions of bounds and section status. The seven cited phase downloads matched 2,663 phase records. The master download matched all 10,499 rows. Whole and joint views at full, regional and vent scales retain sparse distal coverage, particularly offshore Shikotsu. At 0.5 cm the Calbuco and joint Sunset contours still leave some stations outside. At Sunset the regional frame compresses the small footprint. Keep those limits in view when comparing extrapolated areas.
