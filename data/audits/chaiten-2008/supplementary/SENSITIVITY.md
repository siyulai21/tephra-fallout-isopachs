# How two reconstructed β thicknesses and a forest description affect Chaitén

The β reconstruction changes the integral of the median thickness map by less than **0.5%** for every two-site placement tested. The mapped forest description has a larger effect if treated as a new local observation, with a **4.61% decrease**. Both findings are conditional on the historical fit, including how it handles reported minimum thickness. They cannot establish that either interpretation is correct.

[Input decisions and aliases](README.md) · [All 9 results and 10 probes](wrapped-sensitivity.csv) · [Signed baseline](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-west/before/README.md) · [Field identities](alternatives.csv)

The baseline is the **328-site** survey with the complete Alfano tables, before the additions at [Chumildén](../west/influence/README.md) and [Lago Teo](../teo/influence/README.md). Distinguish this from the [earlier map-based 328](../revisions/README.md). The 330-row tests here add two reconstructed β minima. Neither later site is present. The study tests the two β records together or separately and tests the forest description without those two records. Interactions with other additions remain unknown.

![Relative changes in the integrated quartile maps and selected field medians](relative.svg)

## Interpreting the differences

At the two workbook coordinates the baseline field medians are **3.31 cm at F23** and **16.60 cm at F43**. Adding the inferred β amounts of 1 and 17 cm yields 3.14 and 16.05 cm. The [arithmetic evidence](../loads/README.md) concerns an eruption phase. The field describes an asynchronously preserved composite. The [fitting convention](../../../../docs/methods/reported-minimum-fitting.md) uses the endpoints as point observations with local variation, so a reported minimum creates no hard floor in the estimated surface. The change in predicted composite thickness has no direct interpretation as the thickness of a missing phase.

Single additions are informative controls. F23 alone reduces the median-map integral by 0.87%, F43 alone increases it by 0.07%, and the joint change at the same positions is −0.35%. The separate changes do not add because each fit updates the same field. Moving only F23 to SM1.A even reverses the small net sign. The two-site placements consistently reduce the lower quartile integral by 1.7–3.2% and increase the upper by 1.6–2.2%. Field medians decline around F24 and F09 but rise at the paired TF symbol by as much as 7.8%.

The [forest challenge](../forest/README.md) imposes a **conditional 1–10 mm** range at the mapped VR1 centre. The reported distance and height conflict with the position, the phrase does not identify a complete section, and its relation to Swanson's paired plots is unresolved. With both observations included, their nominal centres are 130 m apart. The median field at VR1 goes from 52.6 to 48.5 mm while the 25th percentile after inclusion remains 32.7 mm. Replacing the paired TF observation entirely with VR1 gives 47.3 mm at VR1 and reduces the integral of the median map by 4.71% from baseline. This compares modelled field values with a hypothetical local bed range. It supplies no calibrated probability for that local statement and cannot settle which location or time the authors meant.

## All cases

Q25, Q50 and Q75 are Earth integrals of pointwise quartile maps in km³. A joint distribution of volume requires coherent draws over the full surface. All local outputs are quantiles of the latent field at fixed positions. The seven plotted sites use the workbook for F23 and F43, the original F24, F09 and TB02 records, the VR1 map point, and the common TF01–02 symbol. Changing an input position does not move the evaluation positions. Three further probes in the linked table use F23 SM1.A and the two F43 map positions.

| Case | Rows | Q25 | Q50 | Q75 | Q50 change | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `principal` | 328 | 0.26667 | 0.33986 | 0.44232 | — | 0.13 | 0.68 |
| `beta-direct` | 330 | 0.25898 | 0.33869 | 0.45154 | −0.35% | 83.85 | 1218.60 |
| `beta-F43-load-map` | 330 | 0.25807 | 0.33823 | 0.45189 | −0.48% | 78.01 | 1649.29 |
| `beta-F23-paper` | 330 | 0.26208 | 0.33988 | 0.44953 | +0.004% | 82.76 | 1317.42 |
| `beta-F43-name-map` | 330 | 0.25867 | 0.33857 | 0.45175 | −0.38% | 79.91 | 1281.71 |
| `beta-F23-only` | 329 | 0.25482 | 0.33690 | 0.45394 | −0.87% | 87.85 | 14991.66 |
| `beta-F43-only` | 329 | 0.26720 | 0.34011 | 0.44214 | +0.07% | 72.87 | 1080.34 |
| `forest-extra` | 329 | 0.23512 | 0.32419 | 0.45666 | −4.61% | 73.01 | 1094.96 |
| `forest-instead` | 328 | 0.23480 | 0.32385 | 0.45640 | −4.71% | 73.51 | 1050.26 |

The baseline loads the archived posterior and integrals. Other rows refit all included observations with the wrapped angular model, automatic local-direction continuation and accelerated solver. All reported numerical tests pass. The largest relative quadrature refinement is 4.77 × 10⁻⁷ or less. These checks address numerical stability and do not measure model adequacy. We did not regenerate cross-validation, maps or volume draws for each variant. Times measure only the scored stage of each run on a shared host. Elapsed times include pauses of about seven minutes during F43 Fig. 6d and nearly four hours during F23 alone.

## Reproduce

From the repository root, verify the signed baseline, recompute the input identities, check numerical status and regenerate the figure in memory. This requires no fitting.

```bash
.venv/bin/python -m benchmarks.andes_chaiten_supplementary_results
.venv/bin/python -m pytest -q tests/test_andes_chaiten_supplementary*.py
```

A full replay also needs the frozen model source from git history and the archived baseline. Use a fresh checkpoint directory for an independent calculation. Reusing that directory resumes matching work. The final comparison checks solver and input identities, the three integrals and all 30 local quantiles with a relative tolerance of 10⁻⁶.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
engine=$(mktemp -d)
git archive 5570b366e13399526e18171dbd93b0278c415418 src data/datasets.json | tar -x -C "$engine"
before=comparisons/wrapped-angular-covariance/chaiten-west/before
trial=results/andes/supplementary-replay
PYTHONPATH="$engine:$PWD" .venv/bin/python -P -m benchmarks.andes_chaiten_supplementary --fields \
  --principal "$before" --checkpoints "$trial" --output "$trial/fields.csv"
.venv/bin/python -m benchmarks.andes_chaiten_supplementary_results --replay "$trial/fields.csv"
```
