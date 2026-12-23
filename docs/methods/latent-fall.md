# Inferring a missing fall from whole deposits

**Development only.** Use this option when stratigraphy suggests a distinct, poorly sampled contribution. An underestimated tail of the main fall, preservation, pooling and reworking can give the same signal. Thickness sums alone cannot assign an origin to the additional field.

## Model and use

Start with the [joint method](joint-phases.md). List directly mapped packages under `--phases` and supply one additional name with `--latent-phase`. The joint model treats **all standalone undifferentiated beds as totals** by default, with or without a latent package. Resolve known partials, overlaps and alternatives first. ALL must cover the extra package. An explicit subset constrains only that subset. Every measured sum enters once, with intervals and upper limits intact and [minima fitted at threshold](reported-minimum-fitting.md). Do not subtract the mapped fields and fit the positive residuals.

The mapped units retain their individual Angular Reach + gap thinning fields and monotone log-thickness recalibration. Add one positive field in vent-centred equal-area coordinates (east and north in km)

```text
log G(x) = log A − ||x/L||^p + v · (x/L)
v = 0.9 w / sqrt(1 + w · w)
```

Fit log amplitude, log length and both components of w simultaneously with the mapped units' calibration, through the original log-sum likelihood. At the default p = 1.5 the peak lies along v at distance L (||v||/p)², below 0.36 L. Strict log concavity keeps each superlevel set convex. A detached high, nearly circular dispersal or excessive reach may still be geologically implausible. Report its proximity to contributing locations separately from support by phase measurements.

[Training scales](../../src/empirical_isopach/models/latent.py) use only uncensored, non-minimum readings that include the extra unit under **every** interpretation. Require six readings, four distinct locations, two-dimensional spread and full column rank for intercept, radius to power p, east and north. These checks do not establish phase identifiability. Let M be the exponential of median log thickness and L₀ the larger of half the median positive distance and a third of its 90th percentile. Penalize half the sum of squares of A/(5M), log₂(L/L₀) and w. Bound log(A/M) to [−18, ln 100], L/L₀ to [0.2, 3] and each w component to [−5, 5]. Without exclusive evidence, refuse a positive fit if it fails to improve the reoptimized zero-field objective by more than 10⁻⁶. This numerical check cannot establish detection.

## Tambora 1815

Reproduce from the [register](../../data/inputs/tambora-phases.csv) and [section audit](../../data/audits/tambora-1815/sequence/README.md) at base `7a7a546d`. Prepare a scenario copy from the repository root. Leave the register unchanged.

```python
import csv
from pathlib import Path

source = Path('data/inputs/tambora-phases.csv')
with source.open() as records, Path('scenario.csv').open('x', newline='') as out:
    rows = csv.DictReader(records)
    writer = csv.DictWriter(out, fieldnames=rows.fieldnames, lineterminator='\n')
    writer.writeheader()
    for r in rows:
        if r['PhaseAttribution'] == 'ambiguous':
            assert r['SectionID'] == 'T7S1' or r['EvidenceID'] == 'TB141/142'
            continue
        if r['Phases'] in ('F5', 'F6'):
            r.update(Phases='Late', Kind='lower_limit', Limit_cm=r['Thickness'],
                     Thickness='', ThicknessCompleteness='minimum')
            r['Reference'] += ' Component used once as a minimum on combined late fallout.'
        if r['EvidenceID'] == 'SU-1B':
            r.update(Phases='ALL', SequenceScope='cumulative_all')
            r['Reference'] += ' Minimum on total, distinct local upper fall.'
        writer.writerow(r)
```

```sh
tephra-isopachs joint scenario.csv --phases F1 F2 F3 F4 --latent-phase Late --output results/late
tephra-isopachs joint scenario.csv --phases F1 F2 F3 F4 --latent-phase Late \
  --exclude SC01-F5 --exclude SANG-F6 --output results/hidden
```

Of 154 rows, omit the four ambiguous T7S1 and TB141/142 interpretations. Use 128 F1–F4 readings, two F1–F4 minima, one whole-deposit minimum, 17 undifferentiated totals (15 measurements, H07 interval and GR minimum) and two late constraints. F5 at Tandjung Sarokaja and F6 at Sanggar are distinct components. Each supplies one minimum on all late fall at its own location. Neither measures co-ignimbrite fallout separately. The second command removes both while retaining mapped readings at Sarokaja.

| Conditional fit | Bulk km³ | Additional km³ | Mean absolute log error | Within ×2 |
|---|---:|---:|---:|---:|
| Previous F4 onward pooled | 19.99 | — | 1.414 | 2/15 |
| Extra field without late labels | 47.31 | 42.88 | 0.606 | 8/15 |
| Extra field with two late minima | 45.23 | 40.48 | 0.557 | 9/15 |
| Slower pooled tail | 87.87 | — | 0.541 | 9/15 |

Use [spatial_folds](../../src/empirical_isopach/core/validation.py) on just the 17 totals in canonical order. Remove one of four groups at a time, recompute training scales and calibration, hold mapped bases and other evidence fixed. Score only the 15 measurements in natural logs. All four reach GR and miss H07. This is unbuffered development evidence. The length reference originally used the median alone. After a synthetic failure on unevenly spaced radii, adding the outer scale changed the two-minimum error from 0.605 to 0.557. The slower pooled control adds d log(1 + exp(pivot − z)) to the calibrated log thickness z of the pooled unit, with d in [0, 0.85] and penalty 0.5(d/0.4)². It places 56% of the volume beyond the farthest undifferentiated site (602 km), versus 15% for the additional field.

**Reasons to defer attribution.** All 41 phase levels from 0.1 cm through the doubling levels close singly, with five inward bends ≥20° on 2% perimeter chords inherited from F3 and F4 and none ≥45°. The inferred field peaks 48 km west of the vent and reaches 409 km east at 1 cm. It gives 9.49 cm at the western 20 cm F5 bed. Omitting the whole section and Sanggar gives 13.03 cm. Removing the four related H07/H11–13 reports gives zero hits among their three measured values. Withholding the northwest quadrant leaves too little support to fit. Changing p to 1 or 2 gives totals of 73.20 or 43.07 km³. These scenarios illustrate sensitivity. They give no uncertainty bounds.

Increasing the thin end of the **F4 base** by the same soft adjustment with d = 0.45 before recalibration gives 61.29 km³, only 25.09 km³ late, the same nine held-out hits and 34/39 direct F4 training hits (down from 39/39). A synthetic single broad plume fitted with an overly short base produces a spurious 48.28 km³ extra field. At Pollena the method misses known ash when 37 paired readings become totals and all separate ash labels are hidden. Require independent stratigraphic checks before interpretation. Retain the [published method](gap-thinning.md) and volume.
