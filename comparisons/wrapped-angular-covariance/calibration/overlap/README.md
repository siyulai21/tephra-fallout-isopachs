# Shared survey locations and the weight of related eruptions

The [field comparison](../field/README.md) gives each of 29 eruptions equal weight. Several eruptions were surveyed at some of the same sites. This audit asks how much an alternative grouping changes the comparison of geographic and outer-distance forecasts. All scores use the same 696 matched measurements. The grouping checks are exploratory.

## How often is a position reused?

The [position inventory](positions.csv) lists every accepted record with another location within one metre in the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). It retains the longitude, latitude, original site label, input row, evidence ID and geographic fold. Compare exact decimals, the same coordinates parsed as double-precision numbers, and connected groups under a one-metre WGS84 geodesic tolerance. A location used by three eruptions contributes one location and three eruption–location pairs.

| Matching rule | Unique positions among 3,718 rows | Positions used by multiple eruptions | Eruption–location pairs at those positions |
|---|---:|---:|---:|
| Exact decimal values | 3,657 | 56 | 115 |
| Same binary64 values | 3,646 | 66 | 136 |
| Within one metre | 3,643 | 68 | 141 |

The distinction between decimal and binary equality arises at Sakurajima, where some tables serialize the same coordinates with extra trailing digits. The largest separation in any one-metre group is only 2.32 mm. The broader rule recovers near matches at Chikyu C9001C, ODP Hole 794A and a Mocho locality. These differences in numerical precision tell us little about the physical accuracy of the original positions. Printed coordinates may refer to nearby field sections, campaign hubs or the same core sampled for different eruptions. The selected tolerance can miss offsets caused by map registration, rounding or alternative site coordinates.

At binary64 precision the Campanian Ignimbrite and Minoan records share 14 positions. Huilo and Neltume share 11, and Sakurajima An-ei and Bunmei share 13. Each eruption is fitted separately. A repeated location can link field campaigns, preservation conditions and scoring errors across cases even when every held-out observation is properly separated from its own training set.

Two additional exact ties occur **within** the Campanian case. Moschiano 2 and Italia47 share a printed location, as do S Angelo and Italia60. The [locality ledger](../../../../data/audits/Campanian-Ignimbrite/second-review/localities.csv) distinguishes field-linked Plinian minima from anonymous compilation readings with coordinates given to 0.01°. Both pairs stay together in geographic fold 2. Their independence as physical sections remains uncertain. Recovering the original sections behind Italia47 and Italia60 would help resolve it.

## Sensitivity of the comparison

Each row gives the **outer minus geographic** change. Positive log loss means the outer forecast performed worse. Compute per-eruption scores using equal weights on the populated geographic blocks or on the individual measurements as in the [paired study](../field/README.md). Then average the case differences within each group and weight groups equally.

| Weighting across cases | Groups | Log loss, blocks | Log loss, sites | 95% coverage, blocks | 95% coverage, sites |
|---|---:|---:|---:|---:|---:|
| Every eruption | 29 | −0.0118 | +0.0091 | −1.73 pp | −2.28 pp |
| Named series | 24 | +0.0081 | +0.0366 | −2.09 pp | −2.75 pp |
| Shared locations | 21 | −0.0352 | +0.0344 | −2.38 pp | −3.31 pp |

The named-series sensitivity combines the four Mocho–Choshuenco deposits into one group and the three Sakurajima deposits into another. The shared-location sensitivity links any eruptions with a common position, including indirect connections. This also links Aso-4, Shikotsu and Tōya in one group, and the Campanian Ignimbrite and Minoan in another. All three matching rules give the same 21 groups. Each rule can still miss relationships and can pool largely unrelated surveys because of one shared position.

**The sign of the average change in log loss is sensitive to weighting.** The outer forecast's 95% coverage is lower in all six comparisons. It remains lower on dropping any single group in each comparison. These are influence checks on related test results. The groups provide no guarantee of statistical independence.

[Case assignments](groups.csv) · [Precision checks](precision.csv) · [Summary and leave-one-group-out ranges](sensitivity.csv). In the case assignments, the first eruption in alphabetical order labels each connected group. Counts of shared positions and direct links use binary64 equality.

## Reproduce

Prepare the archived source and data with the [field audit instructions](../field/README.md). Run the [overlap check](../../../../benchmarks/wrapped_angular/calibration_overlap.py) from the repository root, using the same shell variables. The original data and split checksums are checked again.

```sh
(
  cd "$ref" || exit 1
  export PYTHONPATH="$ref:$root"
  python -m benchmarks.wrapped_angular.calibration_overlap --root "$ref" \
    --paired "$out/outer-pairs.csv" --output "$root/results/calibration/overlap"
)
```
