# Holding the opening vent fixed changes the Hōei comparison

Both the original 69 stations at the opening and the reinterpreted 93 at the opening predict held beds better on average than the released 69 at their old origin. This holds after omitting any one region from evaluation. **At the same opening point, neither 93 nor 69 has a consistent advantage in mean loss across those omissions.** The vent is part of the comparison.

This is an exploratory check after reading [the original results](README.md). It reweights the [existing predictions](results/predictions.csv) without changing the fits. The [registered comparison](PROTOCOL.md) retains all 63 targets in 59 groups. No part of this reanalysis supplies new validation data.

## A boundary splits two connected groups

The folds were chosen before the source revision. Groups link originally mapped locations within 350 m, including transitive links. Groups containing 031 with 033 and 035 with 036 each span regions 2 and 3. For example, target 033 is held in region 2 while its close neighbour 031 is held in region 3. The [fold ledger](folds.csv) correctly excludes 031 from training for 033 and vice versa. Across all 28 geographic training sets none of the 63 unchanged target IDs trained a prediction for a held group mate.

A region can therefore touch a group also counted elsewhere. For this sensitivity, remove **every** group containing a target in the excluded region. Give remaining groups equal weight after averaging target differences in each. The last four columns are alternatives, each starting from the full set. Differences in negative log density of log preserved-bed thickness are first survey minus second. Negative favours the first.

| Comparison | All 59 groups | Omit 0 · 48 left | Omit 1 · 42 left | Omit 2 · 43 left | Omit 3 · 42 left |
|---|---:|---:|---:|---:|---:|
| 93 opening − 69 release | −0.48053 | −0.41803 | −0.60086 | −0.56641 | −0.35030 |
| 69 opening − 69 release | −0.49152 | −0.41536 | −0.61820 | −0.60321 | −0.34470 |
| 93 opening − 69 opening | +0.01099 | −0.00267 | +0.01734 | +0.03679 | −0.00559 |
| 98 opening − 93 opening | −0.02122 | −0.03192 | +0.00022 | −0.03385 | −0.01682 |
| 93 opening − same without GSJ | +0.05763 | +0.01127 | +0.08516 | +0.07531 | +0.06699 |

At the opening the core 93 wins 36 of 59 groups over the 69. The higher group mean loss despite these wins illustrates the influence of the loss magnitudes. Dropping just the **targets** in the omitted region and averaging the remaining group members leaves 45 or 44 groups when omitting 2 or 3. The corresponding changes for 93 versus 69 at the opening are +0.03801 and −0.00837. The mixed signs persist. The small advantage of 98 over 93 is also sensitive to omitting region 1.

The GSJ additions here increase mean loss under every regional omission. Contact identification and error in georeferencing can still matter. A result on these exposures does not adjudicate the stratigraphy of added sections. The original forecast sets share training rows. These changes are descriptive, with no independence assumption or inference from four replicates. They give no validation of the [inferred thickness inside the first station](../opening-profiles/README.md).

## Reproduce with three files

At one revision retain the [check](../../../../benchmarks/hoei_region_check.py), [fold ledger](folds.csv) and [predictions](results/predictions.csv) at their repository paths. From the root run

```sh
python -IS benchmarks/hoei_region_check.py
```

The standard-library script verifies both file hashes before reading any results. It checks case identity, group membership among the 63 targets, exclusion of related targets, the measured log errors, and both reduction rules. Parentheses show the number of groups with lower loss for the first survey and the total. Exact location, station attribution and fitting require the [full source and method checks](README.md).
