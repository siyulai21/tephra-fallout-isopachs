# Source of the matched geographic tests

[Design and interpretation](../../../audits/fuji-hoei-revision/opening-study/PROTOCOL.md) · [Frozen partitions](released-folds.json)

Use the original 69 positive locations in [the 1707 Unit A input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-1707-unit-a-fitting.csv). The [source candidate](../opening-candidate/README.md) changes attribution and positions. Recomputing regions from it would change the tests. Freeze the released four geographic partitions once with permanent evidence identifiers. No predictions, new observations or validation scores enter this file.

The two source files at git `6888b9d71894f46ac6c8352ff9f99aaf3bcdee97` are `eruptions/fuji-1707/results/wrapped-angular-covariance/report.json` and `partitions.json`. Read their SHA-256 values, the input path and its SHA-256, the report's protocol and engine SHA-256 in [released-folds.json](released-folds.json). The original engine identifies these partitions only. Use the specified study engine for **both** survey editions.

To check the extraction, at that revision enumerate the CSV records from **2** with the first line reserved for the header. Match each integer in the `train` and `test` arrays of `geographic-0` through `geographic-3` to its row's `EvidenceID`, retaining the arrays' order. In each region take `excluded` as the sorted complement of those two arrays. In regions 0 and 1 this set is empty. Region 2 excludes 031, 035 and 046. Region 3 excludes 033 and 036. The test arrays together cover all 69 exactly once. Ignore the released quadrants and distal partitions. The additional 50 km challenge in this study uses the revised opening point and both coordinates of the relocated station.

[Fold builder](../../../../benchmarks/pacific_hoei_folds.py) · [Source variants](../../../../benchmarks/pacific_hoei_variants.py) · [Tests](../../../../tests/test_pacific_hoei_plan.py)
