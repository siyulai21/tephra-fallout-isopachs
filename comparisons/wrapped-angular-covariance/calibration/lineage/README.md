# Which code produced the archived forecasts?

[Direction check](DIRECTIONS.md) · [Survey ledger](reports.csv) · [Split ledger](splits.csv) · [Geographic study](../field/) · [Fixed historical archive](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4)

The 29 reports in the archive cite **seven engine hashes**. Only Hudson's matches the source in the same archive. An engine hash includes some rendering code and map inventories. An engine change can therefore leave every numerical prediction unchanged. Conversely, matching the engine hash alone cannot establish the Python environment, the command used or every imported file.

This retrospective audit began after the Campanian [single-fold source check](../borshchevo/SOURCE.md) failed before fitting. It verifies the original inputs, report bytes, posterior arrays as stored files, compressed forecast files and split records against historical Git objects and recorded checksums. It does not fit a model. All archive references here mean `61df518fd05b28c0ea04cea0beaa04af0586c3d4`, regardless of the current catalogue.

## What was recovered

For 24 reports a committed source tree reproduces the engine digest. The remaining five match a reconstructed set of files derived from the same change to the catalogue. **The generating commit for those bytes remains unknown.** The [source ledger](rosters.csv) gives full digests, matching counts and two independent file inventories. The [member table](members.csv) gives every path and content hash in those inventories.

| Source or reconstruction | Engine SHA-256 prefix | Hashed files | Reports | Default continuation |
|---|---|---:|---:|---|
| `4fcad031` | `71397d82` | 47 | 10 | Crosswind polar |
| `423b8dac` | `91850238` | 48 | 2 | Crosswind polar |
| `c3ab26e3` | `8759affe` | 49 | 0 | Crosswind polar |
| `fce3d34f` | `eb6d5168` | 50 | 3 | Crosswind polar |
| `33296489` | `64255889` | 50 | 2 | Local direction |
| Inferred from `0b01123b` | `44b9e89b` | 51 | 5 | Local direction |
| `0b01123b` | `bd6834b8` | 53 | 6 | Local direction |
| `036e7597` through the archive | `d0786b9a` | 53 | 1 | Local direction |

Picking the last commit that changed each `report.json` also fails in six cases. Askja's report matches the preceding source snapshot. Its last edit belongs to a commit that also changed [deposit rendering](https://github.com/siyulai21/tephra-fallout-isopachs/commit/036e75974815b9e976ca98b0f07a38bf47bad9b9). The other five are Fuji, Kikai, Mount St Helens, Taupō and Pollena. They all cite `44b9e89b`.

### The five reconstructed matches

[Pull request 105](https://github.com/siyulai21/tephra-fallout-isopachs/pull/105) added twelve surveys. The [first submitted commit](https://github.com/siyulai21/tephra-fallout-isopachs/commit/b66ce3c84c53c3f2739c490097b1e7326724a478) and [final head](https://github.com/siyulai21/tephra-fallout-isopachs/commit/72b1080d09c642a51e611e6a43c28d1c4a66e255) differ in the Askja benchmark and registration only. Neither yielded the missing engine. No additional relevant source state was found in the available local reflogs. Remote PR metadata and file identities were inspected separately. The offline replay needs only the merged history.

The [merged change](https://github.com/siyulai21/tephra-fallout-isopachs/commit/0b01123b6012d84069d6b41f193b294de0761e90) alters four engine members relative to its parent. These are `visualization/relief.py` and three new relief inventories for Iceland, Mexico and the grouped surveys. The five reports are in that last group. Their separate observation manifests agree with the final grouped inventory. Those manifests do not date the forecast calculations.

To look for an intermediate map configuration, we kept the grouped inventory. We toggled Iceland and Mexico code, the corresponding unused inventory files together, the Hudson and Mocho registrations and the extra Andes tiles for Mocho. We required Mocho registration when including its extra tiles. Those 48 configurations give [42 distinct engine digests](alternatives.csv). One matches the five reports. It keeps Hudson, Mocho and its Andes tiles and omits both Iceland and Mexico code and inventories. This is a restricted retrospective search, with no claim of uniqueness outside the tested alternatives.

The [reconstruction](../../../../benchmarks/wrapped_angular/calibration_lineage_source.py) removes the two inventory files and lines 37–38, 71–80, 114–117 and 156–159 of the [merged relief source](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0b01123b6012d84069d6b41f193b294de0761e90/src/empirical_isopach/visualization/relief.py). It removes the Mexico and Iceland suffixes on lines 127 and 214. The resulting 8,689-byte module has SHA-256 `c46275486d86a2e1b703f768a5996dd617d0f4a4bf7299165b1a4e0444496b48`. Independent in-memory reconstruction confirmed both that digest and the complete 51-member digest `44b9e89b35564da23d950d867ef94a17cbe7e01a6c5f704f37310a4d33768587`. No numerical code changed in this reconstruction. We neither imported nor executed the reconstructed tree.

## Which comparisons depend on this distinction?

* [Geographic and outer-distance contrasts](../field/), [position overlap](../overlap/), [distal comparisons](../distal/) and [Campanian attribution](../campanian/) use the original prediction bytes. The ledger checks all 29 input, partition and forecast checksums against the published paired table and all 245 split counts against the field inventory. Rebuilding a mask verifies membership. It cannot regenerate a predictive distribution.
* [The four additional Hudson holds](../../../../benchmarks/wrapped_angular/calibration_hudson.py) are refits with new masks using the archive implementation. Hudson's engine digest matches. The [Borshchevo check](../borshchevo/SOURCE.md) instead required two historical trees, one matching production and one matching the archive. Its numerical comparison covers one fold only.
* [Historical known-volume experiments](../historical/) use synthetic station arrays, distinct from these 29 surveys. [Simulation precision](../monte-carlo/) for the archive concerns saved posterior draws. [Component-screen tests](../screen/) examine specified likelihoods or approximations. Neither calculation by itself reproduces all archived model fits. The engine ledger cannot establish that a later implementation with matching mode and input gives the same fit.
* Twenty-five complete surveys used the polar continuation. Four used local direction. Only 18 of those four surveys' 36 training subsets kept local direction. [Independent reconstruction of the geometry](DIRECTIONS.md) agrees with every recorded mode. Use the actual training subset for each held-out prediction. A full-survey mode alone does not identify the fitted basis on that fold.

## How to reproduce the ledger

Use Python 3.10 or later and a Git clone with full history through the archive. The first command re-reads the original posterior files, totalling approximately 349 MB, directly from Git objects. The second checks the 274 direction decisions without importing production code. The checks need no network or numerical fitting environment. Tests use pytest and the published historical field tables.

~~~bash
out=comparisons/wrapped-angular-covariance/calibration/lineage
python -S -m benchmarks.wrapped_angular.calibration_lineage --output "$out" --verify
python -S -m benchmarks.wrapped_angular.calibration_lineage_direction --output "$out" --verify
python -m pytest -q tests/test_calibration_lineage*.py
~~~

For new CSVs point `--output` at a fresh directory and omit `--verify` in both commands. Supply `--repo` if the historical Git clone is elsewhere. The original [hash recipe](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/report.py#L32-L49) concatenates each sorted path relative to `src/` and its raw bytes with no separator. We check this function's source across all seven committed snapshots. Separately the two manifests hash sorted records of the form `SHA256  src/path` followed by a newline. One covers all engine members and the other covers all Python source under `src/`. For inferred files, the latter includes the surrounding Python files assumed unchanged from the merged tree. The original engine digest cannot verify files outside its scope.

Two initial checks assumed, incorrectly, that the fitted table always has a unique byte digest and that every survey has a separate reported table. Six pairs of fitted and reported tables are byte-identical. Tambora has a supplied table with no separate reported path. We now resolve fitted and reported paths by the [historical catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/datasets.json), require the fitted bytes to match the report and reject any digest alias outside that pair. Blank reported fields for Tambora preserve the distinction from a known pair of different files.
