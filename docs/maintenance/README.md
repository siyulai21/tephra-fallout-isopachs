# Publish and revise a case

The case home is the reading copy. It shows every principal map published on the registered input, together with its volume, validation and material limitations. The audit owns source decisions. The result directories own the fitted fields, volume draws, geographic tests and diagnostics. Cite those files from related studies.

## Cleanup with every change

Apply these checks to the affected eruption, method or guide before opening a PR, then recheck them against the merge base if another audit lands.

1. **Identify the editions.** Read the current registry entry, its source and fitting CSVs, audit, publication status and previous inputs. Match each result row to its input hash, phase definition and locality count. An audit can change a bed thickness or location while keeping the same count. Label the preceding fits by edition until replacements are published. [Dataset registry](../../data/datasets.json)
2. **Give each item one home.** Keep source files and acquisition hashes with the source collection, row decisions, digitizations and selection sensitivities with the audit, and registered inputs under `data/eruptions/`. Keep observation maps and the result summary on the case page, method packets under its results directory, and cross-eruption studies under `comparisons/`. Use links for other readers. Generate trial outputs in a fresh ignored `results/` directory. [Repository layout](../README.md#repository-layout)
3. **Trace dependencies before moving or deleting.** Inspect registry history, release receipts, checksum inventories, packaging rules, links, scripts, tests, workflows and open PRs. Search for both the path and its basename. Follow dynamically assembled paths by running the consuming replay. Keep source originals, observation IDs, rejected-site decisions, bounds, failed attempts and the exact historical controls that active studies use. A sensitivity can still be required after its input is superseded.
4. **Retire superseded copies.** Compare proposed duplicates by SHA-256. For an old dataset, trial, report, map or sensitivity with no current consumer, link the edition at a full Git commit from the existing audit history or case page. Verify that the revision contains the files and receipts before removing local copies. Preserve the original receipt. When only part of an old fit is needed, document the replay and retain its inputs locally. Leave unrelated changes and pending scientific PRs with their authors.
5. **Update the reading path and its generator.** Follow the route from the data or eruption index to the accepted CSV, audit, observation maps and results. Use one clear label for the current edition and identify older studies by their actual input. Update changed links, installation paths and any report templates or summary commands that write them. Refresh cross-eruption results only from reviewed fits. [Publication workflow](../NEW_ERUPTION.md)
6. **Verify the change.** Run `python scripts/check_repository_navigation.py`, the relevant source or study replays and the repository tests. For a move, compare old and new hashes. For an editorial cleanup, compare retained scientific files with the base revision and replay any control whose directory was thinned. Update the publication inventory only for reviewed changes. In the PR, identify retired paths and their immutable location, retained dependencies, checks run and unresolved warnings. [Map checks](#checking-a-map)

## Revising a result

1. Record the previous commit and input identity before publishing the revised case. Link the previous result at that commit. A historical comparison keeps its own input, folds and reported values.
2. Preserve original sources, row decisions, input hashes, failed fits and alternatives that support a scientific claim. Keep an older file locally when an active study or regression test uses it.
3. Store each result once. Check SHA-256 equality before retiring a duplicate and update its readers and manifests to use the canonical file. For a spherical revision, check whether a source audit still reads the old broad control before replacing `bearing/parent-report.json`. The dated archive can hold that original under `audit-inputs/<slug>/results/spherical-mixture/report.json`. Record the reviewed fingerprints for new or replaced evidence in the [publication inventory](../../benchmarks/published-evidence.sha256).
4. Run the numerical checks for the affected families, the case verifier and the Markdown navigation check. For an editorial change, compare the scientific files with the preceding release. For a figure change, replay the fitted values and inspect the maps.

The preceding map edition and its original complete-draw intervals remain available by Git revision. The current numerical catalogues use integrated thickness quartiles. [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/181cde76de8036541118ffb01e31657fb974854b)

## Checking a map

When refitting or replotting, use the registered fitting table. Every site reported only as a lower limit shares the measurement symbol and its point thickness at all distances. Verify the upper-limit and interval symbols against their respective likelihoods and retain the geological qualifiers in the source tables. Run `python -m benchmarks.minimum_fit_inputs` and `python -m benchmarks.minimum_fit_results` for the registered editions. [Observation policy](../methods/reported-minimum-fitting.md)

Inspect the actual rendered full and near-vent panels. Check the outer contour, its enclosed row count and any shortfall at the 1 cm floor. Confirm that the innermost line encloses a modeled site, that qualifying contours cross the near panel, and that shoreline detail matches the scale. The local frame must resolve the vent and use the same limits for all methods on one input. Verify the median integral and the two quartile integrals on the same domain. Retain the full regional hull and all numerical flags. [Map and volume definitions](../OUTPUTS.md#read-the-map-and-its-volume)

For a new or revised method, follow the proximal contours through the intermediate distances and locate them again in the full view. Record which features the site evidence supports and which depend on extrapolation. [Visual and geological review criteria](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

### Replay a figure

From the repository root, choose a fresh output directory. For example, to render the B-Tm comparison and verify the published figures, run

```sh
python -m benchmarks.deposit_maps --case b-tm --output results/btm-deposits
python -m benchmarks.verify_visuals
```

Before publishing, inspect labels, coastline, observations and extent. Verify the artifact manifests and compare numerical reports, tables and draws with the preceding release. [Bundled coastline source](../../src/empirical_isopach/assets/coastline-source.json)
