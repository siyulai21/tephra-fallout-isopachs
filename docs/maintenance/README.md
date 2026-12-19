# Publish and revise a case

The case home is the reading copy. It shows input provenance, the three-scale plate, the map and draw volumes, the four thickness–√area results, geographic validation and material limitations. The audit owns source decisions. The published packet owns fitted fields, contours, receipts and held-out predictions. [Intake workflow](../NEW_ERUPTION.md)

## Cleanup with every change

1. Identify the accepted input, its checksum, source and fitting tables, audit and prior editions. Match every published result to the reviewed observational edition and phase definition.
2. Keep sources with their attribution and checksums. Keep the locality ledger, rejected observations and digitization with the audit, inputs in the registry and reviewed model artifacts under the case. When an audit adds a subdirectory, check its package-data entry and open the registered inputs and archive inventory from an installation outside the checkout. Use a fresh ignored `results/` directory for trials.
3. Trace consumers before removing or moving a file. Check scripts, manifests, input history, active studies and open pull requests. Confirm historical targets at a full Git revision before retiring a copy. Retain the exact historical files locally when an active check needs them.
4. Update links from the case, data and audit indexes. Generate the case and repository volume tables from the reviewed packets with `python -m benchmarks.wrapped_angular.catalogue`.
5. Register the evidence replay in [the source check list](../../benchmarks/verify_sources.py). Run the tests, numerical replay, audit checks and Markdown navigation. Inspect figures and record the affected scale, findings, remaining warnings and the immutable location of earlier results. [Verification commands](../../benchmarks/README.md) · [Research priorities and recovery](../research/README.md)

Use the registry slug for each case directory and the registered title, age and mapped fallout for its pages and figures. Use the same link labels for the same destination across cases, including **Reported CSV**, **Fitting CSV**, **Observation atlas and site index**, **Fit diagnostics** and **Held-out predictions**. Use **Reported and fitting CSV** for a single shared table. Link the current evidence from the case home. Keep study-specific interpretations with the edition that produced them.

New dataset filenames take the form `<slug>-<edition>-<role>.csv` under `data/inputs/`. Give a revised audit its own edition name. Keep the filenames and bytes cited by existing receipts addressable. The registry's `published_paths` identifies earlier names for the same bytes. Refresh both catalogues with `python -m benchmarks.wrapped_angular.catalogue`, then check the links and the packaged data outside the checkout. [Accepted datasets](../../data/inputs/README.md)

## Releasing fitted files

When a fit or atlas changes, update [the release checksums](../../scripts/release-artifacts.sha256) and compare every posterior with its case's `artifacts.json`. Preserve the previous edition. Check redistribution rights for the attachments and the source tree at the target revision. Include `SHA256SUMS` with the release, using the flat asset names. Check the release state, names, sizes and digests with `gh release view artifacts-latest --json isDraft,assets` and test the public links. A [local replay](../../README.md#restore-the-published-files) can succeed using Git history even while an upload is missing.

### Upload without a personal token

The [draft uploader](../../.github/workflows/upload-release-assets.yml) uses a short-lived repository token on GitHub's runner. Its first push from the approved cleanup revision rebuilds the two historical bundles for [#258](https://github.com/siyulai21/tephra-fallout-isopachs/issues/258). The release targets stay at `8f623984`. Rerunning that job resumes partial uploads after checking names, sizes and SHA-256 values.

For later editions the owner can dispatch the workflow on `main`. Use an existing draft targeting a full commit SHA and a reviewed, unexpired Actions artifact from this repository at that commit. The artifact must contain one flat set of `<slug>-posterior.npz`, `three-scale-atlas.pdf` or `tephra-benchmarks-comparisons.tar.gz` files and a sorted `SHA256SUMS` in the format produced by GNU `sha256sum`. Check transfer rights, verify the artifact against the fitted receipts and compute the SHA-256 of the checksum file independently before dispatch.

```sh
gh workflow run upload-release-assets.yml --ref main \
  -f draft_id="$DRAFT_ID" -f artifact_id="$ARTIFACT_ID" \
  -f manifest_sha256="$REVIEWED_SHA256SUMS_DIGEST"
```

The [upload script](../../scripts/upload_release_assets.py) stops on extra or conflicting files. It cannot read files from a local checkout during a remote dispatch. Publish separately after checking the draft. Keep older editions recoverable.

## Checking a map

Inspect all three scales of the rendered plate. Check the outer contour and its site count, whether the selected lines cross the proximal and intermediate views, and whether the terrain and shorelines resolve the relevant geography. Site symbols must preserve the fitted semantics, including reported minima as points. Check the median and quartile integrals on the same domain and retain warnings. [Map and volume definitions](../OUTPUTS.md) · [Review criteria](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

The published map receipt links the signed median grid and DEM data. Replotting from an existing posterior preserves the fit and numerical integrals. Refresh the figure receipt and its dependent volume receipt when map bytes change. [Wrapped packet replay](../../benchmarks/wrapped_angular/README.md)

For a label or styling change, run `python -m benchmarks.wrapped_angular.redraw` to redraw from the saved grids and refresh the atlas. Add `--case SLUG` to redraw one eruption. Inspect each panel at publication size. A label needs enough clear line for the number, its halo and the nearby site symbols. Check dense clusters, contours at the frame and widely spaced rings. Compare the input tables, posterior, grids, contour limits, areas, predictions and volumes with their pre-change bytes or values.
