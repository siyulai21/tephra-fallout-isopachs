# Publish and revise a case

The case home is the reading copy. It shows input provenance, the three-scale plate, the map and draw volumes, the four thickness–√area results, geographic validation and material limitations. The audit owns source decisions. The published packet owns fitted fields, contours, receipts and held-out predictions. [Intake workflow](../NEW_ERUPTION.md)

## Cleanup with every change

1. Identify the accepted input, its checksum, source and fitting tables, audit and prior editions. Match every published result to the reviewed observational edition and phase definition.
2. Keep sources with their attribution and checksums. Keep the locality ledger, rejected observations and digitization with the audit, inputs in the registry and reviewed model artifacts under the case. Check that package-data patterns cover new registered files. Open the inputs and archive inventory from an installation outside the checkout. Use a fresh ignored `results/` directory for trials.
3. Trace consumers before removing or moving a file. Check scripts, manifests, input history, active studies and open pull requests. Confirm historical targets at a full Git revision before retiring a copy. Retain the exact historical files locally when an active check needs them.
4. Update links from the case, data and audit indexes. Generate the primary case and repository volume tables with `python -m scripts.publish_catalogue`. Refresh the [combined CSV and web atlas](../../scripts/README.md#public-observations-and-web-atlas) with `python -m scripts.build_catalogue`.
5. Register the evidence replay in [the source check list](../../benchmarks/verify_sources.py). Run the tests, numerical replay, audit checks and Markdown navigation. Inspect figures and record the affected scale, findings, remaining warnings and the immutable location of earlier results. [Verification commands](../../benchmarks/README.md) · [Research priorities and recovery](../research/README.md)

Use the registry slug for each case directory and the registered title, age and mapped fallout for its pages and figures. Use the same link labels for the same destination across cases, including **Reported CSV**, **Fitting CSV**, **Interactive atlas**, **Fit diagnostics** and **Held-out predictions**. Use **Reported and fitting CSV** for a single shared table. Link the current evidence from the case home. Keep study-specific interpretations with the edition that produced them.

New dataset filenames take the form `<slug>-<edition>-<role>.csv` under `data/inputs/`. Give a revised audit its own edition name. Keep the filenames and bytes cited by existing receipts addressable. The registry's `published_paths` identifies earlier names for the same bytes. Refresh the [reviewed publication and web export](../../scripts/README.md#publish-the-reviewed-reconstructions), then check links and the packaged data outside the checkout. The historical wrapped tools refresh their own section. [Accepted datasets](../../data/inputs/README.md)

## Releasing fitted files

The primary release contains the Steered Phase Shapes atlas and its checksum list. Rebuild with `build_case=atlas-only` using the reviewed primary grids and plates. A single-case build now returns the full Steered Phase Shapes fit for review and the updated atlas for release. It creates no posterior file. Earlier wrapped posteriors remain on their original releases.

When a fit or atlas changes, update [the release checksums](../../scripts/release-artifacts.sha256) and compare every posterior with its case's `artifacts.json`. Preserve the previous edition. Check redistribution rights for the attachments and the source tree at the target revision. Include `SHA256SUMS` with the release, using the flat asset names. Check the release state, names, sizes and digests with `gh release view "$TAG" --json isDraft,assets` and test the public links. A [local replay](../methods/model-retirement.md#reproduce-or-retrieve-an-older-result) can succeed using Git history even while an upload is missing.

### Upload without a personal token

The [draft uploader](../../.github/workflows/upload-release-assets.yml) uses a short-lived repository token on GitHub's runner. Its first push from the approved cleanup revision rebuilds the two historical bundles for [#258](https://github.com/siyulai21/tephra-fallout-isopachs/issues/258). The release targets stay at `8f623984`. Rerunning that job resumes partial uploads after checking names, sizes and SHA-256 values.

For subsequent cases use the existing workflow in two stages. The first job has read-only repository access. The second uses a temporary GitHub Actions token on `main`. Both require the repository owner to dispatch. No browser login or personal upload token is needed when the repository connection can dispatch and read runs and manage releases.

1. Review the branch, dataset, rights and atlas dependencies. Dispatch on the reviewed branch. Use the run's full head SHA as the target of a **new** draft release. Keep the branch at that revision during dispatch.

```sh
gh workflow run upload-release-assets.yml --ref "$BRANCH" -f build_case="$SLUG"
gh run view "$RUN_ID" --json headSha,conclusion
gh run download "$RUN_ID" --dir "$FRESH_DIRECTORY"
```

   For a figure-only release, dispatch with `-f build_case=atlas-only`. The read-only build assembles the PDF from the signed plates. Its review packet lists the plate checksums, and its release bundle contains only the PDF and `SHA256SUMS`.

2. Check the run and both artifact IDs, archive digests and member names. If GitHub's storage host is inaccessible to the CLI, use the GitHub connector's download-workflow-artifact operation on the same IDs and verify each ZIP against the API digest. For a case build, review `case-review-<attempt>` alongside the atlas in `release-assets-<attempt>`. Check the fit, maps, forecasts, atlas, receipts, file sizes, input identity and any differences from local builds. Preserve the entire reviewed packet from one build. Check adaptive grid and integration sample counts. Record the atlas and case hashes in the manifest and map the edition in [the restoration script](../../scripts/release_artifacts.py). Leave earlier posterior URLs intact.

3. Dispatch the upload on `main` with the numeric **release-assets** artifact ID and draft ID. Use only the reviewed, unexpired artifact from this repository at the draft's exact commit. The artifact must contain one flat set of `<slug>-posterior.npz`, `three-scale-atlas.pdf` or `tephra-benchmarks-comparisons.tar.gz` files and a sorted `SHA256SUMS` in the format produced by GNU `sha256sum`. Check transfer rights, verify the artifact against the fitted receipts and compute the SHA-256 of the checksum file independently before dispatch.

```sh
gh workflow run upload-release-assets.yml --ref main \
  -f draft_id="$DRAFT_ID" -f artifact_id="$ARTIFACT_ID" \
  -f manifest_sha256="$REVIEWED_SHA256SUMS_DIGEST"
```

The [upload script](../../scripts/upload_release_assets.py) stops on extra or conflicting files. It cannot read files from a local checkout during a remote dispatch. Check the returned draft ID, tag, target, asset sizes and hashes, then publish separately. Include the tag and target SHA explicitly when updating a draft. Verify public downloads with an empty destination. Keep older editions recoverable. [Example build](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/50472935664) · [Example upload](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/50473876310)

## Checking a map

Give the geological review of every contour at all three scales the same weight as predictive performance. Record both decisions before adoption. Check the outer contour and its site count, whether the selected lines cross the proximal and intermediate views, and whether the terrain and shorelines resolve the relevant geography. Verify original qualifiers in the atlas. Minima have upward triangles there and point symbols on the signed survey isopachs. Check the median and quartile integrals on the same domain and retain warnings. [Map and volume definitions](../OUTPUTS.md) · [Review criteria](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

The published map receipt links the signed median grid and DEM data. Redraw from the signed median grid when only labels or relief change. Refresh the figure receipt and its dependent volume receipt when map bytes change. [Wrapped packet replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/README.md)

For a label or styling change in the **wrapped archive**, run `python -m benchmarks.wrapped_angular.redraw` to redraw from the saved grids and refresh the atlas. Add `--case SLUG` to redraw one eruption. Inspect each panel at publication size. A label needs enough clear line for the number, its halo and the nearby site symbols. Check dense clusters, contours at the frame and widely spaced rings. Compare the input tables, posterior, grids, contour limits, areas, predictions and volumes with their pre-change bytes or values.
