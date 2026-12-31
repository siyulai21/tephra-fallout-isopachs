# Publish and revise a case

The case home is the reading copy. It shows input provenance, the interactive atlas, volume estimates, the four thickness–√area results, geographic validation and material limitations. The audit owns source decisions. The published packet owns fitted fields, contours, receipts and held-out predictions. [Intake workflow](../NEW_ERUPTION.md)

## Cleanup with every change

1. Identify the accepted input, its checksum, source and fitting tables, audit and prior editions. Match every published result to the reviewed observational edition and phase definition.
2. Keep sources with their attribution and checksums. Keep the locality ledger, rejected observations and digitization with the audit, inputs in the registry and reviewed model artifacts under the case. Check that package-data patterns cover new registered files. Open the inputs and archive inventory from an installation outside the checkout. Use a fresh ignored `results/` directory for trials.
3. Trace consumers before removing or moving a file. Check scripts, manifests, input history, active studies and open pull requests. Confirm historical targets at a full Git revision before retiring a copy. Retain the exact historical files locally when an active check needs them.
4. Update links from the case, data and audit indexes. Generate the primary case and repository volume tables with `python -m scripts.publish_catalogue`. Follow the [phase, fit and atlas rebuild order](../../scripts/README.md#phase-layers-and-relief).
5. Register the evidence replay in [the source check list](../../benchmarks/verify_sources.py). Run the tests, numerical replay, audit checks and Markdown navigation. Inspect figures and record the affected scale, findings, remaining warnings and the immutable location of earlier results. [Verification commands](../../benchmarks/README.md) · [Research priorities and recovery](../research/README.md)

Use the registry slug for each case directory and the registered title, age and mapped fallout for its pages and figures. Use the same link labels for the same destination across cases, including **Reported CSV**, **Fitting CSV**, **Interactive atlas**, **Fit diagnostics** and **Held-out predictions**. Use **Reported and fitting CSV** for a single shared table. Link the current evidence from the case home. Keep study-specific interpretations with the edition that produced them.

New dataset filenames take the form `<slug>-<edition>-<role>.csv` under `data/inputs/`. Give a revised audit its own edition name. Keep the filenames and bytes cited by existing receipts addressable. The registry's `published_paths` identifies earlier names for the same bytes. Refresh the [reviewed publication and web export](../../scripts/README.md#publish-the-reviewed-reconstructions), then check links and the packaged data outside the checkout. The historical wrapped tools refresh their own section. [Accepted datasets](../../data/inputs/README.md)

## Releasing fitted files

Publish interactive maps from the verified web export. Keep historical release assets and their checksums available for replay.

Run `python -m scripts.release_artifacts --relief` to cache and verify regional elevation grids. Repeat with `--offline` to confirm local availability. For a changed register, run `python -m scripts.publish_phases SLUG` once to write the maps and their overlays before rebuilding the [atlas index](../atlas-index.json). Verify publication and web assets with `python -m scripts.publish_catalogue --verify` and `python -m scripts.build_catalogue --verify`.

## Checking a map

Give the geological review of every contour at all three scales the same weight as predictive performance. Record both decisions and [resolve each flagged contour](../ADDING_METHOD.md#resolve-each-flagged-contour) before adoption, including unchanged flags. Check the outer contour and its site count, whether the selected lines cross the proximal and intermediate views, and whether the terrain and shorelines resolve the relevant geography. Verify original qualifiers in the atlas. Minima have upward triangles there and point symbols on the signed survey isopachs. Check the median and quartile integrals on the same domain and retain warnings. [Map and volume definitions](../OUTPUTS.md) · [Review criteria](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

The published map receipt links the signed median grid and DEM data. Redraw from the signed median grid when only labels or relief change. Refresh the figure receipt and its dependent volume receipt when map bytes change. [Wrapped packet replay](../methods/model-retirement.md#reproduce-or-retrieve-an-older-result)
