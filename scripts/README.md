# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken local Markdown links, headings and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples and runs without network access.

Use `python -IS scripts/research_sites.py --list` to find a registered slug. Preview the [station lookup](research_sites.py) for one authorized case with `python -IS scripts/research_sites.py --case SLUG --files`. The reader gives record and line numbers, distinguishes identity fields from mentions and checks correspondence between the reported and fitting tables.

See the [transfer review](../AGENTS.md#verify-and-preserve) before sharing work. Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md) and the numerical implementation in [src/](../src/README.md).

## Publish the reviewed reconstructions

Use the [section workflow](../docs/methods/section-evidence.md#reproduce) for the primary single field and joint layers. Minima constrain geometry and joint calibration. [Rebuild phase layers and fit overlays](#phase-layers-and-relief) before exporting changed evidence.

The [signed source survey](../docs/methods/steered-survey.md) lives under `eruptions/<slug>/results/steered-phase-shapes/`. Fit into an empty location. Review every contour, the withheld scores by evidence type, the uncertainty checks and the field support. Preserve the case’s history. Enter a concise, case-specific assessment in [map-reviews.csv](../eruptions/map-reviews.csv) using the input and median grid SHA-256 values from `deposit.json` and the hash of the reviewed `artifacts.json`. An unchanged archived packet retains its recorded engine fingerprint. A resumed fit must match the running implementation. Resolve any difference in phase scope before publication. The publisher validates all cases before replacing their full pages. Keep persistent review text in the source records.

For a [revised field survey](../data/README.md#publishing-an-expanded-survey), promote the verified inputs to the registry, preserve the signed earlier edition in `previous_inputs` and follow the [publication sequence](#phase-layers-and-relief). The catalogue verifies the registered method, data, grid, held-out predictions and volume calculations. Publish one current result directory per case.

For a new case with no historical wrapped edition, set `"wrapped_archive": false` in the registry. Existing entries default to the archived edition. Historical receipts stay in their archived editions. A registered `phases_file` appears with the reported and fitting CSVs. The phase rows stay separate from the master export to prevent double counting.

See [archive replay](../docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) for wrapped products. A competing Regional Reach fit uses its own identity and output folder. Its scores never fill a missing primary test.

## Public observations and web atlas

After updating the registered inputs, [DOI matches](../data/README.md#combined-observation-table), case reviews, signed median grids and volume table, run `python -m scripts.build_catalogue`. Use `--verify` to check the combined table and atlas exports on the same stack. No posterior download is required.

The [hosted atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) reads [atlas-index.json](../docs/atlas-index.json), then loads the selected eruption’s observations and citations from `events/`, fit overlays and prediction grids from `fits/`, and the requested field from `sections/` or `phases/`. The [builder](build_catalogue.py) checks packet hashes and records SHA-256 digests in the index.

Open `#<slug>` for the default view or `#<slug>/Single` for the whole deposit. Old Survey links redirect to Single. Select a phase to inspect its evidence. Check site search, predicted thickness, citations and CSV downloads while serving only `docs/`.

Use the [volume table](../comparisons/principal-volumes.csv) and signed case packet for survey diagnostics. Web vents carry edition identifiers and layer references. For survey calculations use `displayed(read_grid(path), receipt["terminal"])` from [the map transform](../src/empirical_isopach/publication/segmented.py). [Geometry tests](../tests/test_public_catalogue.py) trace survey contours separately. The atlas displays section and joint maps. Review all three views with stations on and off.

## Phase layers and relief

Commit the registered inputs before rebuilding each affected slug so the atlas can date the survey from Git. Keep its [interpretation](../eruptions/phase-interpretations.json) and joint map while any distinct package remains mappable. Remove a superseded joint map and its note together only when no distinct package remains mappable. Recompute [sparse contributions](../docs/methods/known-beds.md) before summing. A conditional pool and an excess field are mutually exclusive. Rebuild relief for new or moved vents.

```sh
python -m scripts.publish_phases mazama
python -m scripts.build_atlas_fits mazama
python -m scripts.build_relief mazama
python -m scripts.publish_catalogue
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue
python -m scripts.build_catalogue --verify
```

The [phase publisher](publish_phases.py) writes a whole-section field under `docs/sections/` for every register and a joint packet under `docs/phases/` wherever supported. It checks each spatial integral and scores training-only refits. Rebuild [fit overlays and click predictions](build_atlas_fits.py) whenever a section or phase packet changes. The catalogue verifies the source hash, segmented reference and component sums. The section field supplies the comparison volume. Atlas sorting uses the opening map’s volume, which can be the joint sum. Check the [scope of the sums](../docs/methods/section-evidence.md) before release.

The [relief builder](build_relief.py) renders Web Mercator directly from the repository DEMs and shoreline masks. Rebuild for each new or moved vent. Use `world` for the overview. The browser loads a shared global raster and three progressively finer local views, centered on the same vent as the observations. Projection, credit and source information accompany the [relief assets](../docs/terrain/index.json).

### Regional grids and historic review plates

The package includes the global fallback and smaller regional grids. Opening a larger grid downloads just that file from the [regional release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-regional-relief). The loader checks the original [terrain receipts](../src/empirical_isopach/assets/relief/README.md) before accepting a download or reusing a file. It refuses altered local data. The 21 files total about 83 MB.

Prepare for work without a network connection by running both commands in order.

```sh
python -m scripts.release_artifacts --relief
python -m scripts.release_artifacts --relief --offline
```

The default cache is `$XDG_CACHE_HOME/tephra-fallout-isopachs/v0-regional-relief` with `~/.cache` as the fallback base. Set `TEPHRA_RELIEF_CACHE` to select a different directory. Set `TEPHRA_OFFLINE=1` to disable terrain downloads during plotting. The installed package and checkout share the cache.

The [source release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) indexes 89 large review plates. Run `python -m benchmarks.verify_sources` to check registered sources. It retrieves pinned survey inputs and [review plates](audit-plates.sha256) for field checks. Extract the public `heavy-data-sources-archive-*.tar.gz` attachments at the repository root first, as in the [verification workflow](../.github/workflows/tests.yml). Keep local copies out of Git and the wheel.

## Research packets

The [packet builder](research_packet.py) exports the [research agenda](../docs/research/README.md) by default. Add `--methods` for portable synthetic examples and their checks. Use a full checkout for field examples.

```sh
mkdir -p results
python -IS scripts/research_packet.py --build results/handover.zip --revision "$(git rev-parse HEAD)" --methods
```
