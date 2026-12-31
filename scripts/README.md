# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken local Markdown links, headings and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples and runs without network access.

Use `python -IS scripts/research_sites.py --list` to find a registered slug. Preview the [station lookup](research_sites.py) for one authorized case with `python -IS scripts/research_sites.py --case SLUG --files`. The reader gives record and line numbers, distinguishes identity fields from mentions and checks correspondence between the reported and fitting tables.

See the [transfer review](../AGENTS.md#verify-and-preserve) before sharing work. Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md) and the numerical implementation in [src/](../src/README.md).

## Publish the reviewed reconstructions

Use the [section workflow](../docs/methods/section-evidence.md#reproduce) for the primary single field and joint layers. Minima constrain geometry and joint calibration. [Rebuild phase layers and fit overlays](#phase-layers-and-relief) before exporting changed evidence.

The sole publication input for model fitting is the registered phase table. Preserve original survey CSVs for source downloads and historical comparisons. Do not create a second standalone survey fit or edit the archived survey reviews.

For a [revised field survey](../data/README.md#publishing-an-expanded-survey), promote the verified inputs to the registry, preserve the signed earlier edition in `previous_inputs` and follow the [publication sequence](#phase-layers-and-relief). The catalogue verifies the registered method, data, grid, held-out predictions and volume calculations. Publish one current result directory per case.

For a new case with no historical wrapped edition, set `"wrapped_archive": false` in the registry. Existing entries default to the archived edition. Historical receipts stay in their archived editions. A registered `phases_file` appears with the reported and fitting CSVs. The phase rows stay separate from the master export to prevent double counting.

See [archive replay](../docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) for wrapped products. A competing Regional Reach fit uses its own identity and output folder. Its scores never fill a missing primary test.

## Public observations and web atlas

After updating inputs, [DOI matches](../data/README.md#combined-observation-table), interpretations, layers or volumes, run `python -m scripts.build_catalogue`, then repeat with `--verify`. Rebuild after rebasing input commits because Git dates feed the Atlas index. No posterior download is required.

The [hosted atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) reads [atlas-index.json](../docs/atlas-index.json), then loads the selected eruption’s observations and citations from `events/`, fit overlays and prediction grids from `fits/`, and the requested field from `sections/` or `phases/`. The [builder](build_catalogue.py) checks packet hashes and records SHA-256 digests in the index.

Open `#<slug>` for the default view or `#<slug>/Single` for the whole deposit. Old Survey links redirect to Single. Select a phase to inspect its evidence. Check site search, predicted thickness, citations and CSV downloads while serving only `docs/`.

The [volume table](../comparisons/principal-volumes.csv) binds each row to its registered input, whole-section product and optional phase product. [Geometry tests](../tests/test_public_catalogue.py) compare the displayed contours with the signed prediction grid. Review all three scales with stations on and off.

## Phase layers and relief

Before publishing a new eruption, check its source volcano against the catalogue, including alternate deposit names. Register its slug in [atlas_volcanoes.py](atlas_volcanoes.py). Append it to the existing series, move a previous singleton and the new eruption into one named series, or add a singleton for a distinct volcano. Preserve the original vent coordinates. Verify the marker opens every member with the phase filter off. For a grouping-only correction run the Atlas builder and both verification commands without refitting.

Commit the registered inputs before rebuilding each affected slug so the atlas can date the survey from Git. Keep its [interpretation](../eruptions/phase-interpretations.json) and joint map while any distinct package remains mappable. Remove a superseded joint map and its note together only when no distinct package remains mappable. Recompute [sparse contributions](../docs/methods/known-beds.md) before summing. A conditional pool and an excess field are mutually exclusive. Rebuild relief for new or moved vents.

```sh
python -m scripts.publish_phases mazama
# Only for new or moved vents
python -m scripts.build_relief mazama
python -m scripts.publish_catalogue
python -m scripts.build_catalogue
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue --verify
# Inspect the maps and record decisions in the local sheet before this check
python -m scripts.publish_phases --check-review mazama
```

**Before recommending a fit**, [resolve every flag](../docs/ADDING_METHOD.md#resolve-each-flagged-contour). The normal fit prints a local `results/visual-review/` file per eruption. It lists each layer and every flagged thickness once across the displayed levels and 0.1, 0.25 and 0.5 cm. Each loop and chord scale shows run counts, the strongest turn in each flagged direction, its position and nearest conditioning row. Deep turns are included in the inward count. Locate additional runs on the map. Residual and pooled markers need their original section context.

Edit only `decision` and `evidence` on every entry. Use `supported` with a geological rationale or `withhold` with the conflict and next test. Run `--check-review` with all affected slugs. It checks completeness without refitting and exits nonzero for missing, stale, edited findings or pending or withheld decisions. It cannot judge the evidence. The two catalogue verifiers check products separately. Keep working sheets local and preserve the decisions in the PR or audit, including unresolved warnings.

The [phase publisher](publish_phases.py) fits once per slug and writes `docs/sections/`, supported `docs/phases/` maps and the matching `docs/fits/` curves and prediction grids from the same models. Full fits and each holdout use [directional support](../docs/methods/ring-support.md#named-phases-in-the-published-joint-fit) for the single field and separately for every mappable named package. After a register edit the publisher reselects packages and rebuilds each direction from the available training sites. No extra flag is needed. The [overlay builder](build_atlas_fits.py) is only for repairing missing or outdated overlays. Both verifiers are read-only. Volume sorting uses the larger estimate. The default is By phase when available, except that an incomplete sum opens on the larger estimate.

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
