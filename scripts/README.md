# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken local Markdown links, headings and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples and runs without network access.

Use `python -IS scripts/research_sites.py --list` to find a registered slug. Preview the [station lookup](research_sites.py) for one authorized case with `python -IS scripts/research_sites.py --case SLUG --files`. The reader gives record and line numbers, distinguishes identity fields from mentions and checks correspondence between the reported and fitting tables.

See the [transfer review](../AGENTS.md#verify-and-preserve) before sharing work. Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md) and the numerical implementation in [src/](../src/README.md).

## Publish the reviewed reconstructions

Use the [section workflow](../docs/methods/section-evidence.md#reproduce) for the primary single field and joint layers. Read the phase register and retain the lower-limit markers for the final exceedance calculation. Rebuild both products together when evidence changes.

The [signed source survey](../docs/methods/steered-survey.md) lives under `eruptions/<slug>/results/steered-phase-shapes/`. Fit into an empty location. Review every contour, the withheld scores by evidence type, the uncertainty checks and the field support. Preserve the case’s history. Enter a concise, case-specific assessment in [map-reviews.csv](../eruptions/map-reviews.csv) using the input and median grid SHA-256 values from `deposit.json` and the hash of the reviewed `artifacts.json`. An unchanged archived packet retains its recorded engine fingerprint. A resumed fit must match the running implementation. Resolve any difference in phase scope before publication. The catalogue builder checks all cases before writing. It replaces each primary section up to the heading `## Wrapped angular covariance archive`.

```sh
python -m scripts.publish_catalogue
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue
python -m scripts.build_catalogue --verify
python -m scripts.release_artifacts --build-case atlas-only --output results/atlas-review
```

For a [revised field survey](../data/README.md#publishing-an-expanded-survey), promote the verified inputs to the registry, preserve the signed earlier edition in `previous_inputs` and rebuild the primary products above. The catalogue verifies the registered method, data, grid, held-out predictions and volume calculations. Publish one current result directory per case.

For a new case with no historical wrapped edition, set `"wrapped_archive": false` in the registry. Existing entries default to the archived edition. The publication tools preserve their checks, receipts and page sections. A registered `phases_file` appears with the reported and fitting CSVs. The phase rows stay separate from the master export to prevent double counting.

Use the [release procedure](../docs/maintenance/README.md#upload-without-a-personal-token) to publish and verify the atlas. Keep the [earlier comparison tools](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/README.md) for wrapped products only. A competing Regional Reach fit uses its own identity and output folder. Its scores never fill a missing primary test.

## Public observations and web atlas

After updating the registered inputs, [DOI matches](../data/README.md#combined-observation-table), case reviews, signed median grids and volume table, run `python -m scripts.build_catalogue`. Use `--verify` to check all five exports on the same stack. No posterior download is required.

The [builder](build_catalogue.py) reads the accepted row numbers through the fitting audit and copies reported bounds. The [hosted atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) loads [vents, observation groups and volumes](../docs/catalogue.geojson) and two layers of source survey isopachs in parallel. Slugs before `m` use [the first file](../docs/isopachs.geojson). All others use [the second](../docs/isopachs-m-z.geojson). Each GeoJSON file stays below 1 MB. The browser checks the contour policy and every eruption’s median grid hash before combining the layers by slug. Each group stores the site ID suffix, optional name, qualifier index, value or endpoints, DOI index and source row in coordinate order. Prepend `id_prefix` when present. If a numeric qualifier follows the suffix directly, form the name from `name_prefix` and the complete ID. Preserve literal strings, including empty names. If the source row is absent, use the zero-based station index plus two. If both trailing fields are absent, use the first DOI as well. Each eruption exports a discrete observation colour key with the published contour levels as its breaks. The [site sources](../docs/site-sources.json) preserve each ID, latitude and longitude as printed, fitting event and full citation in survey order. The browser checks the ID and position before joining. It also verifies the two evidence file digests where Web Crypto is available.

Use `#<slug>` to open the joint sum when several named packages or an unassigned field are mapped. Cases with a lone package open on the single field because a named subtotal can omit fallout. Use `#<slug>/Single` or `#<slug>/Joint` for explicit views. Use `#<slug>/Survey` to compare the earlier accepted input target. Named phase links select the requested layer. The section option on a phase shows section totals with each fitted contribution in the popup. Search for a site by ID or name. Turn on labels at zoom 9 or closer. Crowded labels reappear as space permits. Coincident readings share a popup. Download either the accepted sites or the phase evidence from the case. Joint packets include all readings and their roles. The [other phase tables](../docs/phase-tables.json) supply the original CSV text for eruptions without joint maps. Both downloads work when serving only `docs/`.

Use the [primary volume table](../comparisons/principal-volumes.csv) and `results/steered-phase-shapes/` in each case. The export checks the model, observation digest, grid digest, presentation, direct integral and segmented estimate. Each vent carries that edition’s geological review, numerical warnings, [bend counts](../docs/ADDING_METHOD.md#visual-and-geological-review-of-isopachs), four bulk volume estimates, and absolute log error, log loss and 95% coverage for withheld measured beds in geographic blocks and the outer band. The [primary model](../docs/methods/steered-single-field.md) gives marginal predictions only. Preserve the older wrapped intervals in their own reconstruction.

The builder inverts the segmented curve outside the anchor, then traces each equivalent native threshold on the periodic log-thickness grid, interpolating four angular steps per native interval. It joins the north seam in the equal-area plane, simplifies each ring, checks its segment midpoints and converts to WGS84. Web lines are for inspection. For calculations use `displayed(read_grid(path), receipt["terminal"])` from [the map transform](../src/empirical_isopach/publication/segmented.py) with the signed grid and its deposit receipt. [Tests](../tests/test_public_catalogue.py) compare the export with source rows and check projected geometry, area and thickness. Review all three views with stations on and off before publishing.

## Phase layers and relief

From the repository root, update the phase maps after any change to the phase register. Run the following with a slug for a targeted rebuild or omit the slug to process the catalogue. Keep the geological interpretation for each eligible eruption in [phase-interpretations.json](../eruptions/phase-interpretations.json). Always keep/publish the joint fit whenever at least one mappable phase package distinguishable from `cumulative_all` (`ALL`/`undifferentiated`) is supported—never retire a joint fit just because another phase becomes unmappable. Remove a superseded map and its note together only if zero independently mappable phases remain.

```sh
python -m scripts.publish_phases mazama
python -m scripts.build_atlas_fits mazama
python -m scripts.build_relief mazama
python -m scripts.publish_catalogue
python -m scripts.build_catalogue
```

The [phase publisher](publish_phases.py) writes a whole-section field under `docs/sections/` for every register and a joint packet under `docs/phases/` wherever supported. It checks each spatial integral and scores training-only refits. Rebuild [fit overlays and click predictions](build_atlas_fits.py) whenever a section or phase packet changes. The catalogue verifies the source hash, segmented reference and component sums. The section field always supplies the volume reference. Check the [scope of the sums](../docs/methods/section-evidence.md) before release.

The [relief builder](build_relief.py) renders Web Mercator directly from the repository DEMs and shoreline masks. Rebuild for each new or moved vent. Use `world` for the overview. The browser loads a shared global raster and three progressively finer local views, centered on the same vent as the observations. Projection, credit and source information accompany the [relief assets](../docs/terrain/index.json).

### Regional grids and historic review plates

The package includes the global fallback and smaller regional grids. Opening a larger grid downloads just that file from the [regional release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-regional-relief). The loader checks the original [terrain receipts](../src/empirical_isopach/assets/relief/README.md) before accepting a download or reusing a file. It refuses altered local data. The 21 files total about 83 MB.

Prepare for work without a network connection by running both commands in order.

```sh
python -m scripts.release_artifacts --relief
python -m scripts.release_artifacts --relief --offline
```

The default cache is `$XDG_CACHE_HOME/tephra-fallout-isopachs/v0-regional-relief` with `~/.cache` as the fallback base. Set `TEPHRA_RELIEF_CACHE` to select a different directory. Set `TEPHRA_OFFLINE=1` to disable terrain downloads during plotting. The installed package and checkout share the cache.

The [source release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) indexes 89 large review plates. Both releases use GitHub’s tagged source archives with direct links for individual files. Download links in audit guides preserve the original pixels. Run `python -m scripts.wrapped_archive --comparisons` for historical source checks. This restores [the signed plates](audit-plates.sha256) from the pinned replay commit and places verified terrain copies at the paths expected by the archived verifier. Restored files stay outside the Git index and wheel. For the earlier raw scans, download the separately attached `heavy-data-sources-archive-*.tar.gz` from the source release. Extract it at the repository root in a clean checkout as in the [verification workflow](../.github/workflows/tests.yml).

## Research packets

The [packet builder](research_packet.py) exports the [research agenda](../docs/research/README.md) by default. Add `--methods` for portable synthetic examples and their checks. Use a full checkout for field examples.

```sh
mkdir -p results
python -IS scripts/research_packet.py --build results/handover.zip --revision "$(git rev-parse HEAD)" --methods
```
