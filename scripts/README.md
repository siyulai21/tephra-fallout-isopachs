# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken local Markdown links, headings and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples and runs without network access.

Use `python -IS scripts/research_sites.py --list` to find a registered slug. Preview the [station lookup](research_sites.py) for one authorized case with `python -IS scripts/research_sites.py --case SLUG --files`. The reader gives record and line numbers, distinguishes identity fields from mentions and checks correspondence between the reported and fitting tables.

See the [transfer review](../AGENTS.md#verify-and-preserve) before sharing work. Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md) and the numerical implementation in [src/](../src/README.md).

## Public observations and web atlas

After updating the registered inputs, [DOI matches](../data/README.md#combined-observation-table), case reviews, signed median grids and volume table, run `python -m scripts.build_catalogue`. Use `--verify` to compare both exports byte for byte on the same stack. No posterior download is required.

The [builder](build_catalogue.py) reads the accepted row numbers through the fitting audit and copies reported bounds. The [hosted atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) loads one [GeoJSON](../docs/catalogue.geojson) containing vents, observation groups, modelled median lines and published volume estimates. Each group stores the site ID, name, qualifier index, value or endpoints, DOI index and source row in coordinate order. Each eruption exports a discrete observation colour key with the published contour levels as its breaks. Browser downloads preserve numeric coordinates while their decimal formatting can change.

The builder traces the published full-view levels on the periodic log-thickness grid, interpolating four angular steps per native interval. It joins the north seam in the equal-area plane, simplifies each ring, checks its segment midpoints and converts to WGS84. Web lines are for inspection. Use signed grids for calculations. [Tests](../tests/test_public_catalogue.py) compare the export with source rows and check projected geometry, area and thickness. Review all three views with stations on and off before publishing.

## Research packets

The [packet builder](research_packet.py) exports the [research agenda](../docs/research/README.md) by default. Add `--methods` for portable synthetic examples and their checks. Use a full checkout for field examples.

```sh
mkdir -p results
python -IS scripts/research_packet.py --build results/handover.zip --revision "$(git rev-parse HEAD)" --methods
```
