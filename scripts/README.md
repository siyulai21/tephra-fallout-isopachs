# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken local Markdown links, headings and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples and runs without network access.

Use `python -IS scripts/research_sites.py --list` to find a registered slug. Preview the [station lookup](research_sites.py) for one authorized case with `python -IS scripts/research_sites.py --case SLUG --files`. The reader gives record and line numbers, distinguishes identity fields from mentions and checks correspondence between the reported and fitting tables.

See the [transfer review](../AGENTS.md#verify-and-preserve) before sharing work. Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md) and the numerical implementation in [src/](../src/README.md).

## Research packets

The [packet builder](research_packet.py) exports the [research agenda](../docs/research/README.md) by default. Add `--methods` for portable synthetic examples and their checks. Use a full checkout for field examples.

```sh
mkdir -p results
python -IS scripts/research_packet.py --build results/handover.zip --revision "$(git rev-parse HEAD)" --methods
```
