# Repository maintenance

[Project home](../README.md) · [Contributing](../CONTRIBUTING.md)

Run `python scripts/check_repository_navigation.py` to find broken repository-local Markdown links and image paths. It checks tracked files and new nonignored Markdown files, skips fenced code examples, and runs without network access. It does not validate URL fragments or external websites.

Read the [research handovers](../docs/research/README.md) with `python -IS scripts/research_brief.py`. For a [limited export](../docs/research/SHORT.md), `--partial` keeps the agenda readable while reporting absent evidence.

Check that the recorded study revisions remain reachable using [a saved branch listing](../docs/research/STUDIES.md#check-what-would-survive-a-fresh-checkout). See the [transfer review](../docs/research/WORKFLOW.md#inspect-the-commits-that-will-leave-the-workspace) before sharing work.

Scientific reproduction commands live in [benchmarks/](../benchmarks/README.md); numerical implementation lives in [src/](../src/README.md).
