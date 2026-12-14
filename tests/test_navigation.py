"""Navigation replay also works in an exported tree without its own Git index."""

import pytest

from scripts.check_repository_navigation import anchors, markdown_files


def test_export_inside_ignored_tree_keeps_eruption_results(tmp_path):
    root = tmp_path / "results" / "archive"
    for name in ("README.md", "results/private.md", "build/generated.md", "eruptions/test/results/README.md"):
        page = root / name
        page.parent.mkdir(exist_ok=True, parents=True)
        page.write_text("# Title\n")
    assert markdown_files(root) == ["README.md", "eruptions/test/results/README.md"]
    with pytest.raises(ValueError, match="README"):
        markdown_files(root / "build")


def test_fragment_check_uses_visible_headings_and_anchor_ids(tmp_path):
    page = tmp_path / "README.md"
    page.write_text('''# A case
## [Südmeer](source.md), ΔY
### Soil layers
```md
### Fenced heading
```
<a id="site-42"></a>
### Soil layers
''', encoding="utf-8")
    assert anchors(page) == {"a-case", "südmeer-δy", "soil-layers", "site-42", "soil-layers-1"}
