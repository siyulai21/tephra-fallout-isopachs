"""Check repository-local Markdown links and images, without network access.

Run from any directory: python scripts/check_repository_navigation.py
URL fragments are preserved but not validated; external URLs are not fetched.
"""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+\"[^\"]*\")?\s*\)")


def check_input_index():
    """The accepted CSV column must name the fitting and reported tables together."""
    data = ROOT / "data"
    index = data / "eruptions/README.md"
    expected = Counter()
    for record in json.loads((data / "datasets.json").read_text())["datasets"]:
        paths = {record["file"], record.get("reported_file") or record["file"]}
        expected[frozenset((data / path).resolve() for path in paths)] += 1

    listed = Counter()
    for line in index.read_text().splitlines():
        cells = line.strip().strip("|").split("|")
        if not line.startswith("|") or len(cells) < 2:
            continue
        csvs = [urlsplit(m.group(1).strip("<>")) for m in INLINE_LINK.finditer(cells[1])]
        paths = frozenset((index.parent / unquote(url.path)).resolve() for url in csvs
                          if not url.netloc and not url.scheme and url.path.endswith(".csv"))
        if paths:
            listed[paths] += 1
    failures = []
    for reason, difference in [("missing", expected - listed), ("unexpected", listed - expected)]:
        for paths, count in difference.items():
            names = ", ".join(sorted(path.name for path in paths))
            failures.append(f"data/eruptions/README.md: {reason} accepted CSV row ({count}): {names}")
    return failures


def main():
    tracked = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
    ).decode().split("\0")
    documents = sorted({name for name in tracked if name.endswith(".md") and (ROOT/name).is_file()})
    checked, failures = 0, []
    for name in documents:
        path = ROOT/name
        fence = None
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                token = marker.group(1)
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
                continue
            if fence:
                continue
            for match in INLINE_LINK.finditer(line):
                url = urlsplit(match.group(1).strip("<>"))
                if url.scheme or url.netloc or not url.path:
                    continue
                target = unquote(url.path)
                destination = ROOT/target.lstrip("/") if target.startswith("/") else path.parent/target
                checked += 1
                if not destination.exists():
                    failures.append(f"{name}:{line_number}: missing {target}")
    input_failures = check_input_index()
    for failure in failures + input_failures:
        print(failure)
    print(f"Checked {checked} local links/images in {len(documents)} Markdown files; {len(failures)} missing.")
    print(f"Accepted-input index: {len(input_failures)} registry discrepancies.")
    return bool(failures or input_failures)


if __name__ == "__main__":
    raise SystemExit(main())
