"""Check repository-local Markdown links and images, without network access.

Run from any directory: python scripts/check_repository_navigation.py
Checks ordinary Markdown headings and explicit anchor IDs. Skips external URLs.
"""
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+\"[^\"]*\")?\s*\)")


def check_input_index():
    """Check every registered CSV link, including an optional phase companion."""
    data = ROOT / "data"
    index = data / "inputs/README.md"
    expected = Counter()
    for record in json.loads((data / "datasets.json").read_text())["datasets"]:
        paths = {record["file"], record.get("reported_file") or record["file"]}
        if phases := record.get("phases_file"):
            paths.add(phases)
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
            failures.append(f"{index.relative_to(ROOT)}: {reason} accepted CSV row ({count}): {names}")
    return failures


def markdown_files(root):
    """Use the checkout when present. An exported tree may itself be inside another repo."""
    if (root / ".git").exists():
        names = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
        ).decode().split("\0")
    else:
        names = []
        for directory, subdirs, files in os.walk(root):
            ignored = {"__pycache__", "node_modules"}
            if Path(directory) == root:
                ignored |= {"results", "build", "dist", "venv", "env"}
            subdirs[:] = [d for d in subdirs if not d.startswith(".") and d not in ignored]
            names.extend(str((Path(directory) / f).relative_to(root)) for f in files if f.endswith(".md"))
    documents = sorted({name for name in names if name.endswith(".md") and (root / name).is_file()})
    if "README.md" not in documents:
        raise ValueError("Repository README missing from navigation check")
    return documents


def prose(path):
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence is None:
            yield number, line


@lru_cache(maxsize=None)
def anchors(path):
    ids = set()
    for _, line in prose(path):
        ids.update(re.findall(r"""<a\s+(?:id|name)=["']([^"']+)["']""", line, flags=re.I))
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+)", line)
        if heading:
            title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", heading[1].strip().lower())
            title = re.sub(r"\s+#+$", "", title)
            slug = "".join(c for c in title if c in " _-" or unicodedata.category(c)[0] in "LMN").replace(" ", "-")
            candidate, n = slug, 0
            while candidate in ids:
                n += 1
                candidate = f"{slug}-{n}"
            ids.add(candidate)
    return ids


def main():
    documents = markdown_files(ROOT)
    checked, failures = 0, []
    for name in documents:
        path = ROOT/name
        for line_number, line in prose(path):
            for match in INLINE_LINK.finditer(line):
                url = urlsplit(match.group(1).strip("<>"))
                if url.scheme or url.netloc or not (url.path or url.fragment):
                    continue
                target = unquote(url.path)
                destination = ROOT/target.lstrip("/") if target.startswith("/") else path.parent/target
                if not target:
                    destination = path
                checked += 1
                if not destination.exists():
                    failures.append(f"{name}:{line_number}: missing {target}")
                elif url.fragment and destination.suffix == ".md" and unquote(url.fragment) not in anchors(destination):
                    failures.append(f"{name}:{line_number}: missing heading {target}#{url.fragment}")
    input_failures = check_input_index()
    for failure in failures + input_failures:
        print(failure)
    print(f"Checked {checked} local links/images in {len(documents)} Markdown files; {len(failures)} missing.")
    print(f"Accepted-input index: {len(input_failures)} registry discrepancies.")
    return bool(failures or input_failures)


if __name__ == "__main__":
    raise SystemExit(main())
