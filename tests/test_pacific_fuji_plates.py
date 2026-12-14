"""Verify links and native evidence in the field-mark atlas without a rendering dependency."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from benchmarks.pacific_fuji_plates import OUT, PANELS, index, pixels, surveys


def test_map_coverage_and_digests():
    inventory = json.loads((OUT / "digests.json").read_bytes())
    actual = {str(p.relative_to(OUT)): sha256(p.read_bytes()).hexdigest()
              for tag in PANELS for p in (OUT/tag).iterdir() if p.is_file()}
    assert actual == inventory
    all_ids = set()
    n_cards = 0
    for panel, spec, marks in surveys():
        directory = OUT / panel
        ids = {m["id"] for m in marks}
        if panel == "TA16":
            assert ids <= all_ids
        else:
            assert not all_ids & ids
            all_ids |= ids
        n_cards += len(marks)
        assert (directory/"README.md").read_bytes() == index(panel, spec, marks)
        assert set(json.loads((directory/"labels.json").read_bytes())) == ids
        assert {p.stem for p in directory.glob("*.png")} == ids | {"original", "numbered"}
        assert len(marks) == len(ids)
        assert (Path(directory) / "../README.md").is_file()
    assert len(all_ids) == 365 and n_cards == 422


def test_atlas_preserves_unmarked_dots():
    """Check every source panel and one visually consequential crop from each."""
    targets = {"YA14": "011", "TA16": "019", "YA20": "082", "F11": "009",
               "F31": "009", "F32": "001", "F38": "072"}
    for panel, spec, marks in surveys():
        folder = OUT / panel
        with Image.open(folder / "original.png") as source:
            assert source.mode == "L"
            assert list(source.size) == spec["dimensions_px"]
            assert sha256(source.tobytes()).hexdigest() == spec["luminance_sha256"]
            for row in marks:
                x, y = map(int, pixels(row))
                assert source.getpixel((x, y)) < 110
                if row["id"].endswith(targets[panel]):
                    crop = source.crop((x-40, y-32, x+41, y+33))
                    with Image.open(folder / (row["id"]+".png")) as card:
                        plain = card.crop((16+99, 47+48, 16+342, 47+243)).convert("L")
                        assert plain.tobytes() == crop.resize((243, 195), Image.Resampling.NEAREST).tobytes()
