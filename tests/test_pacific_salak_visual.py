"""Check every native Fig. 5 crop including unplaced inscriptions and independent map examples."""
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from benchmarks import pacific_salak_visual as visual


def test_visual_receipts_and_exact_marker_coverage():
    out = visual.OUT
    log = json.loads((out/"receipt.json").read_bytes())
    assert log["method"]==visual.reg.digest(visual.Path(visual.__file__))
    assert log["plate"]==visual.reg.digest(visual.reg.PLATE)
    assert log["ledger"]==visual.reg.digest(visual.marks.OUT/"receipt.json")
    assert log["labels"]==visual.reg.digest(visual.LAYOUT)
    assert log["grid_cell_pixels"]==300 and log["index_margin"]==27
    members = visual.members()
    with Image.open(visual.reg.PLATE) as raw:
        plan = visual.boxes(raw,members)
        card_rows = visual.labels_table(raw,members,plan)
    assert (out/"cards.csv").read_bytes()==visual.reg.csv_bytes(card_rows)
    links = (out/"index.md").read_bytes()
    assert links==visual.lookup(card_rows)
    assert len(members)==len(card_rows)==len(set(z["candidate"] for z in card_rows))==156
    assert len(set(z["sheet"] for z in card_rows))==16
    for z in card_rows:
        assert links.count(f'[{z["candidate"]}]({z["sheet"]}) {z["grid"]}'.encode())==1
    for name,digest in log["hashes_after_png_normalization"].items():
        assert sha256(visual.canonical(name,(out/name).read_bytes())).hexdigest()==digest


def test_raster_keeps_dark_ink_and_pick_centres():
    with Image.open(visual.reg.PLATE) as raw, Image.open(visual.OUT/"figure-5-indexed.png") as full:
        assert full.size==(1829,2831)
        src = np.asarray(raw)
        overlay = np.asarray(full)[27:-27,27:-27]
        dark = np.asarray(raw.convert("L"))<98
        assert np.array_equal(src[dark],overlay[dark])
        assert np.any(src!=overlay)
        for r in visual.reg.read_csv(visual.OUT/"cards.csv"):
            x,y = int(r["x"]),int(r["y"])
            assert np.array_equal(src[y,x],overlay[y,x])
            assert r["grid"]==chr(65+x//300)+str(1+y//300)


def test_original_chips_and_annotations():
    sources = {r["candidate"]:r for r in visual.members()}
    cards = {r["candidate"]:r for r in visual.reg.read_csv(visual.OUT/"cards.csv")}
    seen = Counter()
    tag = "{http://www.w3.org/1999/xlink}href"
    with Image.open(visual.reg.PLATE) as plate:
        for path in visual.OUT.glob("*.svg"):
            sheet = ET.parse(path)
            images = sheet.findall(".//{*}image")
            assert 1<=len(images)<=10
            uses = Counter(n.attrib[tag] for n in sheet.findall(".//{*}use"))
            for im in images:
                key = im.attrib["id"][1:]
                row = cards[key]
                assert path.name==row["sheet"]
                assert uses["#i"+key]==2
                assert ("["+key+"]") in (visual.OUT/"index.md").read_text()
                seen[key]+=1
                b64 = im.attrib[tag].removeprefix("data:image/png;base64,")
                x,y = visual.marks.point(sources[key])
                assert (x-74,y-48)==(int(row["left"]),int(row["top"]))
                with Image.open(BytesIO(b64decode(b64,validate=True))) as chip:
                    assert chip.mode=="RGB" and chip.size==(149,97)
                    assert sha256(chip.tobytes()).hexdigest()==row["rgb_sha256"]
                    assert chip.tobytes()==plate.crop((x-74,y-48,x+75,y+49)).tobytes()
    assert seen==Counter({k:1 for k in sources})
    assert cards["A045"]["rgb_sha256"]==cards["A046"]["rgb_sha256"]
    assert cards["A061"]["rgb_sha256"]!=cards["A062"]["rgb_sha256"]
    assert cards["A082"]["sheet"]=="a-09.svg" and cards["B043"]["sheet"]=="b-05.svg"
