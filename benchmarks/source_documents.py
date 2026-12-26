"""Separate acquisition hashes for cited documents from live byte checks."""
from hashlib import sha256
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1] / "data/sources"
# Only these named documents can be absent from directory-based provenance.
# Pin them independently of the output receipts being replayed.
EXTERNAL = {
    "aira-osumi/GIS-readme.pdf": "de5fba40484d569a558a9fdabe416588721b89a79a8fa0fb935ba0887a01f657",
    "fuji-1707/s00445-015-0967-2.pdf": "eedf135be76807f27fec80fd8ed529ae817709a05682f97416cfcf9b82e15fe9",
    "fuji-holocene/gsj_openfile_626.pdf": "85ded76016e0cccb54e2e3366a70cbadf3ad6e9f19f9f6060fa10290e450aaa0",
    "fuji-holocene/gsj_openfile_691_2.pdf": "7c68044696411dd17becb62217c895e87d982015f7784febc9ae00824e316ed0",
    "sakurajima-historical/Araya-Fig-S1.pdf": "f67de6daae2ccb6e971fb21570ce4f64558ef787f9bfd2379facd5bb703c68bf",
    "sakurajima-historical/Nishihara-Fig-S1.pdf": "ccdfbef6797bcd1a701577e5b1020ee2137ffa53908feb19ca805edb5dd9f8f1",
    "sakurajima-historical/Nishihara-Fig-S2.pdf": "07b2b6968af51a720137c0b62d1e8d3f567ca8d333f824b0e3b96b3a7633f0cc",
    "shikotsu-1/GIS-readme.pdf": "9df393a74ee3fcf0bc9b00d66c3a9b3a5dd67c1c605cd7c150cdc52643db23b1",
    "tajogaite-2021/bonadonna-fragmentation.pdf": "ebb5ba60c918f21b63446721014a2f340d006e355b6a1ebd6407d0c7bb26acd2",
    "tajogaite-2021/bonadonna-trays.pdf": "51234dbc671792cf2bbea9dc3048e6d66df78b533bc16367e52641a0ab27a834",
}


def check_document(path, digest):
    """Verify any local copy. Absence is explicit and never a successful byte check."""
    if not path.exists():
        print(f"{path.parent.name}/{path.name}: external document absent locally. Original bytes not verified live.")
        return False
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source edition changed at {path}")
    return True


def cited_documents(folder):
    """Return receipt digests for this folder, also checking any supplied originals."""
    result = {}
    for name, digest in EXTERNAL.items():
        path = SOURCES / name
        if path.parent == folder:
            check_document(path, digest)
            result[path.name] = digest
    return result
