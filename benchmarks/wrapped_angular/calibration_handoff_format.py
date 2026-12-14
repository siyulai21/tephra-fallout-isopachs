"""Allow-listed, bounded ZIP and array structures for private checkpoint interchange.

Only registered engine records and complete fit pairs are members. The package
is not encrypted. Never send it to a public path before the score-release gate.
"""

from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import re
import stat
from struct import Struct
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from .calibration_checkpoint import SIGNATURE
from .calibration_design import ARMS, FIELDS, MODES, PROBE_POWER, SEEDS
from .calibration_inputs import DESIGN_SHA256
from .calibration_receipts import require
from .calibration_runs import STUDY, digest
from .calibration_snapshots import CANDIDATE, EXPECTED


HEADER = "manifest.json"
MAX_HEADER = 256*1024
MAX_JSON = 256*1024
MAX_PACKET = 2*1024*1024
MAX_ENTRIES = 1+len(MODES)+2*252
MAX_SIZE = MAX_HEADER+len(MODES)*MAX_JSON+252*(MAX_JSON+MAX_PACKET)+MAX_ENTRIES*512
EOCD = Struct("<4s4H2IH")
NAMES = tuple(f"{s}-{i}-{a}" for s, i, a in product(FIELDS, SEEDS, ARMS))


def fingerprint(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected a SHA-256 digest")
    return value


def identity():
    """These are required by the receipt gate, irrespective of the packaging runtime."""
    require(len(set(NAMES)) == 84 and len(MODES) == 3, "Changed challenge roster")
    require(digest(STUDY/"design.json") == DESIGN_SHA256, "Changed prospective design")
    return dict(format="tephra-calibration-1", model=CANDIDATE, source_sha256=EXPECTED[CANDIDATE],
                engine_signature=SIGNATURE, design_sha256=DESIGN_SHA256,
                inputs_sha256=digest(STUDY/"synthetic/inputs.npz"))


def inventory(paths):
    """Construct every permitted path from the design, never from untrusted filenames."""
    names = set(paths)
    require(len(names) == len(paths), "Repeated checkpoint member")
    items = {}
    count = 0
    for mode in MODES:
        engine = f"{mode}/engine.json"
        if engine not in names:
            continue
        items[engine] = MAX_JSON
        for name in NAMES:
            stem = f"{mode}/{name}"
            if stem+".json" in names:
                items[stem+".npz"] = MAX_PACKET
                items[stem+".json"] = MAX_JSON
                count += 1
    require(names == set(items) and 1 <= count <= 252, "Unknown path or incomplete fit pair")
    return items, count


def canonical(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode("ascii")


def object_value(raw):
    def no_duplicates(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "Repeated JSON key")
        return result

    def reject(_):
        raise ValueError("Nonfinite JSON number")

    data = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates, parse_constant=reject)
    require(type(data) is dict, "Expected JSON record")
    # Also catches overflow in exponent notation such as 1e9999.
    canonical(data)
    return data


def manifest(files, parent=None):
    limits, count = inventory(files)
    for key, ceiling in limits.items():
        item = files[key]
        require(type(item) is dict and set(item) == {"bytes", "sha256"}, "Malformed file record")
        require(type(item["bytes"]) is int and 0 < item["bytes"] <= ceiling, "Unsafe file size")
        fingerprint(item["sha256"])
    return dict(**identity(), verified=count, parent_sha256=None if parent is None else fingerprint(parent),
                files=files)


def member(path):
    info = ZipInfo(path)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    info.compress_type = ZIP_STORED
    return info


def directory(stream, max_entries, max_size):
    """Reject large central directories, comments and multipart ZIPs before parsing members."""
    length = stream.seek(0, 2)
    require(EOCD.size <= length <= max_size, "Unexpected ZIP length")
    stream.seek(-EOCD.size, 2)
    magic, disk, start, local, entries, size, offset, comment = EOCD.unpack(stream.read(EOCD.size))
    require(magic == b"PK\x05\x06" and disk == start == comment == 0 and 1 <= local == entries <= max_entries
            and 0 < size <= entries*512 and offset+size == length-EOCD.size,
            "Unsupported or malformed ZIP directory")
    stream.seek(0)
    return entries


def array(raw, name):
    """Limit construction before any np.load call inside the numerical receipt reader."""
    stream = BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    require(version in ((1, 0), (2, 0)), "Unsupported NPY version")
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, _, dtype = reader(stream, max_header_size=2048)
    allowed = ([(2, 256*4**j) for j in range(1, 5)] if name == "draws.npy" else
               [(3, 2*(1 << PROBE_POWER))])
    require(shape in allowed and all(type(n) is int for n in shape)
            and dtype.str == "<f8" and not dtype.hasobject
            and stream.tell()+shape[0]*shape[1]*8 == len(raw), "Invalid forecast array schema")
    require(np.isfinite(np.frombuffer(raw, dtype="<f8", offset=stream.tell())).all(),
            "Nonfinite numerical entry")


def packet(raw):
    stream = BytesIO(raw)
    expected = {"draws.npy", "log_cm.npy"}
    require(directory(stream, 2, MAX_PACKET) == 2, "Unexpected packet size")
    with ZipFile(stream) as archive:
        infos = archive.infolist()
        require({v.orig_filename for v in infos} == expected and len(infos) == 2, "Unexpected arrays")
        for info in infos:
            require(info.filename == info.orig_filename and info.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                    and info.flag_bits == 0 and not info.comment and not stat.S_ISLNK(info.external_attr >> 16)
                    and 0 < info.file_size <= MAX_PACKET, "Unsafe nested ZIP entry")
            body = archive.read(info)
            require(len(body) == info.file_size, "Truncated numerical packet")
            array(body, info.filename)


def record(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def validate(path, raw):
    if path.endswith(".json"):
        object_value(raw)
    else:
        packet(raw)


def check(archive, count):
    """Validate a canonical manifest, all member digests and all nested array formats."""
    infos = archive.infolist()
    require(len(infos) == count and infos[0].orig_filename == HEADER, "Missing manifest")
    for info in infos:
        require(info.filename == info.orig_filename and info.create_system == 3
                and info.compress_type == ZIP_STORED and not info.flag_bits
                and not info.extra and not info.comment and info.external_attr == member(HEADER).external_attr
                and 0 < info.file_size == info.compress_size <= MAX_PACKET,
                "Unsafe private package member")
    require(infos[0].file_size <= MAX_HEADER, "Oversize private manifest")
    raw = archive.read(infos[0])
    data = object_value(raw)
    files = data.get("files")
    require(type(files) is dict, "Missing inventory")
    expected = manifest(files, data.get("parent_sha256"))
    require(canonical(expected) == raw, "Checkpoint does not match the frozen study")
    paths, _ = inventory(files)
    require([info.orig_filename for info in infos[1:]] == list(paths),
            "Unexpected or duplicate package path")
    for key in paths:
        payload = archive.read(key)
        require(record(payload) == files[key], "Damaged checkpoint member")
        validate(key, payload)
    return expected
