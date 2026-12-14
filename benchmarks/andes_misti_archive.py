"""Read only the two published Office documents from INGEMMET's C100 annex.

Never writes archive paths. Checks source hashes before using libarchive.
The original archive belongs in a caller-provided directory outside the repo.
"""
import argparse
import ctypes as c
import ctypes.util
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import stat
import zipfile

from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_geometry as geo


def checked_members(path):
    if geo.digest(cs.SRC/"publications.csv") != cs.INVENTORY:
        raise ValueError("Use the reviewed C100 archive metadata")
    rows = geo.read(cs.SRC/"publications.csv")
    archive = next(r for r in rows if r["file"] == path.name)
    if path.suffix != ".rar" or geo.digest(path) != archive["sha256"]:
        raise ValueError("Archive hash mismatch")
    expected = {r["location"]: (r["file"], r["sha256"]) for r in rows
                if r["file"].endswith(".docx")}
    name = ctypes.util.find_library("archive")
    if not name:
        raise RuntimeError("Use libarchive with RAR5 support or extract the two named members manually")
    library = c.CDLL(name)

    def fn(label, result, *args):
        call = getattr(library, "archive_"+label)
        call.restype, call.argtypes = result, args
        return call

    ptr, char, num = c.c_void_p, c.c_char_p, c.c_int
    handle = fn("read_new", ptr)()
    if not handle:
        raise RuntimeError("Could not open libarchive")
    error = fn("error_string", char, ptr)
    try:
        if fn("read_support_format_rar5", num, ptr)(handle) != 0:
            raise RuntimeError(error(handle))
        if fn("read_open_filename", num, ptr, char, c.c_size_t)(handle, bytes(path), 8192) != 0:
            raise RuntimeError(error(handle))
        entry = ptr()
        get = fn("read_next_header", num, ptr, c.POINTER(ptr))
        read = fn("read_data", c.c_ssize_t, ptr, ptr, c.c_size_t)
        buffer = c.create_string_buffer(65536)
        while True:
            status = get(handle, c.byref(entry))
            if status == 1:
                break
            if status != 0:
                raise RuntimeError(error(handle))
            mode = fn("entry_filetype", num, ptr)(entry)
            if stat.S_ISDIR(mode):
                continue
            size = fn("entry_size", c.c_longlong, ptr)(entry)
            if not stat.S_ISREG(mode) or not 0 < size < 100*1024**2:
                raise ValueError("Unexpected member")
            member = fn("entry_pathname_utf8", char, ptr)(entry).decode("utf-8")
            if member not in expected:
                raise ValueError(f"Unexpected member {member!r}")
            label, digest = expected.pop(member)
            content = BytesIO()
            while True:
                n = read(handle, buffer, len(buffer))
                if n < 0:
                    raise RuntimeError(error(handle))
                if n == 0:
                    break
                content.write(buffer.raw[:n])
                if content.tell() > size:
                    raise ValueError("Decompressed past the stated size")
            if (content.tell() != size or not zipfile.is_zipfile(content)
                    or sha256(content.getbuffer()).hexdigest() != digest):
                raise ValueError(f"Unexpected content of {member!r}")
            yield label, content.getvalue()
        if expected:
            raise ValueError("Missing annex")
    finally:
        fn("read_free", num, ptr)(handle)


def run(directory):
    if directory.resolve().is_relative_to(geo.ROOT):
        raise ValueError("Keep the source documents outside the repository")
    records = dict(checked_members(directory/"saca-ing-5309.rar"))
    for name, data in records.items():
        path = directory/name
        if path.exists():
            if geo.digest(path) != sha256(data).hexdigest():
                raise ValueError(f"Review the existing {name}")
        else:
            with path.open("xb") as f:
                f.write(data)
        print(name, sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
