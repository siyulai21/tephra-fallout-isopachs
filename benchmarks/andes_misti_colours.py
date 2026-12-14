"""Explore whether one Harker colour could have been used per field prefix.

This post-hoc check uses distances to visible ink. An overplotted marker
cannot force a bed age or identify the event in a different column.
"""
import argparse
from collections import defaultdict
import re

from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_harker as ht


def tally(rows, close=2, far=8):
    links = {r["code"]: r["log_no"] for r in geo.read(cs.OUT/"attachments.csv") if r["code"]}
    by_id = defaultdict(list)
    for r in rows:
        if r["basis"] == "dry":
            by_id[r["id"]].append(r)
    for code, projections in by_id.items():
        if len(projections) != 8:
            raise ValueError("Missing marker projection")
        votes = {}
        for label in ht.COLOURS:
            chosen = [r for r in projections if float(r["d_"+label]) <= close and all(
                float(r["d_"+other]) > far for other in ht.COLOURS if label != other)]
            votes[label] = len(chosen)
        majority = next((key for key, value in votes.items() if value >= 5), "")
        prefix, suffix = code.rsplit("-", 1)
        site = re.match(r"\d+", suffix).group()
        yield dict(close=close, far=far, id=code, family=prefix, stem=prefix+"-"+site,
                   log_no=links[code], **votes, majority=majority)


def run(write=False):
    data = geo.read(ht.OUT/"projections.csv")
    records = [r for a, b in ((2, 8), (1, 8), (4, 4), (2, 16))
               for r in tally(data, a, b)]
    key = ht.OUT/"age-colours.csv"
    if write:
        key.write_bytes(geo.tab(records))
    elif geo.tab(records) != key.read_bytes():
        raise ValueError("Colour attribution check changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
