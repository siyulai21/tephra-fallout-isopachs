"""Freeze proximal disk tests by geometry, qualification and station identity only."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from subprocess import run

import numpy as np
from pyproj import Geod
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

from benchmarks.european_airfall import ROOT, csv_bytes, json_bytes


OUT = ROOT/"comparisons/wrapped-angular-covariance/proximal-surveys"
ROSTER = "0dc542d09275156363b12c5fae857ef410d31ac85714c0f3fbadca6382a9e0b4"
GEOD = Geod(ellps="WGS84")
RADII = (3000, 1000, 3350, 6000, 12000)
GUARD_M = 350
KINDS = ("measurement", "lower_limit", "upper_limit", "interval")
POLICIES = ("measured", "standard")
FAMILIES = {"sakurajima": ("sakurajima-bunmei", "sakurajima-anei", "sakurajima-satsuma"),
            "mocho": ("mocho-neltume", "mocho-pirehueico", "mocho-enco", "mocho-huilo")}
DIRECT = {"table", "grid", "gis"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def records(payload):
    return list(csv.DictReader(StringIO(payload.decode("utf-8-sig"))))


def text_ids(values):
    return " ".join(sorted(values))


def point(row, lon="longitude", lat="latitude"):
    return float(row[lon]), float(row[lat])


def geodesic(a, b):
    return round(GEOD.inv(*a, *b)[2], 3)


class Archive:
    def __init__(self):
        pinned = (OUT/"registered.json").read_bytes()
        require(digest(pinned) == ROSTER, "Survey roster has changed")
        doc = json.loads(pinned)
        self.commit = doc["commit"]
        self.locks = doc["source_sha256"]
        self.surveys = {s["slug"]:s for s in doc["surveys"]}
        require(len(self.surveys) == 31, "Survey count")
        self.data = {}
        for k, h in self.locks.items():
            p = ROOT/k
            payload = p.read_bytes() if p.exists() else b""
            if digest(payload) != h:
                # A subsequent catalog revision may supersede the active path.
                result = run(["git", "show", self.commit+":"+k], capture_output=True, cwd=ROOT)
                payload = result.stdout
            require(digest(payload) == h, f"Recover {k} from {self.commit}")
            self.data[k] = payload
        # The numerical engine used these links for grouping named occurrences.
        # Extract the literal tuple without importing or executing that implementation.
        v = ast.parse(self.data["src/empirical_isopach/models/wrapped_angular/validation.py"])
        value = next(n.value for n in v.body if isinstance(n, ast.Assign) and
                     any(isinstance(t, ast.Name) and t.id == "LINKED" for t in n.targets))
        self.linked = ast.literal_eval(value)
        require(len(self.linked) == 5, "Linked identities")

    def table(self, path):
        return records(self.data[path])


def read_geometry(archive, slug):
    """Use the reported source role and preserve physical CSV line numbers."""
    raw = archive.surveys[slug]
    reported, training = (archive.table(raw[name]) for name in ("reported", "fitting"))
    vents = {point(r, "Vent Lon", "Vent Lat") for r in reported if r["Vent Lon"]}
    require(len(vents) == 1, f"Ambiguous vent at {slug}")
    origin = next(iter(vents))
    sites, skipped = {}, []
    for line, (r, t) in enumerate(zip(reported, training, strict=True), 2):
        keys = ("EvidenceID", "Lon", "Lat", "Vent Lon", "Vent Lat", "Pseudo")
        require(all(r.get(k) == t.get(k) for k in keys), f"Changed row identity {slug} {line}")
        if r.get("Pseudo", "").lower() in ("yes", "1", "1.0", "true"):
            skipped.append(line)
            continue
        key = r.get("EvidenceID", f"source-row-{line:03d}")
        kind = r.get("Kind", "measurement")
        require(key and " " not in key and key not in sites and kind in KINDS, f"ID or type {slug} {line}")
        require(t.get("Kind", "measurement") == ("measurement" if kind == "lower_limit" else kind),
                "Unexpected fitting policy")
        xy = point(r, "Lon", "Lat")
        radial = geodesic(origin, xy)
        sites[key] = dict(slug=slug, id=key, csv_line=line, longitude=xy[0], latitude=xy[1],
                          distance_m=radial, kind=kind, sector=round(GEOD.inv(*origin, *xy)[0] % 360, 5))
    return origin, sites, skipped


def components(sites, linked):
    """Close all 350 m pairs and all registered same-survey source links transitively."""
    keys = list(sites)
    index = {k:i for i, k in enumerate(keys)}
    x, y = np.array([point(r) for r in sites.values()]).T
    i, j = np.triu_indices(len(keys), 1)
    d = GEOD.inv(x[i], y[i], x[j], y[j])[2]
    names = {}
    for a, b, gap in zip(i, j, d, strict=True):
        if round(float(gap), 3) <= GUARD_M:
            names[(a, b)] = "coincident" if not gap else "proximity"
    for number, ids in enumerate(linked, 1):
        require(set(ids) <= set(keys), "Named links incomplete")
        for a in ids:
            for b in ids:
                pair = index[a], index[b]
                if pair[0] < pair[1]:
                    names[pair] = f"registered-{number}"
    matrix = np.zeros((len(keys), len(keys)), bool)
    pairs = []
    for (a, b), why in sorted(names.items()):
        matrix[a, b] = True
        p, q = sites[keys[a]], sites[keys[b]]
        pairs.append(dict(slug=p["slug"], left=p["id"], right=q["id"], basis=why,
                          separation_m=geodesic(point(p), point(q)), left_m=p["distance_m"],
                          right_m=q["distance_m"], crosses_3km=(p["distance_m"] <= 3000) != (q["distance_m"] <= 3000)))
    count, labels = connected_components(csr_matrix(matrix), directed=False)
    sets = defaultdict(list)
    for key, group in zip(keys, labels, strict=True):
        sets[int(group)].append(key)
    for entries in sets.values():
        leader = min(entries)
        for key in entries:
            sites[key].update(group=leader, group_size=len(entries))
    return int(count), pairs


def cross_surveys(collection):
    """Exact matching of stored coordinates, with different reported eruptions kept separate."""
    table = defaultdict(list)
    for slug, sites in collection.items():
        for k, r in sites.items():
            table[point(r)].append((slug, k, r["distance_m"]))
    rows = []
    for location, entries in sorted(table.items()):
        for i, (s, k, m) in enumerate(entries):
            for t, u, n in entries[i+1:]:
                if s != t:
                    rows.append(dict(longitude=location[0], latitude=location[1], slug=s, id=k, distance_m=m,
                                     other_slug=t, other_id=u, other_distance_m=n))
    return rows


def location(slug, key):
    """Basis of the accepted coordinate. Field-table digits do not certify accuracy."""
    if slug == "mazama":
        return "map", "Young Appendix 1d section dots"
    if slug == "b-tm":
        if key in {"miy-west", "miy-guan"}:
            return "map", "Miyamoto open measurement circles at kilometre scale"
        if key == "old-002":
            return "table", "Chen summit section DMS"
        return "table", "Miyamoto field station or Table 1"
    if slug == "minoan":
        if key.startswith("BS76"):
            return "digitized-table", "Bond and Sparks dots tabulated by Duman"
        if key == "AKR-CITY":
            return "locality", "Settlement sections"
        return "table", "Named study sample coordinates"
    if slug == "ilopango-tbj":
        if key.startswith("SM75"):
            return "map", "SS-12t sample map"
        if key == "E16-CARMEN":
            return "interpreted", "Invalid printed DMS interpreted using locality"
        return "table", "Workbook or Appendix 2-A"
    if slug.startswith("sakurajima-"):
        if key.startswith("S2-"):
            return "table", "Nishihara Table S2 field coordinates"
        if key.startswith(("P2-", "P3-")):
            return "map", "Vector literature diamond on registered regional and proximal plates"
        if key.startswith("I16-"):
            return "table", "Field DMS label"
        if key.startswith(("A24-", "K68-")):
            return "map", "Araya sampling circle or Kobayashi pit"
        if key.startswith(("KS64-", "IJI-", "T11-", "KURP")):
            return "locality", "Settlement, landmark or observatory yard"
    if slug == "pinatubo-1991-layer-c":
        return "map", "Figure 7 graticule or Koyaguchi map"
    if slug == "laacher-see":
        return "compilation", "LSTbase, location accuracy heterogeneous"
    if slug == "campanian-ignimbrite":
        return "mixed", "Literature sections with heterogeneous placement"
    if slug == "aira-osumi":
        if key.startswith("G"):
            return "gis", "GSJ field layer"
        if key.startswith(("FK00-", "K83-")):
            return "map", "Mapped field sections"
        return "mixed", "Named station and source record"
    if slug == "shikotsu-1":
        return ("map", "Yamagata Figure 4") if key.startswith("Y00") else ("gis", "GSJ point")
    if slug == "cordon-caulle-2011":
        return "grid", "Section UTM, zone from source row"
    if slug == "el-chichon-1982":
        if key == "ECB-048":
            return "interpreted", "DMS preferred despite grid disagreement"
        return "table", "Carey DMS"
    if slug == "vesuvius-pollena-472":
        return "grid", "Di Vito locality UTM 33N"
    if slug == "fuji-1707":
        return "gis", "Miyaji KML, release edition"
    if slug == "mount-st-helens-1980":
        if key.startswith("MSH-USGS"):
            return "map", "USGS map and section crosswalk"
        return "table", "Carey station"
    if slug == "taupo-232":
        return "grid", "NZMS 260 references with recovered 100 km digits"
    if slug == "kikai-akahoya":
        return "table", "Haruta field workbook"
    if slug.startswith("mocho-") and key.startswith("SD6-"):
        return "table", "Rawson SD6"
    if slug == "askja-1875":
        return "map", "Figure 10a or later shoreline-registered section"
    if slug == "calbuco-2015":
        if key.startswith("RO-"):
            return "map", "Romero Figure 1B"
        return "table", "Mingari survey files"
    if slug == "tajogaite-2021":
        if key.startswith("S"):
            return "gis", "Shatto PointZ"
        if key.startswith("LP"):
            return "mixed", "Bonadonna outcrop and specimen crosswalk"
        return "table", "Romero workbook"
    raise ValueError(f"Unreviewed proximal coordinate {slug} {key}")


def documented_variants(archive, slug):
    """Alternatives assess eligibility only. They never change the released input."""
    if slug == "tajogaite-2021":
        for r in archive.table("data/sources/tajogaite-2021/emsr546-vents.csv"):
            yield "MONIT63-"+r["ogr_fid"], point(r), {}
        require("28°36′54.17″ N, 17°52′07.00″ W".encode() in
                archive.data["data/audits/tajogaite-2021/SEARCH.md"], "Opening control")
        yield "first-opening", (-(17+52/60+7/3600), 28+36/60+54.17/3600), {}
    elif slug == "fuji-1707":
        places = {r["symbol"]:point(r) for r in archive.table("data/audits/fuji-hoei-revision/baba-2022/symbols.csv")}
        for name in ("opening", "II", "III"):
            yield name, places[name], {}
        yield "opening-and-named-diamonds", places["opening"], {"HO-A-040": places["MK4"],
                                                               "HO-A-060": places["MK2"]}
    elif slug == "mazama":
        markers = archive.table("data/audits/Mazama/young-marker-review/section-register.csv")
        for key in ("previous", "upper_kirk_anchor"):
            changes = {r["evidence_id"]:point(r, key+"_longitude", key+"_latitude")
                       for r in markers if r[key+"_longitude"]}
            yield key, None, changes
    elif slug == "minoan":
        marks = archive.table("data/audits/Minoan/occurrence-review/bond-1976/readings.csv")
        yield "shoreline", None, {r["id"]:point(r, "registered_longitude", "registered_latitude") for r in marks}
    elif slug == "askja-1875":
        marks = archive.table("data/audits/askja-1875/localities.csv")
        yield "scale-bar", None, {r["id"]:point(r, "scale_lon", "scale_lat") for r in marks if r["scale_lon"]}
    elif slug == "b-tm":
        readings = archive.table("data/audits/B-Tm/two-phase/costa-crosswalk.csv")
        p77 = next(r for r in readings if r["costa_id"] == "P77")
        require(p77["evidence_id"] == "old-002", "Summit alternative")
        yield "Costa-P77", None, {"old-002": point(p77, "longitude_as_printed", "latitude_as_printed")}
    elif slug == "el-chichon-1982":
        require("17.3602° N, 93.2297° W".encode() in archive.data["data/audits/el-chichon-1982/README.md"],
                "Alternative summit")
        yield "GVP", (-93.2297, 17.3602), {}
        marks = archive.table("data/audits/el-chichon-1982/localities.csv")
        c = next(r for r in marks if r["id"] == "ECB-048")
        yield "grid-048", None, {c["id"]: point(c, "projected_lon", "projected_lat")}


def comparison(archive, slug, origin, sites):
    old = {k for k, r in sites.items() if r["distance_m"] <= 3000}
    for name, moved, shifts in documented_variants(archive, slug):
        source = moved or origin
        distances = {k: geodesic(source, shifts.get(k, point(r))) for k, r in sites.items()}
        change = {k for k, radius in distances.items() if radius <= 3000}
        affected = [k for k in sites if k in shifts and shifts[k] != point(sites[k])]
        yield dict(slug=slug, variant=name, vent_lon=source[0], vent_lat=source[1],
                   source_shift_m=geodesic(origin, source), moved_sites=len(affected),
                   max_station_shift_m=max([0.]+[geodesic(point(sites[k]), shifts[k]) for k in affected]),
                   first_m=min(distances.values()), observed=len(change),
                   measured=sum(sites[k]["kind"] == "measurement" for k in change),
                   gained=text_ids(change-old), lost=text_ids(old-change),
                   new_radii_m=" ".join(f"{k}={distances[k]}" for k in sorted(change^old)))


def design(sites, radius, policy):
    """Withhold entire observed disk. The 350 m exterior buffer is independent of reports."""
    test = {key for key, r in sites.items() if r["distance_m"] <= radius}
    blocked = {sites[k]["group"] for k in test}
    outer = {k for k, r in sites.items() if r["distance_m"] > radius+GUARD_M}
    available = {k for k in outer if sites[k]["group"] not in blocked}
    train = available if policy == "standard" else {k for k in available if sites[k]["kind"] == "measurement"}
    return train, test, outer-available, set(sites)-outer-test


def support(sites, ids):
    coordinates = np.asarray([point(sites[k]) for k in sorted(ids) if sites[k]["kind"] == "measurement"])
    if not len(coordinates):
        return 0, 0
    values = np.unique(coordinates, axis=0)
    return len(values), int(np.linalg.matrix_rank(values-values.mean(axis=0)))


def case_memberships(archive, slug, sites, units):
    for radius in RADII:
        for policy in POLICIES:
            train, test, linked, annular = design(sites, radius, policy)
            measured = {k for k in test if sites[k]["kind"] == "measurement"}
            n_points, rank = support(sites, train)
            status = "eligible"
            if not test:
                status = "no-stations"
            elif n_points < 6 or rank < 2:
                status = "insufficient-training"
            elif not measured:
                status = "bounds-only"
            key = ""
            if status in {"eligible", "bounds-only"}:
                table = archive.surveys[slug]["fitting"]
                signature = digest((slug+"\n"+archive.locks[table]+"\n"+text_ids(train)).encode())
                key = slug+"-"+signature[:12]
                unit = units.setdefault(key, dict(slug=slug, unit=key, training_sha256=signature,
                                                  training=sorted(train), targets=set(), designs=[]))
                require(unit["training"] == sorted(train) and unit["training_sha256"] == signature,
                        "Signature collision")
                unit["targets"].update(test)
                unit["designs"].append(f"{radius}-{policy}")
            kinds = Counter(sites[k]["kind"] for k in test)
            yield dict(slug=slug, radius_m=radius, policy=policy, status=status, unit=key,
                       targets=len(test), **{k:kinds[k] for k in KINDS},
                       measured_groups=len({sites[k]["group"] for k in measured}),
                       reported_coordinates=sum(location(slug, k)[0] in DIRECT for k in measured),
                       first_train_m=min((sites[k]["distance_m"] for k in train), default=""),
                       n_train=len(train), n_distinct_measured=n_points, rank=rank,
                       annulus=text_ids(annular), linked_exterior=text_ids(linked), test=text_ids(test))


def finish_units(collection, models):
    rows = []
    for entry in models.values():
        key = entry["unit"]
        slug = entry["slug"]
        rec = collection[slug]
        training = entry["training"]
        targets = sorted(entry["targets"])
        require(not set(training) & set(targets), f"Target leakage at {key}")
        require(not {rec[k]["group"] for k in targets} & {rec[k]["group"] for k in training},
                "Grouped leakage")
        counts = Counter(rec[k]["kind"] for k in training)
        n = len(training)
        events = counts["interval"]+counts["upper_limit"]
        rows.append(dict(slug=slug, unit=key, training_sha256=entry["training_sha256"],
                         uses=text_ids(entry["designs"]), n_train=n, n_targets=len(targets),
                         n_training_minima=counts["lower_limit"], n_training_bounds=events,
                         screen_matrix_entries=n*n, event_matrix_entries=events*events,
                         training=text_ids(training), targets=text_ids(targets)))
    return rows


def family(slug):
    return next((k for k, group in FAMILIES.items() if slug in group), slug)


def build():
    archive = Archive()
    cases, available, links, roles, check, near = [], {}, [], [], [], []
    units = {}
    ignored = []
    for slug in archive.surveys:
        origin, sites, skipped = read_geometry(archive, slug)
        available[slug] = sites
        ignored.extend(dict(slug=slug, csv_line=n, excluded="pseudo") for n in skipped)
        linked = archive.linked if slug == "b-tm" else ()
        count, pairs = components(sites, linked)
        links.extend(pairs)
        d = [r["distance_m"] for r in sites.values()]
        closest = min(sites, key=lambda k: sites[k]["distance_m"])
        cases.append(dict(slug=slug, family=family(slug), total=len(sites), groups=count, links=len(pairs),
                          vent_lon=origin[0], vent_lat=origin[1], closest=closest, minimum_m=min(d),
                          **{f"within_{r}m":sum(x <= r for x in d)
                             for r in (1000, 2000, 2650, 3000, 3350, 4000, 6000, 12000)},
                          measured_3km=sum(r["distance_m"] <= 3000 and r["kind"] == "measurement"
                                           for r in sites.values())))
        for k, row in sites.items():
            if row["distance_m"] > 13000:
                continue
            role, basis = location(slug, k)
            m = row["distance_m"]
            near.append(dict(**row, role=role, basis=basis, signed_offset_m=round(m-3000, 3),
                             within_3km=m <= 3000, within_350m_of_edge=abs(m-3000) <= 350,
                             within_1km_of_edge=abs(m-3000) <= 1000))
        check.extend(comparison(archive, slug, origin, sites))
        roles.extend(case_memberships(archive, slug, sites, units))
    tables = {"inventory": cases, "pseudo":ignored, "positions":near, "links": links,
              "shared-coordinates":cross_surveys(available), "placement-tests":check,
              "designs":roles, "units":finish_units(available, units)}
    payloads = {OUT/(file+".csv"):csv_bytes(list(rows[0]), rows) for file, rows in tables.items()}
    payloads[OUT/"geometry.json"] = json_bytes(dict(roster_sha256=ROSTER,
        overview={name:len(rows) for name, rows in tables.items()},
        outputs={p.name:digest(b) for p,b in payloads.items()}))
    return payloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    docs = build()
    for path, payload in docs.items():
        if args.verify:
            require(path.read_bytes() == payload, "Review "+str(path))
        else:
            path.write_bytes(payload)
    print(json.loads(docs[OUT/"geometry.json"])["overview"], "no fits")


if __name__ == "__main__":
    main()

