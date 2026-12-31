"""Join figure rows to the registered source evidence without changing fitting inputs."""
import csv
from collections import defaultdict
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data/audits"

# These are the row-level ledgers for the registered editions. Source IDs already in
# the fitting table take precedence. The two older manifests expose their CSV row.
SURVEY_LABELS = {
    "soufriere-st-vincent-2021": "",
    "hunga-2022": "",
    "tambora": "",
    "novarupta-1912": "",
    "reventador-2002": "",
    "vesuvius-1631": "",
    "veidivotn-1477": "",
    "aniakchak-1931-t1": "Nicholson (2003), App. A and Fig. 10",
    "calbuco-2015": "",
    "tajogaite-2021": "",
    "askja-1875": "",
    "el-chichon-1982": "Carey and Sigurdsson (1986)",
    "vesuvius-pollena-472": "Di Vito et al. (2024)",
    "fuji-1707": "Miyaji et al. (2011)",
    "mount-st-helens-1980": "Durant et al. (2009)",
    "taupo-232": "Smith (1998), App. 1",
    "kikai-akahoya": "Haruta et al. (2026)",
    "hudson-1991": "",
    "mocho-neltume": "",
    "mocho-pirehueico": "",
    "mocho-huilo": "",
    "mocho-enco": "",
}
LEDGERS = {
    **{slug: f"{slug}/localities.csv" for slug in SURVEY_LABELS},
    "tambora": "tambora-1815/sequence/localities.csv",
    "aniakchak-1931-t1": "aniakchak-1931/localities.csv",
    "fuji-1707": "fuji-1707/speedway/localities.csv",
    "mount-st-helens-1980": "mount-st-helens-1980/reinspection/localities.csv",
    "sakurajima-anei": "Sakurajima-historical/anei/localities.csv",
    "cordon-caulle-2011": "cordon-caulle-2011/localities.csv",
    "toya": "toya/localities.csv",
    "laacher-see": "Laacher-See/second-review/localities.csv",
    "campanian-ignimbrite": "Campanian-Ignimbrite/occurrence-review/localities.csv",
    "aso-4": "Aso-4/occurrence-review/localities.csv",
    "b-tm": "B-Tm/two-phase/sites.csv",
    "ilopango-tbj": "Ilopango-TBJ/petapilla/localities.csv",
    "minoan": "Minoan/occurrence-review/localities.csv",
    "pinatubo-1991-layer-c": "Pinatubo-1991/reaudit/localities.csv",
    "sakurajima-satsuma": "Sakurajima-Satsuma/selection.csv",
    "ytt": "YTT/second-review/sites.csv",
    "okmok-ii": "okmok-ii/ledger.csv",
    "pelee-p1": "pelee-p1/ledger.csv",
}
PINATUBO_SOURCES = {
    "P2": "Paladio-Melosantos et al., Table 2",
    "P7": "Paladio-Melosantos et al., Fig. 7",
    "K3": "Koyaguchi & Tokuno, Fig. 3",
    "WW1": "Wiesner & Wang, Table 1",
    "W04": "Wiesner et al. (2004), Table 1",
    "H01": "Hess et al. (2001), Table 1",
    "AIR": "Casadevall et al., airfield observations",
    "S99": "SÜDMEER (1999), section 3.4",
}
ASO_ATLAS_LABELS = {
    "叶内敦子1990": "Kanauchi (1990)",
    "入谷2005": "Iriya et al. (2005)",
    "公文富士夫1990": "Kumon (1990)",
    "森江孝志2001": "Morie et al. (2001)",
    "長橋良隆2022": "Nagahashi et al. (2022)",
    "中島正志1998": "Nakajima and Fujii (1998)",
    "中島正志1999": "Nakajima (1999)",
    "大嶋秀明1997": "Oshima et al. (1997)",
    "山元孝広2012": "Yamamoto (2012)",
}


def lookup(rows, field, *, accepted=None):
    """Use original evidence identity or an explicitly recorded accepted row."""
    found = {}
    for row in rows:
        if not row[field] or (accepted is not None and not row[accepted]):
            continue
        key = row[field]
        if key in found:
            raise ValueError(f"Repeated source-ledger key {key}")
        found[key] = row
    return found


def check_position(raw, audit, lat, lon):
    if any(abs(float(raw[column]) - float(audit[field])) > 1e-7
           for column, field in (("Lat", lat), ("Lon", lon))):
        raise ValueError(f"Source row position differs from fitting table: {audit}")


def phase_provenance(register):
    """Use each section once, keeping the source for every constituent fall bed."""
    groups = defaultdict(list)
    with register.open(newline="", encoding="utf-8-sig") as stream:
        for bed in csv.DictReader(stream):
            groups[bed["SectionID"]].append(bed)

    def get(raw, number):
        key = raw["EvidenceID"]
        if key not in groups:
            raise ValueError(f"No section for input row {number} at {key}")
        beds = groups[key]
        for bed in beds:
            check_position(raw, bed, "Lat", "Lon")
        refs = list(dict.fromkeys(bed["Reference"] for bed in beds))
        if not all(refs):
            raise ValueError(f"Uncited phase at {key}")
        source = raw.get("Reference") or " · ".join(refs)
        return key, source, refs[0] if len(refs) == 1 else source

    return register, get


def provenance_reader(slug):
    """Return the ledger and a callable providing the ID, full source and optional short label."""
    ledger = AUDITS / LEDGERS[slug] if slug in LEDGERS else None
    if slug == "calbuco-2015":
        ledger = AUDITS.parent / "inputs/calbuco-2015-phases.csv"
    if ledger:
        with ledger.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    if slug == "calbuco-2015":
        from benchmarks.phase_sources import calbuco_survey
        keyed = lookup(calbuco_survey(rows), "EvidenceID")
    elif slug in {"okmok-ii", "pelee-p1"}:
        keyed = lookup(rows, "SectionID")
    elif slug in SURVEY_LABELS or slug in {"aso-4", "minoan", "cordon-caulle-2011", "toya"}:
        keyed = lookup(rows, "id")
    elif slug == "ytt":
        keyed = lookup(rows, "record_id")
        with (AUDITS / "YTT/marine-stations.csv").open(newline="", encoding="utf-8") as f:
            for key, update in lookup(csv.DictReader(f), "record_id").items():
                row = keyed[key]
                row.update(latitude=update["latitude"], longitude=update["longitude"])
                row["source"] += ". Position from " + update["station"] + ", doi:" + update["position_doi"]
                if update["log_review"]:
                    row["source"] += ". " + update["log_review"]
        with (AUDITS / "YTT/sonne.csv").open(newline="", encoding="utf-8") as f:
            for fix in csv.DictReader(f):
                if fix["Decision"] == "refine":
                    row = keyed[fix["EvidenceID"]]
                    row.update(latitude=fix["Lat"], longitude=fix["Lon"])
                    row["source"] += (". Position from PANGAEA " + fix["Event"] + ", " + fix["UTC"]
                                      + " UTC, https://www.pangaea.de/expeditions/events/SO189%2F2")
    elif slug == "sakurajima-satsuma":
        keyed = lookup(rows, "evidence_id", accepted="accepted_csv_row")
    elif slug == "sakurajima-anei":
        keyed = lookup(rows, "EvidenceID", accepted="accepted_csv_row")
        with (AUDITS.parent / "sources/sakurajima-anei/soil-pits.csv").open(encoding="utf-8", newline="") as stream:
            pits = lookup(csv.DictReader(stream), "EvidenceID")
    elif slug in {"b-tm", "ilopango-tbj", "pinatubo-1991-layer-c"}:
        keyed = lookup(rows, "EvidenceID" if slug == "pinatubo-1991-layer-c" else "id")

    additional = {}
    if slug == "okmok-ii":
        # Two Unalaska sections each contribute two disjoint beds at one GPS fix.
        stations = AUDITS.parent / "sources/unalaska-holocene/stations.csv"
        with stations.open(encoding="utf-8", newline="") as f:
            fixes = lookup(csv.DictReader(f), "row")
        with (AUDITS / slug / "unalaska.csv").open(encoding="utf-8", newline="") as f:
            for bed in csv.DictReader(f):
                station = fixes[bed["StationsRow"]]
                key = bed["SectionID"]
                if (station["StationID"].upper() != bed["Station"] or key in keyed
                        or additional.setdefault(key, station) != station):
                    raise ValueError(f"Conflicting Unalaska station for {key}")
    if slug in {"hudson-1991", "toya"}:
        table, key = (("fissure.csv", "EvidenceID") if slug == "hudson-1991"
                      else ("ichinohe.csv", "Candidate"))
        with (AUDITS / slug / table).open(encoding="utf-8", newline="") as f:
            additional = lookup(csv.DictReader(f), key)
        if slug == "hudson-1991":
            with (AUDITS / slug / "aysen-fields.csv").open(encoding="utf-8", newline="") as f:
                fields = lookup(csv.DictReader(f), key)
            if additional.keys() & fields.keys():
                raise ValueError("Duplicate Hudson field identifier")
            additional.update(fields)

    def get(raw, number):
        identity = raw.get("EvidenceID", "")
        if identity in additional:
            field = additional[identity]
            if slug == "okmok-ii":
                check_position(raw, field, "Lat_nad83", "Long_nad83")
                return identity, raw["Reference"], "Larsen et al. (2026) · " + field["StationID"]
            check_position(raw, field, "Lat", "Lon")
            return identity, field["Reference"], field["Reference"].split(", ")[0]
        label = ""
        source = raw.get("Reference") or raw.get("Refs") or raw.get("Source", "")
        if slug in SURVEY_LABELS:
            row = keyed[identity]
            if slug == "calbuco-2015":
                check_position(raw, row, "Lat", "Lon")
                if identity == "TEPU-T5":
                    label = "Romero et al. (2023), Fig. 9B"
                elif identity.startswith("RO-DF"):
                    label = "Romero et al. (2016), " + (
                        "Table 2" if identity in {"RO-DF02", "RO-DF10"} else "Fig. 3")
                elif identity.startswith("V-"):
                    label = {"V-CAL006": "UKRI 114389, Locs F7", "V-CAL093": "UKRI 114389, Locs F94",
                             "V-CAL112": "UKRI 114389, Locs F113"}.get(identity, "Van Eaton et al. (2016), S3")
                return identity, row["Reference"], label or source.split(", ")[0]
            check_position(raw, row, "latitude", "longitude")
            source = row["reference"]
            label = SURVEY_LABELS[slug] or source.split(", ")[0]
            if identity.startswith("MSH-USGS-"):
                label = f"USGS (1981), Fig. {identity.split('-')[2]}"
            if identity.startswith("ASK-D-"):
                label = "Sparks et al. (1981), Fig. 10a"
            if identity == "ASK-0761":
                label = "Meara (2011), Fig. 5.15"
            if identity == "HO-A-028":
                label = "Miyaji et al. (Nihon 2011), Table 2"
            if identity == "HO-A-072":
                label = "Miyaji (2011) / Magill (2015)"
            if identity == "KA-MIY88":
                label = "Miyawaki excavation report (2020)"
            if identity == "RNC-165":
                label = "Smith (1998), Fig. 4.14"
        elif slug in {"al-madinah-1256", "kilauea-1924", "corbetti-wkyp"}:
            label = source.split(",")[0]
        elif slug == "cerro-blanco":
            figure = "8b" if "Fig. 8b" in source else "6"
            label = f"Fernández-Turiel et al. (2019) · Fig. {figure}"
        elif slug == "cerro-negro-1995":
            label = {"MP": "GVP (1995) · town", "WSW": "Hill et al. (1998) · bearing",
                     "HE": "INETER (1995) · Hotel Europa", "F4": "INETER (1995) · F4",
                     "LM": "INETER (1995) · La Mula"}.get(identity, "Hill et al. (1998) · survey")
        elif slug == "sii-aks-1700":
            label = ("Osman et al. (2026) · S1" if identity.startswith("T")
                     else "Gallo (2018) · Fig. 3.3")
        elif slug == "kelud-2014":
            label = {
                "U": "UGM · Williams et al. (2020)",
                "N": "Nakada et al. (2016) · Fig. 2",
                "M": "Maeno et al. (2019) · field",
                "W": "Maeno et al. (2019) · eyewitness",
                "G": "Goode et al. (2019) · Table 3",
                "H": "Majalah Arkeologi Indonesia (2014)",
                "P": "Malawani et al. (2019) · Fig. 1",
            }[identity[0]]
        elif slug in ("hudson-ho", "maca-mac1", "mentolat-men1", "monte-burney-mb2", "reclus-r1"):
            label = source.split(", ", 1)[0]
        elif slug == "pelee-p1":
            row = keyed[identity]
            check_position(raw, row, "Lat", "Lon")
            if identity.startswith("MP-"):
                label = "Carazzo et al. (2012) · site " + identity.removeprefix("MP-")
            else:
                label = source.split(",", 1)[0] + " · " + identity.removeprefix("P1-")
        elif slug == "okmok-ii":
            row = keyed[identity]
            check_position(raw, row, "Latitude", "Longitude")
            label = "Burgisser (2005) · " + row["Marks"]
        elif slug == "upper-scoriae-2" and identity in {"U1593A", "U1593B"}:
            label = "Metcalfe et al. (2026) · Tables S1, S4, S6"
        elif slug == "cape-tripiti" and identity == "U1600A":
            label = "Kutterolf et al. (2024) · U1600 log, Pank et al. (2026) · S15"
        elif slug in {"lower-pumice-2", "upper-scoriae-1", "upper-scoriae-2", "cape-thera", "middle-pumice"}:
            if identity.startswith("D"):
                label = "Druitt et al. (1989) · Fig. 11"
            elif identity == "PHI":
                label = "Wulf et al. (2020) · Table S1-1"
            elif identity.startswith("P"):
                label = "Kutterolf et al. (2021) · Table 3"
            else:
                label = {
                    "KL49": "Wulf et al. (2020) · Table 2",
                    "KAT": "Druitt et al. (1989) · Fig. 13a",
                    "SAN15-12": "Wulf et al. (2020) · Table S1-1",
                    "U1592A": "Metcalfe et al. (2025) · Tables S1, S2, S4",
                    "U1593A": "Metcalfe et al. · Tables S1, S6",
                    "ANW": "Keller et al. (2014) · Fig. 6a",
                    "ANE": "Keller et al. (2014) · Fig. 6a",
                    "KL51": "Wulf et al. (2020) · Table 2",
                    "LC21": "Satow et al. (2015) · Table 2",
                    "SAN15-03": "Wulf et al. (2020) · Table S1-1",
                    "SAN15-09": "Wulf et al. (2020) · Table S1-1",
                    "SAN15-04": "Wulf et al. (2020) · Table S1-1",
                    "SAN15-27": "Wulf et al. (2020) · Table S1-1",
                    "TR172-27": "Kutterolf et al. (2021) · CA17",
                    "U1593B": "Metcalfe et al. · Tables S1, S6",
                }[identity]
        elif slug == "vourvoulos":
            if identity.startswith("D"):
                label = "Druitt et al. (1989) · Fig. 11"
            elif identity == "LC21":
                label = "Satow et al. (2015) · Table 2"
            else:
                label = "Wulf et al. (2020) · Table S1-1"
        elif slug == "raluan-scoria":
            label = "Nairn et al. (1995) · Figs. 6, 8" if identity == "R04" else "Nairn et al. (1995) · Fig. 8"
        elif slug == "cotopaxi-layer-3":
            label = "Biass & Bonadonna (2011) · Fig. 2A"
        elif slug == "cotopaxi-layer-5":
            if identity == "CP001":
                label = "Tsunematsu (2012) · Fig. 2.1"
            elif "10.1186/s13617-018-0081-1" in raw["Reference"]:
                label = "Biass et al. (2019) · Table 2"
            else:
                label = "Biass & Bonadonna (2011) · Fig. 2B"
        elif slug == "kurile-lake-ko":
            if identity == "IKIP00-SUM1":
                label = "Ishizuka · IKIP 2000, Fig. 2a"
            elif identity.startswith("G14-"):
                label = "Glushkova et al. (2014) · Table 1, " + identity[4:]
            elif identity.startswith("H11-"):
                label = "Hasegawa et al. (2011) · Fig. 6, YA"
            elif identity == "KBP08-48":
                label = "Nakagawa et al. (2008) · Fig. 3, locality 48"
            elif identity == "LV28-43-5":
                label = "Biebow & Hütten (2002) · K0 and Sakhno et al. (2010)"
            elif identity == "LV29-108-5":
                label = "Lembke · LV29 II-97, K0"
            elif identity.startswith("LV29-"):
                label = "Sakhno et al. (2010) · KL and LV29 core log"
            elif identity == "EL1":
                label = "Lozhkin & Anderson (2020) · p. 15"
            elif identity == "Shchya-1":
                label = "Lozhkin et al. (2018) · Table 1"
            elif identity == "JUL":
                label = "Anderson et al. (2010) · Table 1"
            elif identity == "PRY":
                label = "Lozhkin, Anderson & Regel (2023) · Table 2 and Fig. 2D"
            elif source.startswith("Lozhkin et al. (2016)"):
                label = "Lozhkin et al. (2016) · " + {
                    "ALUT": "Fig. 2", "EK4": "EK4",
                    "GOLUBOY": "GOLUBOY", "ELGENNYA": "ELGENNYA", "SMOR": "SMOR",
                }[identity]
            elif identity == "Gulb-1":
                label = "Minyuk et al. (2025) · Fig. 7g"
            elif source.startswith("Ponomareva"):
                label = "Ponomareva et al. (2004) · " + ("Fig. 5" if identity.startswith("K") else "Table 2")
            else:
                label = "Minyuk et al. (2025) · Table 2"
        elif slug == "belbashani":
            label = ("Özsoy et al. (2025) · " + raw["Reference"].split(", ")[2]
                     if raw["Reference"].startswith("Özsoy et al. (2025)")
                     else "Özsoy et al. (2024) · Table 1")
        elif slug == "cape-tripiti":
            label = {
                "SAN15-39": "Wulf et al. (2020) · Table S1-1",
                "KL49": "Wulf et al. (2020) · Table 2",
            }.get(identity, f"Kutterolf et al. (2021) · Table 3, {raw['Site']}")
        elif slug == "kolumbo-1650" and identity == "U1592A":
            label = "Metcalfe et al. (2025) · Table S4"
        elif slug == "kolumbo-1650":
            label = f"Kutterolf et al. (2021) · Table 3, {raw['Site']}"
        elif slug == "salak-orange-tuff":
            label = "Harpel et al. (2019) · Fig. 5a"
        elif slug == "santa-maria-1902":
            label = {
                "W": "Williams & Self (1983) · inset",
                "X": "Michigan Tech · sm23",
                "J": "JICA · p. 2-248",
                "M": "Sánchez Núñez (2013)",
                "O": "Observatorio · Sapper (1904)",
                "B": "Berry et al. (2021) · table 2",
                "G": "Sapper (1905)",
                "C": "Cassel (1903)",
            }[identity[0]]
        elif slug == "sunset-crater-1085":
            label = {"N": f"USDA NRCS & NPS (2014) · unit {identity.removeprefix('NRCS-').removesuffix('C')}",
                     "D": "Hooten & Ort (2007) · App. D, p. 155",
                     "T": "Alfano et al. (2019) · SM3", "A": "Amos (1986) · via table 7.1",
                     "H": "Hooten & Ort (2007) · table 7.1", "S": "Pasdeloup et al. (2026) · Fig. 2"}[identity[0]]
        elif slug == "spurr-1992":
            if source.startswith("NOAA NCEI, COOP "):
                label = source.partition(", Remarks")[0]
            elif identity.startswith("CP92-G-"):
                label = "Gardner et al. (1998) · Fig. 5" + {"A": "b", "S": "c"}[identity[-1]]
            elif identity == "CP92-CP5":
                label = "Wallace (2003), App. A V · Pit 2a"
            else:
                label = "USGS OFR 01-370 · " + source.split(", ")[2]
                source += " Mapped NAD27, tabulated to 1″. See station position audit for uncertainty."
        elif slug == "oldoinyo-lengai-2007":
            # Keep position and section qualifications on the plate, with DOIs in sites.csv.
            label = re.sub(r", doi:[^ ,]+", "", source).replace("OL-GATE", "Engare Sero")
        elif slug in {"cordon-caulle-2011", "toya"}:
            row = keyed[identity]
            check_position(raw, row, "latitude", "longitude")
            source = row["reference"]
            if slug == "cordon-caulle-2011":
                label = "Pistolesi et al. (2015), ESM1"
                source += ". Position from metre-resolution WGS84 UTM entries, field accuracy unreported."
            elif identity.startswith("T") and identity[1:].isdigit() and int(identity[1:]) <= 46:
                label = "Machida et al. (1987), Table 1"
                source += (". Named district position, exact face uncertain." if identity == "T041" else
                           ". Original station coordinates printed to 0.1 arcminute.")
            else:
                label = source.split(" / ")[-1].split(", ")[0]
                precision = {"T054": "Shimokita drill-site register", "T055": "hole register to 0.01 arcminute",
                             "GH99-1246": "the GH99 station in the Rougier workbook, checked against Khim et al. to one arcminute",
                             "BT1": "the BT1 borehole register, quoted to 0.01 arcsecond",
                             "NGA-1": "the NGA-1 borehole register, quoted to 0.001 arcsecond",
                             "T058": "cruise map rounded to 0.0001 degree, navigation checks within 150 m",
                             "TH7": "field guide to one arcsecond, original datum unspecified"}
                source += ". Position from " + precision.get(identity, "GSJ GIS, field accuracy unreported") + "."
                label = {"NGA-1": "Oka et al. (2023), Fig. 14",
                         "GH99-1246": "Khim et al. (2012), Fig. 3"}.get(identity, label)
        elif slug == "aso-4":
            row = keyed[identity]
            check_position(raw, row, "latitude", "longitude")
            if int(row["accepted_csv_row"]) != number:
                raise ValueError(f"Fitting row differs from the Aso-4 field ledger: {identity}")
            source = row["primary_reference"]
            label = ASO_ATLAS_LABELS.get(source, "")
            if source.startswith("Hoshizumi et al. (2023)"):
                label = "Hoshizumi et al. (2023), GSJ fallout map"
        elif slug == "minoan":
            row = keyed[identity]
            check_position(raw, row, "latitude", "longitude")
            if int(row["accepted_csv_row"]) != number:
                raise ValueError(f"Fitting row differs from the Minoan field ledger: {identity}")
            source = row["primary_reference"]
            if identity.startswith("BS76-"):
                label = "Bond & Sparks (1976), Fig. 1b"
        elif slug == "ytt":
            row = keyed[identity]
            check_position(raw, row, "latitude", "longitude")
            source = source or row["source"]
        elif slug == "b-tm":
            source = source or keyed[identity]["source"]
        elif slug == "ilopango-tbj":
            source = source or keyed[identity]["reference"]
            if identity in {"SM1-P106", "SM1-P107", "SM1-P108", "SM1-P110", "SM1-P111",
                            "SM1-P112", "SM1-P113", "SM1-P114"}:
                # The Petapilla ledger retains the historical workbook position.
                event = raw["Site"].replace("SO173-", "SO173/3_").replace("M66-", "M66/3b_")
                if identity == "SM1-P106":
                    event += "-1"
                source += f" Position from PANGAEA gravity corer {event}."
                label = f"Pedrazzi et al. (2019) · PANGAEA {event}"
        elif slug == "pinatubo-1991-layer-c":
            row = keyed[identity]
            citation = row["source"]
            source = source or PINATUBO_SOURCES.get(citation, citation)
        elif slug == "sakurajima-satsuma":
            locator = keyed[identity]["source_cell_or_text"]
            family = identity.split("-")[0]
            citation = {"S2": "Nishihara et al. (2022)", "GSJ": "GSJ Open-File Report 737",
                        "M11": "Moriwaki et al. (2011)"}[family]
            if not locator.startswith(citation):
                source = source or f"{citation}, {locator}"
            else:
                source = source or locator
            if family == "GSJ":
                label = f'{citation}, site {identity.removeprefix("GSJ-")}'
        elif slug == "sakurajima-anei":
            if identity in pits:
                pit = pits[identity]
                check_position(raw, pit, "Lat", "Lon")
                if source != pit["Reference"] or raw["Thickness"] != pit["Thickness"]:
                    raise ValueError(f"An-ei depth or citation differs from soil survey: {identity}")
                return identity, source, "Kobayashi & Shinagawa (1964), Table 5"
            row = keyed[identity]
            check_position(raw, row, "Lat", "Lon")
            if int(row["accepted_csv_row"]) != number:
                raise ValueError(f"An-ei row differs from its field ledger: {identity}")
            if identity.startswith("T11-01-"):
                label = "Tsukui (2011), Appendix 1"
            group = identity.split("-")[0]
            if group in {"KURP", "KS64", "K68", "I16", "KAT", "IJI", "MAT", "SHI"}:
                source += ". " + row["location"]
                label = {"KURP": "Tsutsui et al. (2025), KURP", "KS64": "Kobayashi & Shinagawa (1964), Table 3",
                         "K68": "Kobayashi (1968), Table 1", "I16": "Ikuta et al. (2016), Figs. 1 & 3",
                         "KAT": "Katsume, village inquiry", "IJI": "Ijichi, Tarumizu transect",
                         "MAT": "Matsuyama official report", "SHI": "Shii, Miyakonojō account"}[group]
        return identity, source or "Row citation unavailable", label

    return ledger, get
