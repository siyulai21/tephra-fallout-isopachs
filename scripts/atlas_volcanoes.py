"""Explicit Atlas assignments. Never infer volcano identity from vent proximity."""

# When adding another eruption of a singleton, move both slugs into SERIES.
# Keep separate volcanic sources separate even when they are close together.
SERIES = {
    "Akutan": (
        "akutan-1600",
        "akutan-nateekin",
    ),
    "Atitlán caldera": (
        "atitlan-w",
        "los-chocoyos",
    ),
    "Cotopaxi": (
        "cotopaxi-layer-3",
        "cotopaxi-layer-5",
    ),
    "Deception Island": (
        "deception-island-1967",
        "deception-island-1969",
        "deception-island-1970",
    ),
    "Glacier Peak": (
        "glacier-peak-b",
        "glacier-peak-g",
    ),
    "Hudson": (
        "hudson-1991",
        "hudson-h1",
        "hudson-h2",
        "hudson-ho",
    ),
    "Makushin": (
        "makushin-driftwood",
        "makushin-valley",
    ),
    "Mocho–Choshuenco": (
        "mocho-enco",
        "mocho-hua-hum",
        "mocho-huilo",
        "mocho-neltume",
        "mocho-pirehueico",
    ),
    "Montagne Pelée": (
        "pelee-p1",
        "pelee-p2",
        "pelee-p5",
    ),
    "Monte Burney": (
        "monte-burney-mb1",
        "monte-burney-mb2",
    ),
    "Mount Fuji": (
        "fuji-1707",
        "fuji-aramaki",
        "fuji-enryaku",
        "fuji-s19",
        "fuji-futatsuzuka",
        "fuji-ginmeisui",
        "fuji-nishifutatsuzuka",
        "fuji-omuro",
        "fuji-s13",
        "fuji-s17",
        "fuji-su-1",
        "fuji-su-6",
        "fuji-su-7",
    ),
    "Nisyros": (
        "nisyros-lower-pumice",
        "nisyros-upper-pumice",
    ),
    "Rungwe": (
        "rungwe-pumice",
        "isongole-pumice",
    ),
    "Sakurajima": (
        "sakurajima-anei",
        "sakurajima-bunmei",
        "sakurajima-p11",
        "sakurajima-p12",
        "sakurajima-p13",
        "sakurajima-p15",
        "sakurajima-p17",
        "sakurajima-p7",
        "sakurajima-satsuma",
        "sakurajima-take",
        "sakurajima-tenpyo-hoji",
    ),
    "Santorini": (
        "cape-thera",
        "cape-tripiti",
        "lower-pumice-2",
        "middle-pumice",
        "minoan",
        "upper-scoriae-1",
        "upper-scoriae-2",
        "vourvoulos",
    ),
    "Somma–Vesuvius": (
        "vesuvius-1631",
        "vesuvius-pollena-472",
    ),
    "Taranaki Maunga": (
        "taranaki-paetahi-a",
        "taranaki-paetahi-c",
    ),
    "Taupō": (
        "taupo-232",
        "taupo-oruanui",
    ),
}

SINGLETONS = (
    "aguilera-a1",
    "aira-osumi",
    "al-madinah-1256",
    "aniakchak-1931-t1",
    "askja-1875",
    "aso-4",
    "b-tm",
    "belbashani",
    "bishop-tuff",
    "calbuco-2015",
    "campanian-ignimbrite",
    "cerro-blanco",
    "cerro-negro-1995",
    "corbetti-wkyp",
    "cordon-caulle-2011",
    "el-chichon-1982",
    "etna-122-bce",
    "hunga-2022",
    "ilopango-tbj",
    "katla-1918",
    "kelud-2014",
    "kikai-akahoya",
    "kilauea-1924",
    "kolumbo-1650",
    "kurile-lake-ko",
    "kusatsu-shirane-2018",
    "laacher-see",
    "maca-mac1",
    "mazama",
    "mentolat-men1",
    "michinmahuida-lepue",
    "milos-firiplaka",
    "misti-sacarosa",
    "mount-st-helens-1980",
    "novarupta-1912",
    "okmok-ii",
    "oldoinyo-lengai-2007",
    "pinatubo-1991-layer-c",
    "raluan-scoria",
    "reclus-r1",
    "reventador-2002",
    "salak-orange-tuff",
    "santa-maria-1902",
    "shikotsu-1",
    "sii-aks-1700",
    "soufriere-st-vincent-2021",
    "spurr-1992",
    "sunset-crater-1085",
    "tajogaite-2021",
    "tambora",
    "toya",
    "veidivotn-1477",
    "whakamaru-rangitawa",
    "ytt",
    "zavaritskii-1831",
)


def volcano_assignments(positions):
    """Require an explicit decision for each new eruption before publication."""
    assignments = {}
    for name, slugs in [(None, SINGLETONS), *SERIES.items()]:
        if name is not None and len(slugs) < 2:
            raise ValueError(f"Expected multiple eruptions for {name}")
        for slug in slugs:
            if slug in assignments:
                raise ValueError(f"Duplicate Atlas assignment for {slug}")
            assignments[slug] = name

    difference = assignments.keys() ^ positions.keys()
    if difference:
        raise ValueError(f"Update scripts/atlas_volcanoes.py for {sorted(difference)}. "
                         "Check the source volcano before declaring a singleton.")

    vents = {}
    for slug, coordinates in positions.items():
        name = assignments[slug]
        vent = tuple(coordinates)
        other = vents.setdefault(vent, slug)
        if other != slug and (not name or name != assignments[other]):
            raise ValueError(f"Overlapping Atlas markers for {other} and {slug}. "
                             "Review their volcano assignments without moving the vents.")
    return assignments
