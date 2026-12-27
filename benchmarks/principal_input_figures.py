"""Render or verify the multiscale evidence figures for registered principal inputs."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.font_manager import get_font_names
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
from PIL import Image

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.visualization.relief import (
    ATLAS_CASE, COPERNICUS, COPERNICUS_CREDIT, DOI, LA_PALMA, SOURCE, ST_VINCENT, atlas_terrain, relief_provenance, verify_assets,
)
from src.empirical_isopach.visualization.style import OBSERVATION_MARKERS, case_subtitle, case_summary
from src.empirical_isopach.visualization.shorelines import IGN_CREDIT, VINCENT_CREDIT, WATER_CREDIT
from benchmarks.principal_input_geography import (
    PLACES, SURVEY_RELIEF, base, graticule, locator, places, shoreline_provenance, survey_tiles,
)
from benchmarks.principal_input_sources import provenance_reader

ROOT = Path(__file__).resolve().parents[1]
PANEL_ROWS = 24
INK, MUTED, ACCENT = "#192e39", "#4d6570", "#912c55"
CMAP = "viridis_r"
REGION_COLOR = "#155963"
BOX_COLORS = ("#854315", "#72488c", "#126067", "#8b3650", "#385790", "#52611c")
CITATION_FONTS = ["DejaVu Sans"]
if "Noto Sans CJK JP" in get_font_names():
    CITATION_FONTS.append("Noto Sans CJK JP")
elif "Hiragino Sans W3" in get_font_names():
    CITATION_FONTS.append("Hiragino Sans W3")
# These frames separate the near-vent clusters from their surrounding survey.
# Recheck the hierarchy if an audit moves points or changes the panel partition.
NEAR_VENT = {
    "upper-scoriae-1": ("Santorini caldera and quarry sections", (-7., -8., 5., 4.)),
    "cerro-blanco": ("Caldera and southern sections", (-18., -35., 22., 27.)),
    "lower-pumice-2": ("Thera caldera rim and Akrotiri", (-6., -8., 6., 9.)),
    "santa-maria-1902": ("Santa María and the north flank", (-4., -1., 5.5, 7.8)),
    "kelud-2014": ("Kelud and the flank sections", (-11.02, -11., 9., 11.61)),
    "sii-aks-1700": ("Western pit traverses", (-1.04, -.16, -.49, .98)),
    "cerro-negro-1995": ("Cerro Negro and western flank", (-3.15, -2.15, .78, 1.46)),
    "kilauea-1924": ("Kīlauea summit and southwest rift", (-3.5, -3.9, 3.95, 3.0)),
    "corbetti-wkyp": ("Corbetti and the Shashemene transects", (-7., -11., 36., 18.)),
    "spurr-1992": ("Crater Peak and the glacier stations", (-2.65, -6., 17.8, 6.1)),
    "oldoinyo-lengai-2007": ("Southeastern transects", (-.10, -6.12, 5.52, -2.04)),
    "calbuco-2015": ("Calbuco and the lake transects", (-8., -9., 35., 37.)),
    "tajogaite-2021": ("Cumbre Vieja and the western and eastern flanks", (-6.8, -7.55, 9.95, 2.06)),
    "askja-1875": ("Öskjuvatn and the eastern caldera rim", (-5., -6., 8., 5.)),
    "el-chichon-1982": ("El Chichón and the northern flank", (-17., -12., 7., 26.)),
    "mocho-neltume": ("Neltume and the northern flank", (-16., -10., 15., 24.)),
    "mocho-pirehueico": ("Huilo-Huilo reserve and the eastern flank", (-2., -12.5, 24., 5.)),
    "mocho-huilo": ("Mocho-Choshuenco and the eastern flank", (-10.5, -12.7, 25., 3.1)),
    "mocho-enco": ("Puerto Fuy and the upper Río Fuy", (4., 5.5, 13.5, 10.)),
    "hudson-1991": ("Hudson and the upper Ibáñez valley", (-2., -39., 46., 3.)),
    "mount-st-helens-1980": ("Mount St. Helens and the Cascades", (-31., -26., 60., 49.)),
    "taupo-232": ("Eastern shore of Lake Taupō", (-7.5, -17.5, 11.65, 4.)),
    "kikai-akahoya": ("Kikai caldera and the northern rim islands", (-6., -5., 16., 6.)),
    "vesuvius-1631": ("Somma–Vesuvius and the Campanian Plain", (-6., -11., 26., 19.)),
    "vesuvius-pollena-472": ("Vesuvius and the Campanian Plain", (-7.5, -5.5, 24., 20.)),
    "fuji-1707": ("Hōei craters and the eastern flank", (-4., -6., 13.4, 10.)),
    "toya": ("Tōya caldera and southern Hokkaido", (-94., -110., 105., 82.)),
    "cordon-caulle-2011": ("Cordón Caulle and the Andean passes", (-13., -34., 81., 21.)),
    "aira-osumi": ("Kagoshima Bay and the Ōsumi Peninsula", (-49., -56., 84., 74.)),
    "shikotsu-1": ("Lake Shikotsu and the Ishikari Lowland", (-26., -53., 107., 75.)),
    "laacher-see": ("East Eifel and Middle Rhine", (-62., -44., 85., 62.)),
    "campanian-ignimbrite": ("Campi Flegrei and the Campanian Plain", (-29., -36., 93., 53.)),
    "sakurajima-bunmei": ("Sakurajima and the eastern bay", (-14., -17., 23., 23.)),
    "sakurajima-anei": ("Sakurajima and eastern Kyushu", (-16., -25., 62., 35.)),
    "mazama": ("Crater Lake area", (-27., -202., 186., 125.)),
    "minoan": ("Santorini and Therasia field sections", (-12., -12., 13., 12.)),
    "b-tm": ("Changbaishan–Tianchi area", (-47., -21., 71., 62.)),
    "ilopango-tbj": ("Lake Ilopango area", (-109., -48., 99., 80.)),
    "novarupta-1912": ("Katmai, Shelikof Strait and Kodiak", (-107., -105., 199., 86.)),
    "pinatubo-1991-layer-c": ("Mount Pinatubo area", (-42., -48., 60., 45.)),
}
# Give the nearby offshore and inland plates their own index when their numbers
# crowd the vent on the overview.
CONTEXT_INDEX = {
    "santa-maria-1902": ("Quetzaltenango and the plantations", (-33., -18., 11., 35.)),
    "kelud-2014": ("Kediri to Surabaya", (-54., -25., 56., 83.)),
    "spurr-1992": ("Mount Spurr and the Alaska Range", (-14., -14., 51., 90.)),
    "oldoinyo-lengai-2007": ("Oldoinyo Lengai and the lower flanks", (-5.5, -6.4, 8.2, 3.)),
    "campanian-ignimbrite": ("Southern Italy and adjacent seas", (-96., -270., 150., 53.)),
    "minoan": ("Santorini and nearby Aegean cores", (-116., -33., 64.5, 54.)),
}
# Field transects tens of metres apart cannot be indexed individually on
# the same overview as sites in another drainage more than 100 km away.
CATCHMENTS = {
    "hunga-2022": [
        ("A", "Tongatapu, nearby islands and ʻEua", (-2., -96., 53., -47.)),
        ("B", "Southern Haʻapai", (54., 5., 84., 65.)),
    ],
    "hudson-1991": [
        ("B", "Northern lake transects", (67.35, -38.8, 68.25, -37.1)),
        ("C", "Chile Chico lake transects", (85.95, -70.5, 87.65, -68.45)),
    ]
}
STYLES = {
    "Measured": (OBSERVATION_MARKERS["point"], ""),
    "Lower limit": (OBSERVATION_MARKERS["lower_limit"], "≥"),
    "Upper limit": (OBSERVATION_MARKERS["upper_limit"], "≤"),
    "Range": (OBSERVATION_MARKERS["interval"], ""),
}
TABLE_COLUMNS = (
    "panel", "map_key", "input_row", "evidence_id", "site", "longitude", "latitude",
    "reported_kind", "reported_value_cm", "range_upper_cm", "fit_event", "source",
)


@dataclass(frozen=True)
class Panel:
    bounds: tuple[float, float, float, float]
    indices: np.ndarray


@dataclass(frozen=True)
class IndexBox:
    label: str
    bounds: tuple[float, float, float, float]
    color: str = ACCENT


def align_detail_panels(slug, xy, panels):
    """Separate rows that span a regional frame while retaining existing plate numbers."""
    if slug == "minoan":
        # Keep the regional core plates and the four caldera plates separate.
        # Evans's south-coast section falls within plate 14. Splitting the
        # entire survey by count now cuts across both index frames.
        frames = [
            (-142.779, -220.801, 64.334, -36.713),
            (-29.794, -19.427, -9.357, -12.614),
            (13.147, -30.599, 17.152, -26.595),
            (44.408, -26.783, 64.334, -6.033),
            (-87.888, 12.0, -3.735, 47.947),
            (20.372, 12.0, 59.297, 37.531),
            (-42.515, 279.675, -21.766, 300.425),
            (64.334, -187.926, 177.085, -23.289),
            (64.334, -23.289, 177.085, 351.516),
            (177.085, -378.025, 562.072, 40.567),
            (177.085, 40.567, 406.657, 277.436),
            (404.204, 528.082, 980.599, 816.392),
            (-21.035, -9.592, -17.031, -5.588),
            (-3.657, -6.534, 2.668, -3.11),
            (20.102, -6.687, 21.921, -4.744),
            (2.861, -7.803, 6.826, -3.099),
            (-111.225, -3.091, -34.519, 12.0),
            (-5.88, 0.284, -1.665, 8.148),
            (13.0, -3.091, 54.982, 12.0),
            (0.208, -3.083, 5.542, 8.645),
        ]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "cerro-blanco":
        # Isolate the two adjacent measured logs at 155 km from the valley transect.
        frames = [(-6., 2., 14., 22.), (-10., -30., 9., .5),
                  (24., -52., 113., 66.), (149., -28., 156., -21.),
                  (157., -19., 181., 7.), (180., 85., 240., 146.),
                  (268., -131., 374., -57.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "lower-pumice-2":
        # Resolve the quarry cluster separately from Akrotiri and the offshore piston core.
        frames = [(-3.2, 4.9, 1., 7.8), (1.9, -2.5, 4.9, 2.1),
                  (-4., -7., 4., -2.7), (162., -184., 184., -166.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "okmok-ii":
        # Keep the two closely spaced southeastern stations and the two
        # Kettle Cape marks legible without moving them off their survey positions.
        frames = [(-20., -8., 4.7, 15.9), (-17., -24., 4.7, -9.),
                  (5.2, -10., 16.4, -1.5), (9., -1., 23., 10.5),
                  (18., -17., 32., -4.), (33., -17., 51., 1.5)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == ST_VINCENT:
        # Keep the isolated inland station on the same plate as its coastal neighbours.
        south = np.flatnonzero((xy[:, 0] > 0) & (xy[:, 1] < -6.6))
        panels = [panel for panel in panels if not np.isin(panel.indices, south).any()]
        return panels + [Panel(tuple(padded_bounds(xy[south], .15)), south)], []
    if slug == "reventador-2002":
        # Show the crater and the valley around the isolated S2 station.
        frame = (-5., -13.5, 14., 4.)
        return [Panel(frame, p.indices) if len(p.indices) == 1 and contains_bounds(frame, p.bounds)
                else p for p in panels], []
    if slug == "cerro-negro-1995":
        # Give the north and south margins context, then separate the short
        # transects immediately west of the cone from the WSW section.
        frames = [(-2.1, 5.1, 4.1, 11.1), (-19., -1.2, -13., 4.7),
                  (-12.8, -2.0, -7.78, 2.6), (-7.72, -2.10, -3.13, 2.65),
                  (-21.89, -10.72, -15.3, -5.33), (-19., -5.32, -11.65, -1.30),
                  (-11.63, -5.85, -7.78, -2.16), (-7.72, -5.60, -2.83, -2.18),
                  (-3.04, -.275, -1.37, 1.31), (-1.35, -.25, .40, 1.31),
                  (-3.12, -1.93, -2.65, -.97), (-2.64, -1.84, -1.82, -.30),
                  (-1.79, -1.31, -1.09, -.30), (-1.08, -.96, -.64, -.31),
                  (-1.77, -2.10, -.70, -1.32), (-.60, -1.62, .62, -.30)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "santa-maria-1902":
        # Regional observatory returns, the Xelajú caps, estates, then the inset.
        frames = [(-1360., 158., -413., 650.), (-289., 100., -208., 191.),
                  (-209., 200., 186., 613.), (-116., 117., -22., 198.),
                  (-202., 48., -126., 134.), (-89., 9., -57., 48.),
                  (-75., 67.1, -71.95, 70.75), (-71.62, 69.8, -70.05, 70.86),
                  (12., -65., 99., 60.), (-52., -64., -19., -16.),
                  (-32., 16., -11., 33.), (-25., -9., -10., 7.),
                  (-10., -9., -4., 2.), (-4., -17., 2., -11.),
                  (-4., -9., 4., -2.), (-10., 8., 8., 15.),
                  (-2.7, 4.35, -.37, 6.6), (-.35, 4.6, 2.6, 7.4),
                  (2.62, 2.4, 5., 5.5), (-2.15, 2.42, -0.72, 4.05),
                  (-.7, 2.45, 1.72, 4.45), (-3.68, .95, -1.21, 2.4),
                  (-1.17, -.58, .77, 1.85)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "kelud-2014":
        # Separate the crowded pairs within the UGM survey. The four
        # eyewitness points span two receiving regions west of the field grid.
        frames = [(-233., 34.8, -227.5, 37.4), (-217., -1., -209., 22.),
                  (-219., -9.49, -218.54, -9.26), (-165., 5., -147., 39.),
                  (-15., 42., 54., 79.), (-47., 25., -22., 40.),
                  (-20.45, 16., 7., 41.), (-50., 2., -21., 24.),
                  (-17., 11.7, 2., 15.9), (-19., 4., -11.05, 11.5),
                  (-38., -10., -27., 1.9), (-24., -5., -11.05, 3.9),
                  (-26., -14., -11.05, -5.3), (-26., -22., -15., -14.1),
                  (16., 6., 23., 11.), (5., 8.7, 8.5, 11.4), (-10.7, 4.9, 1.3, 11.4),
                  (4.23, 5.75, 4.95, 6.43), (6.47, 6.07, 6.94, 6.57),
                  (1.56, 2.32, 7.5, 4.5), (-10.4, -.71, -7., 4.4),
                  (-6.98, 2., -6.07, 3.12), (-6.99, .92, -6.23, 1.46), (-4.52, -.78, .59, 1.15),
                  (-10.4, -4.94, -4.95, -1.1), (-4.51, -2.1, -.56, -.94),
                  (-11., -10.5, -.15, -7.1), (3.5, -6.8, 8.8, -1.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "sii-aks-1700":
        # Split the west-margin pits down to their metre-scale cluster.
        # Keep the near-cone minima separate from the NE lake traverse.
        frames = [(-.45, 1.19, .32, 1.94), (1.42, 1.20, 2.29, 1.88),
                  (-.88, .48, -.50, .94), (-.48, .22, -.07, .77),
                  (-.067, .25, .43, 1.12), (.47, .72, .98, 1.17),
                  (.94, .48, 1.39, 1.18), (1.2, .17, 1.74, .50),
                  (-.81, .370, -.63, .47), (-.885, .278, -.787, .368),
                  (-.96, .005, -.70, .274), (-1., -.14, -.76, -.004),
                  (-.75, -.47, -.37, -.11), (-.30, -.57, .161, -.08),
                  (.17, -.23, .43, .08), (.45, .14, .82, .472),
                  (.34, -.56, .72, -.24), (.73, -1.01, 1.32, -.49),
                  (.015, -.802, .36, -.587), (.24, -1.04, .54, -.804)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "kilauea-1924":
        # Separate the densely sampled southern rim from the two road localities
        # and keep the closely spaced summit profiles legible on the index.
        frames = [(-1.55, 1.54, -.53, 2.60), (-.40, 1.01, 1.90, 2.57),
                  (-1.96, .414, -.69, .99), (-.64, .08, .76, 1.0),
                  (.79, -.35, 1.79, .98), (1.81, -.27, 2.36, .99),
                  (2.47, .25, 3.31, .96), (-1.70, -.25, -.72, .39),
                  (-1.72, -1.126, -.73, -.28), (-.68, -.765, -.026, -.30),
                  (-.023, -.737, .73, -.15), (-.70, -1.145, -.205, -.766),
                  (-.204, -1.15, .301, -.738), (.305, -1.16, 1.11, -.74),
                  (1.115, -1.23, 2.23, -.43), (-2.63, -2.13, -1.006, -.96),
                  (-.995, -2.10, -.36, -1.14), (-.35, -1.76, .71, -1.17),
                  (-2.27, -3.38, -.356, -2.14), (-.35, -3.28, .89, -1.80),
                  (-8.65, -7.81, -5.91, -5.31), (-17.65, -16.84, -15.14, -14.55)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "al-madinah-1256":
        # Separate the two clusters of overprinted readings along the fissure.
        # Keep the three northern conference stations on one plate.
        frames = [(-3.5, -.73, -.80, 2.66), (-4.20, -3.27, -.61, -.76),
                  (-.71, .65, 3.35, 2.55), (-.67, -.54, .72, .634),
                  (-.56, -1.50, .79, -.56), (.80, -1.51, 2.03, .626),
                  (2.05, -.91, 3.37, .62), (2.05, -3.58, 3.37, -.94),
                  (-.60, -3.59, 2.02, -1.53), (3.42, -2.64, 5.74, 1.29)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "corbetti-wkyp":
        # Isolate the two Central Corbetti Road sections, 53 m apart.
        # Give each lake or wetland a local frame at its published position.
        frames = [(-5., 4., 15.85, 16.3), (1.78, 2.95, 2.32, 3.35),
                  (-1.3, -6.6, 8., 2.85), (16., -9., 27.5, 5.8), (27.8, -1.7, 34.5, 6.4),
                  (-35., -18., -25., -10.), (-95., -152., -81., -139.),
                  (161., -41., 172., -29.), (64., 172., 74., 181.),
                  (110., 75., 119., 83.), (141., -30., 151., -21.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "spurr-1992":
        # Separate the two Straight Creek stations about 54 m apart. Keep the
        # named Manley report in its own frame at community scale.
        frames = [(-2., -5., 8.65, 4.), (8.66, 2.5, 9.34, 3.2), (8.66, 3.3, 10., 5.5),
                  (10.1, -3.7, 17., 5.7), (19., -9., 41., 4.5), (-10., 6.5, 46., 85.),
                  (57., -48., 181., 86.), (188., 53., 342., 127.), (67., 409., 85., 426.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "oldoinyo-lengai-2007":
        # Separate the western and summit sections, keep the southeastern
        # traverses together and show the surroundings of the village proxy.
        frames = [(-6.1, 13.5, -1.5, 17.6), (-.7, 3.9, 1.7, 5.9),
                  (-4.58, .90, -3., 2.68), (-2.94, 1.09, -2.17, 1.96),
                  (-5.22, -2.7, -2.8, .43), (-1.96, -1.62, 2.94, 1.88),
                  (-2.62, -4.16, -.25, -1.86), (.10, -4.16, .73, -3.36),
                  (.735, -4.29, 1.41, -3.71), (1.425, -4.7, 2.797, -3.55),
                  (2.825, -4.49, 3.89, -3.54), (2.35, -3.36, 4.16, -2.19),
                  (2.95, -5.82, 5.27, -4.51), (5.74, -5.49, 7.84, -3.88)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "novarupta-1912":
        # Separate the vent logs and tight Kodiak soil clusters from remote Gulf stations.
        frames = [(-98., 39., -77., 57.), (-47., 6., -11.5, 39.), (-11., -12., 16., 15.),
                  (11., -32., 43., -12.8), (47., -13., 77., 9.), (45., -43., 87., -14.),
                  (82., -12., 122., 31.), (123., -20., 190., 34.), (89., -42., 122., -24.),
                  (55., -95., 127., -45.), (145., -63., 173., -38.), (154., -92., 178., -64.),
                  (51., 157., 83., 178.), (47., 80., 118., 145.), (180., 120., 210., 145.),
                  (558., 240., 613., 284.), (57., -296., 137., -212.), (383., -51., 426., -9.)]
        # The Shuyak marshes lie north of the original Afognak frame.
        shuyak = (148.8, 34.2, 153.6, 39.1)
        if ((xy >= shuyak[:2]) & (xy <= shuyak[2:])).all(axis=1).any():
            frames.append(shuyak)
        # Naknek, Coville and Hammersly lie north of the vent-area profiles.
        northern = (-74., 42., 11., 79.)
        if ((xy >= northern[:2]) & (xy <= northern[2:])).all(axis=1).any():
            frames.append(northern)
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "hunga-2022":
        # Retain full island outlines around the close pairs. A single Haʻapai
        # panel would put several labels over the same fraction of a kilometre.
        frames = [(-86., -17., -81., -12.), (1., -74., 17.5, -54.),
                  (17.6, -74.4, 36.1, -61.2), (19.8, -81., 31., -74.8),
                  (37.9, -53.3, 40.7, -50.5), (36., -60.7, 38.8, -57.9),
                  (41., -93.6, 49., -83.6), (62.7, 7.8, 67.2, 12.3),
                  (58.5, 27., 64.5, 34.), (77., 29., 79.7, 31.5), (63.5, 57.7, 66.7, 61.)]
        return [Panel(b, np.flatnonzero(((xy >= b[:2]) & (xy <= b[2:])).all(axis=1)))
                for b in frames], []
    if slug == "toya":
        # The four Towada road cuts are only a few kilometres apart on a regional plate.
        towada = ((xy >= (5., -240.)) & (xy <= (14., -227.))).all(axis=1)
        retained = []
        for panel in panels:
            indices = panel.indices[~towada[panel.indices]]
            if len(indices):
                retained.append(Panel(tuple(padded_bounds(xy[indices], .115)), indices)
                                if len(indices) < len(panel.indices) else panel)
        if towada.any():
            indices = np.flatnonzero(towada)
            retained.append(Panel(tuple(padded_bounds(xy[indices], .18)), indices))
        panels = retained
    if slug in CATCHMENTS:
        for _, _, bounds in CATCHMENTS[slug]:
            # Regroup the catchment's land sections and cores before partitioning.
            inside = ((xy >= bounds[:2]) & (xy <= bounds[2:])).all(axis=1)
            kept = []
            for panel in panels:
                indices = panel.indices[~inside[panel.indices]]
                if len(indices):
                    kept.append(Panel(panel.bounds, indices))
            local = np.flatnonzero(inside)
            for panel in detail_panels(xy[local], np.asarray(bounds)):
                kept.append(Panel(panel.bounds, local[panel.indices]))
            panels = kept
    if slug not in NEAR_VENT:
        return panels, []
    _, frame = NEAR_VENT[slug]
    revised = list(panels)
    splits = []

    def framed(indices, limit):
        bounds = padded_bounds(xy[indices], .115)
        if len(indices) == 1 and slug in {"toya", "taupo-232", "mocho-huilo"}:
            # A single historical station needs its coastal surroundings on the plate.
            bounds = np.tile(xy[indices[0]], 2) + np.array([-5., -5., 5., 5.])
        bounds[:2] = np.maximum(bounds[:2], limit[:2])
        bounds[2:] = np.minimum(bounds[2:], limit[2:])
        return Panel(tuple(map(float, bounds)), indices)

    for i, panel in enumerate(panels):
        points = xy[panel.indices]
        inside = ((points >= frame[:2]) & (points <= frame[2:])).all(axis=1)
        if not inside.any() or inside.all():
            continue
        # Cut off south, north, west and east in turn. Once assigned,
        # a point outside two edges belongs to the first exterior piece.
        remaining = np.ones(len(points), dtype=bool)
        limits = np.array(panel.bounds)
        exterior = []
        for axis, upper in ((1, False), (1, True), (0, False), (0, True)):
            edge = frame[axis + 2] if upper else frame[axis]
            beyond = points[:, axis] > edge if upper else points[:, axis] < edge
            selected = remaining & beyond
            if selected.any():
                outer = limits.copy()
                outer[axis if upper else axis + 2] = edge
                exterior.append(framed(panel.indices[selected], outer))
            remaining &= ~beyond
            if upper:
                limits[axis + 2] = min(limits[axis + 2], edge)
            else:
                limits[axis] = max(limits[axis], edge)
        revised[i] = exterior[0]
        revised.extend(exterior[1:])
        revised.append(framed(panel.indices[inside], limits))
        splits.append({"original_detail": i + 1, "regional_detail": len(revised)})
    return revised, splits


def contains_bounds(outer, inner):
    lower, upper = np.reshape(inner, (2, 2))
    return (lower >= outer[:2]).all() and (upper <= outer[2:]).all()


def separate_near_vent_frames(xy, panels, frame):
    """Leave visible gaps between close-up boxes while retaining every assigned site."""
    gap = .01 * min(frame[2] - frame[0], frame[3] - frame[1])
    for i, panel in enumerate(panels):
        if not contains_bounds(frame, panel.bounds):
            continue
        low, high = np.reshape(panel.bounds, (2, 2))
        points = xy[panel.indices]
        low = np.minimum(low + gap, (low + points.min(axis=0)) / 2)
        high = np.maximum(high - gap, (high + points.max(axis=0)) / 2)
        panels[i] = Panel(tuple(np.r_[low, high]), panel.indices)


def index_view(xy, panels, title, bounds, *, label, filename):
    """Place every visible observation in one of the regional map's child boxes."""
    children = [i for i, panel in enumerate(panels, 1) if contains_bounds(bounds, panel.bounds)]
    if not children:
        raise ValueError(f"No detail bounds fit inside the index for {title}.")
    visible = ((xy >= bounds[:2]) & (xy <= bounds[2:])).all(axis=1)
    covered = np.concatenate([panels[i-1].indices for i in children])
    if not np.array_equal(np.sort(covered), np.flatnonzero(visible)):
        raise ValueError(f"Review the index frame for {title} against the new panel layout.")
    return {"label": label, "title": title, "file": filename, "bounds_km": list(bounds),
            "detail_numbers": children, "observations": int(visible.sum())}


def regional_view(slug, xy, panels):
    if slug not in NEAR_VENT:
        return None
    title, bounds = NEAR_VENT[slug]
    if slug not in CONTEXT_INDEX:
        return index_view(xy, panels, title, bounds, label="A", filename="near-vent.png")
    # Leave a margin around the labeled Campanian Plain boxes on their index.
    if slug == "campanian-ignimbrite":
        bounds = (-26., -33., 90., 48.)
    context = index_view(xy, panels, *CONTEXT_INDEX[slug], label="A", filename="regional-index.png")
    if not contains_bounds(context["bounds_km"], bounds):
        raise ValueError(f"The near-vent index must fit inside the regional index for {slug}.")
    context["near_vent"] = index_view(xy, panels, title, bounds, label="B", filename="near-vent.png")
    return context


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audited_rows(record):
    data, meta = audited_data(record["path"])
    if any(e.get("phase_baseline") for e in record.get("previous_inputs", [])):
        from benchmarks.principal_input_sources import phase_provenance
        ledger, provenance = phase_provenance(ROOT / "data" / record["phases_file"])
    else:
        ledger, provenance = provenance_reader(record["slug"])
    with record["path"].open(newline="", encoding="utf-8-sig") as stream:
        raw = dict(enumerate(csv.DictReader(stream), 2))
    order = np.argsort(data.row_ids)
    source = data.reported_bounds()
    rows = []
    for i in order:
        number = int(data.row_ids[i])
        row = raw[number]
        if source.interval[i]:
            kind, value, upper = "Range", row["Lower_cm"], row["Upper_cm"]
        elif source.censored[i]:
            kind = "Lower limit" if source.lower_censored[i] else "Upper limit"
            value = row["Reported_lower_limit_cm"] if data.reported_minimum[i] else row["Limit_cm"]
            upper = ""
        else:
            kind, value, upper = "Measured", row["Thickness"], ""
        event = "Point" if not data.censored[i] else kind
        identity, source_reference, source_label = provenance(row, number)
        rows.append(dict(input_row=number, evidence_id=identity,
                         site=row.get("Site", ""), longitude=row["Lon"], latitude=row["Lat"],
                         reported_kind=kind, reported_value_cm=value, range_upper_cm=upper,
                         fit_event=event, source=source_reference, source_label=source_label))
    return data.xy[order], rows, meta, ledger


def padded_bounds(points, fraction):
    low, high = points.min(0), points.max(0)
    length = max((high - low).max(), .01)
    margin = length * fraction + np.maximum(0, length * .18 - (high - low)) / 2
    return np.r_[low - margin, high + margin]


def detail_panels(xy, overview, *, split_narrow=False):
    """Split at coordinate gaps and keep identical site positions on the same plate."""
    def partition(indices, clip, first=False):
        points = xy[indices]
        splits = []
        span = np.ptp(points, axis=0)
        length = max(span.max(), .01)
        for axis in range(2):
            order = np.argsort(points[:, axis], kind="stable")
            values = points[order, axis]
            for offset in np.flatnonzero(np.diff(values) > 0) + 1:
                balance = min(offset, len(order) - offset) / len(order)
                gap = (values[offset] - values[offset - 1]) / length
                score = gap * (.25 + balance) + .14 * balance
                if balance >= .27 or gap >= .38:
                    middle = (values[offset] + values[offset - 1]) / 2
                    splits.append((score, gap, axis, middle, order, offset))
        if splits:
            _, gap, axis, middle, order, offset = max(splits, key=lambda item: item[0])
            narrow = split_narrow and len(indices) >= 7 and span.min() * 4 < span.max()
            if first or len(indices) > PANEL_ROWS or (len(indices) >= 13 and gap >= .41) or narrow:
                ordered = indices[order]
                left, right = clip.copy(), clip.copy()
                left[axis + 2], right[axis] = middle, middle
                return partition(ordered[:offset], left) + partition(ordered[offset:], right)
        padded = padded_bounds(points, .115)
        if np.ptp(points, axis=0).max() == 0:
            # A solitary point still needs enough geographic context to locate it.
            radius = .008 * (overview[2:] - overview[:2]).max()
            padded = np.r_[points[0] - radius, points[0] + radius]
        bounds = np.r_[np.maximum(padded[:2], clip[:2]), np.minimum(padded[2:], clip[2:])]
        return [Panel(tuple(map(float, bounds)), np.sort(indices))]

    return partition(np.arange(len(xy)), overview, first=True)


def panel_keys(panel, xy, rows):
    """Give coincident rows one marker and keep every row in the adjacent key."""
    _, groups = np.unique(xy[panel.indices], axis=0, return_inverse=True)
    keys = {}
    for i, group in zip(panel.indices, groups, strict=True):
        keys.setdefault(int(group), rows[i]["input_row"])
        yield i, keys[int(group)]


def readable_ticks(ax):
    """Fit distance labels to the actual map, including long, narrow traverses."""
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    gap = renderer.points_to_pixels(4)
    counts = []
    for dim, axis in enumerate((ax.xaxis, ax.yaxis)):
        for bins in range(6, 0, -1):
            axis.set_major_locator(MaxNLocator(bins))
            extents = [t.get_window_extent(renderer).get_points()[:, dim]
                       for t in axis.get_majorticklabels()]
            if all(b[0] - a[1] >= gap for a, b in zip(extents, extents[1:])):
                break
        counts.append(bins)
    return tuple(counts)


def axis_map(ax, bounds, vent, *, detail):
    base(ax, bounds, vent)
    ax.set(xlabel="Easting from vent (km)", ylabel="Northing from vent (km)")
    ax.tick_params(labelsize=8, colors=MUTED, length=3)
    readable_ticks(ax)
    if detail:
        graticule(ax, bounds, vent)
    else:
        ax.grid(color="#c8d8db", alpha=.65, linewidth=.55)

def draw_points(ax, xy, rows, norm, *, overview, regional_colors=None):
    points, first, groups = np.unique(xy, axis=0, return_index=True, return_inverse=True)
    shared = np.bincount(groups)[groups] > 1
    size = 31 if regional_colors else 21 if overview else 44
    edges = np.array([regional_colors[r["panel"]] if regional_colors else INK for r in rows])
    for kind, (marker, _) in STYLES.items():
        mask = np.array([r["reported_kind"] == kind for r in rows]) & ~shared
        if mask.any():
            values = [float(rows[i]["reported_value_cm"]) for i in np.flatnonzero(mask)]
            ax.scatter(*xy[mask].T, c=values, norm=norm, cmap=CMAP, marker=marker,
                       s=size, edgecolor=edges[mask], linewidth=1.04 if regional_colors else .62, zorder=5)
    if shared.any():
        repeated = np.unique(groups[shared])
        ax.scatter(*points[repeated].T, marker="D", s=size + 5, facecolor="white",
                   edgecolor=edges[first[repeated]], linewidth=1.04 if regional_colors else .8, zorder=5)
    ax.scatter(0, 0, marker=OBSERVATION_MARKERS["vent"], s=143, facecolor="none",
               edgecolor=ACCENT, linewidth=1.25, zorder=6)


def label_positions(ax, anchors, labels, obstacles, *, colors=None, preferred_boxes=None):
    """Place labels in display space so marker and label spacing is scale independent."""
    transform = ax.transData
    ax.figure.canvas.draw()
    points = transform.transform(anchors)
    obstacles = transform.transform(obstacles)
    scale = ax.figure.dpi / 72
    lower = ax.bbox.min + 2 * scale
    upper = ax.bbox.max - 2 * scale
    angles = np.arange(16) * (np.pi / 8)
    directions = np.c_[np.cos(angles), np.sin(angles)]
    offsets = np.vstack([radius * directions for radius in (13, 20, 28, 38, 52, 70, 92, 120)]) * scale
    used = []
    box_limits = None
    if preferred_boxes is not None:
        box_limits = [transform.transform(np.reshape(bounds, (2, 2)))
                      for bounds in preferred_boxes]
    for i, (point, label) in enumerate(zip(points, labels, strict=True)):
        extent = np.array([len(label) * 2.8 + 3.8, 7.0]) * scale
        color = colors[i] if colors is not None else INK

        def clear(center):
            lo, hi = center - extent, center + extent
            return (np.all(lo >= lower) and np.all(hi <= upper)
                    and not np.any(np.all(np.abs(obstacles - center) < extent + 3.5 * scale, axis=1))
                    and not any(np.all(lo < old_hi) and np.all(old_lo < hi) for old_lo, old_hi in used))

        candidates = point + offsets
        inner = None
        anchor = point
        if box_limits is not None:
            left, right = box_limits[i]
            inner_low, inner_high = left + extent + scale, right - extent - scale
            if np.all(inner_low <= inner_high):
                inner = next((p for p in (
                    inner_low + (inner_high - inner_low) * fraction
                    for fraction in ((x, y) for y in np.linspace(1., 0., 5)
                                     for x in (0., .25, .5, .75, 1.)))
                    if clear(p)), None)
            # Try immediately next to every edge before reaching out into the map.
            x = np.linspace(left[0], right[0], 7)
            y = np.linspace(left[1], right[1], 7)
            gap = extent + 1.2 * scale
            near_edges = np.vstack((np.c_[x, np.full(7, left[1] - gap[1])],
                                    np.c_[x, np.full(7, right[1] + gap[1])],
                                    np.c_[np.full(7, left[0] - gap[0]), y],
                                    np.c_[np.full(7, right[0] + gap[0]), y]))
            candidates = np.vstack((near_edges, candidates))
            distances = np.linalg.norm(candidates - np.clip(candidates, left, right), axis=1)
            candidates = candidates[np.argsort(distances, kind="stable")]
            # A badge outside its own box should stay outside every other box.
            candidates = [p for p in candidates if not any(
                np.all(p + extent > lo) and np.all(p - extent < hi)
                for j, (lo, hi) in enumerate(box_limits) if j != i)]
        center = inner if inner is not None else next((p for p in candidates if clear(p)), None)
        if center is None:
            raise ValueError(f"Could not place map label {label}. Review the map extent.")
        used.append((center - extent, center + extent))
        endpoint = transform.inverted().transform(center)
        if inner is None:
            if box_limits is not None:
                anchor = np.clip(center, *box_limits[i])
            start = transform.inverted().transform(anchor)
            ax.plot(*np.stack((start, endpoint)).T, color=color, linewidth=.55, alpha=.75, zorder=6)
        ax.text(*endpoint, label, ha="center", va="center", color=color, fontsize=8,
                fontweight="bold", zorder=7, bbox=dict(boxstyle="round,pad=.18",
                facecolor="white", edgecolor=color, linewidth=.55))


def regional_boxes(panels, numbers):
    boxes = []
    for j, number in enumerate(numbers):
        bounds = panels[number - 1].bounds
        low, high = np.reshape(bounds, (2, 2))
        touching_colors = set()
        for box in boxes:
            other_low, other_high = np.reshape(box.bounds, (2, 2))
            # At regional scale even a gap of a kilometre can look like a shared edge.
            if (np.maximum(low, other_low) <= np.minimum(high, other_high) + 1.).all():
                touching_colors.add(box.color)
        preferred = j % len(BOX_COLORS)
        palette = BOX_COLORS[preferred:] + BOX_COLORS[:preferred]
        color = next((color for color in palette if color not in touching_colors), palette[0])
        boxes.append(IndexBox(f"{number:02}", bounds, color))
    return boxes


def draw_index_boxes(ax, boxes, obstacles, *, regional):
    corners = []
    for box in boxes:
        x0, y0, x1, y1 = box.bounds
        lettered = box.label.isalpha()
        if regional or lettered:
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, facecolor=box.color,
                                   edgecolor="none", alpha=.08, zorder=3.3))
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, zorder=4,
                               edgecolor="white", linewidth=2.7 if lettered else 2.4))
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, zorder=4,
                               edgecolor=box.color, linewidth=1.8 if lettered else 1.1 if regional else .95,
                               linestyle="-" if regional or lettered else (0, (4, 2))))
        corners.append((x0, y1))
    label_positions(ax, corners, [box.label for box in boxes], obstacles,
                    colors=[box.color for box in boxes],
                    preferred_boxes=[box.bounds for box in boxes] if regional else None)


def reading(row):
    first = f'{float(row["reported_value_cm"]):.5g}'
    if row["range_upper_cm"]:
        upper = f'{float(row["range_upper_cm"]):.5g}'
        # Do not display a narrow range as two equal rounded values.
        if first == upper:
            first, upper = row["reported_value_cm"], row["range_upper_cm"]
        return f"{first}–{upper}"
    return STYLES[row["reported_kind"]][1] + first


def table(fig, rows):
    ax = fig.add_axes([.525, .171, .451, .695])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    columns = [(.018, "Row", "left"), (.102, "EvidenceID", "left"),
               (.380, "Value (cm)", "right"), (.405, "Fit event", "left"), (.575, "Source", "left")]
    for x, heading, align in columns:
        ax.text(x, 1, heading, va="top", ha=align, weight="bold", color=INK, fontsize=9)
    step = min(.061, .944 / len(rows))
    for j, row in enumerate(rows):
        top = .943 - j * step
        if j % 2 == 0:
            ax.add_patch(Rectangle((0, top - step), 1, step, facecolor="#edf2f2", edgecolor="none"))
        key = str(row["map_key"])
        if row["map_key"] != row["input_row"]:
            key += f' / {row["input_row"]}'
        citation = "\n".join(textwrap.wrap(row["source_label"] or row["source"], width=45,
                                              max_lines=2, placeholder="…"))
        labels = (key, row["evidence_id"] or "—", reading(row), row["fit_event"], citation)
        for (x, heading, align), label in zip(columns, labels, strict=True):
            font = CITATION_FONTS if heading == "Source" else None
            size = 8.2 if heading == "Source" else 9
            if heading == "EvidenceID" and len(label) > 10:
                size = min(size, 102 / len(label))
            ax.text(x, top - step / 2, label, va="center", ha=align, color=INK,
                    fontsize=size, fontfamily=font, linespacing=1.07)
    fig.text(.532, .131, "Full citations and coordinates are in sites.csv.  —  Evidence ID unavailable.",
             fontsize=8.5, color=MUTED)

def figure(path, presentation, description, bounds, vent, xy, rows, norm, kinds, *, boxes=None,
           coincident=False, regional_colors=None):
    overview = boxes is not None
    regional = regional_colors is not None
    size = (10.7, 11.2) if regional and bounds[3]-bounds[1] > bounds[2]-bounds[0] else (11.6, 8)
    fig = plt.figure(figsize=size if overview else (15, 9.5), facecolor="white", dpi=160)
    try:
        title, subtitle = presentation["title"], case_subtitle(presentation)
        heading = fig.text(.073, .951, title, fontsize=21, weight="bold", color=INK)
        available = .90 * fig.bbox.width
        width = heading.get_window_extent(fig.canvas.get_renderer()).width
        if width > available:
            heading.set_fontsize(heading.get_fontsize() * available / width)
        fig.text(.074, .913, subtitle, fontsize=11, color=INK)
        fig.text(.074, .880, description, fontsize=10, color=MUTED)
        frame = [.095, .232, .81, .622] if overview else [.073, .323, .423, .544]
        if regional:
            frame = [.097, .217, .807, .651]
        ax = fig.add_axes(frame)
        axis_map(ax, bounds, vent, detail=regional or not overview)
        draw_points(ax, xy, rows, norm, overview=overview, regional_colors=regional_colors)
        if overview:
            obstacles = np.vstack((xy, [0, 0]))
            draw_index_boxes(ax, boxes, obstacles, regional=regional)
            if regional:
                places(ax, bounds, vent, obstacles=obstacles)
                fig.text(.096, .162, "Marker outlines match their boxes.", fontsize=9, color=MUTED)
        else:
            _, first = np.unique([r["map_key"] for r in rows], return_index=True)
            label_positions(ax, xy[first], [str(rows[i]["map_key"]) for i in first],
                            np.vstack((xy, [0, 0])))
            places(ax, bounds, vent, obstacles=np.vstack((xy, [0, 0])))
            locator(fig, bounds, vent)
            table(fig, rows)
        handles = [Line2D([], [], marker=m, markersize=7, ls="", color=INK,
                          markerfacecolor="white", label=k)
                   for k, (m, _) in STYLES.items() if k in kinds]
        if coincident:
            handles.append(Line2D([], [], marker="D", ls="", color=INK, markerfacecolor="white",
                                  label="Shared coordinates"))
        handles.append(Line2D([], [], marker=OBSERVATION_MARKERS["vent"], markersize=10,
                              color=ACCENT, markerfacecolor="none", ls="", label="Vent"))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
                           cax=fig.add_axes([.096, .101, .48, .018] if overview else [.075, .045, .38, .013]), orientation="horizontal",
                           ticks=colour_ticks(norm))
        bar.ax.xaxis.set_minor_locator(NullLocator())
        bar.ax.set_xticklabels([f"{x:,.0f}" if x >= 1 and float(x).is_integer() else f"{x:.3g}" for x in bar.get_ticks()])
        bar.ax.tick_params(labelsize=8, colors=MUTED, length=3)
        bar.outline.set_linewidth(.45)
        scale_label = "Marker colour · reported thickness or limit (cm)"
        if "Range" in kinds:
            scale_label += " · lower endpoint for ranges"
        text_x, text_y = (.096, .133) if overview else (.075, .069)
        fig.text(text_x, text_y, scale_label, fontsize=9, color=MUTED)
        legend_position = (.084, .028) if overview else (.52, .018)
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=legend_position, ncols=len(handles),
                   frameon=False, fontsize=9, labelcolor=INK, handletextpad=.27)
        rights, dem = COPERNICUS_CREDIT, SOURCE
        if ATLAS_CASE.get() == "spurr-1992":
            dem = "USGS 3DEP / ETOPO / Copernicus GLO-90"
        elif ATLAS_CASE.get() in {"corbetti-wkyp", "okmok-ii", "salak-orange-tuff", "santa-maria-1902", "sunset-crater-1085"}:
            dem = "ETOPO / Copernicus GLO-30/90"
            rights += "\n" + COPERNICUS_CREDIT.replace("™-90", "™-30")
        elif ATLAS_CASE.get() in {"al-madinah-1256", "cerro-negro-1995", "cotopaxi-layer-3", "cotopaxi-layer-5", "kelud-2014", "kilauea-1924", "oldoinyo-lengai-2007", "pelee-p1", "sii-aks-1700"}:
            rights = COPERNICUS_CREDIT.replace("™-90", "™-30")
            dem = SOURCE.replace("GLO-90", "GLO-30")
        attribution = f"Relief · {dem}   |   Shores · GSHHG"
        if ATLAS_CASE.get() == "pelee-p1":
            attribution = "ETOPO / GLO-30 · GLO-30 coast / GSHHG locator"
        if ATLAS_CASE.get() in {LA_PALMA, "calbuco-2015", ST_VINCENT}:
            attribution = "ETOPO / Copernicus GLO-30/90 · GSHHG"
            rights += "\n" + COPERNICUS_CREDIT.replace("™-90", "™-30")
            dem = relief_provenance()["source"]
            if ATLAS_CASE.get() == LA_PALMA:
                attribution += f" / La Palma 2026 · {IGN_CREDIT}"
                rights += "\n" + IGN_CREDIT
            else:
                water = VINCENT_CREDIT if ATLAS_CASE.get() == ST_VINCENT else WATER_CREDIT
                rights += "\n" + water
                fig.text(.975, .031 if overview else .006, water, ha="right", fontsize=6.3, color=MUTED)
        if ATLAS_CASE.get() == "corbetti-wkyp":
            attribution += " / WorldCover 2021"
            rights += "\n" + WATER_CREDIT
            fig.text(.975, .031 if overview else .006, WATER_CREDIT, ha="right", fontsize=6.3, color=MUTED)
        if ATLAS_CASE.get() == "sii-aks-1700":
            water = "Contains information licensed under the Open Government Licence – British Columbia."
            attribution += " / BC Freshwater Atlas"
            rights += "\n" + water
            fig.text(.975, .031 if overview else .006, water, ha="right", fontsize=6.3, color=MUTED)
        if ATLAS_CASE.get() in {"hunga-2022", "vesuvius-1631"}:
            attribution = "ETOPO / Copernicus GLO-30 · GSHHG / WorldCover 2021"
            if ATLAS_CASE.get() == "vesuvius-1631":
                attribution = attribution.replace("GLO-30", "GLO-30/90")
            dem = "Copernicus GLO-30 with regional " + SOURCE
            rights += "\n" + COPERNICUS_CREDIT.replace("™-90", "™-30") + "\n" + WATER_CREDIT
            fig.text(.975, .031 if overview else .006, WATER_CREDIT, ha="right", fontsize=6.3, color=MUTED)
        fig.text(.975, .012 if overview else .069, attribution,
                 ha="right", fontsize=8, color=MUTED)
        fig.savefig(path, dpi=160, facecolor="white",
                    metadata={"Title": title, "Description": f"{subtitle}  ·  {description}",
                              "Copyright": rights, "Elevation": dem})
    finally:
        plt.close(fig)


def colour_ticks(norm):
    decades = 10. ** np.arange(np.ceil(np.log10(norm.vmin)), np.floor(np.log10(norm.vmax)) + 1)
    if len(decades) < 3:
        return np.geomspace(norm.vmin, norm.vmax, 5)
    return decades


def packet(record):
    xy, rows, meta, ledger = audited_rows(record)
    bounds = padded_bounds(np.vstack((xy, [0, 0])), .09)
    slug = record["slug"]
    split_narrow = slug in {"shikotsu-1", "mazama", "aira-osumi", "kikai-akahoya", "calbuco-2015", LA_PALMA, ST_VINCENT}
    panels, splits = align_detail_panels(slug, xy, detail_panels(xy, bounds, split_narrow=split_narrow))
    if slug in CONTEXT_INDEX:
        separate_near_vent_frames(xy, panels, NEAR_VENT[slug][1])
    assigned = np.zeros(len(xy), dtype=int)
    for number, panel in enumerate(panels, 1):
        for i, key in panel_keys(panel, xy, rows):
            rows[i].update(panel=f"{number:02}", map_key=key)
            assigned[i] += 1
        points = xy[panel.indices]
        if not ((points >= panel.bounds[:2]) & (points <= panel.bounds[2:])).all():
            raise ValueError("A detail plate excludes an assigned observation.")
    if not (assigned == 1).all():
        raise ValueError("Each accepted row must appear on one detail plate.")
    counts = Counter(r["reported_kind"] for r in rows)
    values = [float(r["reported_value_cm"]) for r in rows]
    values.extend(float(r["range_upper_cm"]) for r in rows if r["range_upper_cm"])
    low, high = min(values), max(values)
    if low == high:
        low, high = low / 1.1, high * 1.1
    manifest = {
        "input": f'data/{record["file"]}',
        "input_sha256": meta["input_sha256"],
        "presentation": record["presentation"],
        "projection": meta["projection"],
        "vent_lonlat": meta["vent_lonlat"],
        "reported_counts": dict(sorted(counts.items())),
        "n_rows": len(rows),
        "pseudo_rows_omitted": meta["ignored_pseudo_rows"],
        "overview_bounds_km": bounds.tolist(),
        "colour_limits_cm": [low, high],
        "basemap_places_sha256": digest(PLACES),
        "basemap_relief": relief_provenance(),
        "basemap_shoreline": shoreline_provenance(),
        "observations_without_evidence_id": sum(not row["evidence_id"] for row in rows),
        "details": [{"file": f"detail-{number:02}.png", "bounds_km": list(panel.bounds),
                     "input_rows": [rows[i]["input_row"] for i in panel.indices]}
                    for number, panel in enumerate(panels, 1)],
    }
    if slug == "novarupta-1912":
        from benchmarks.novarupta_terrain import provenance
        manifest["basemap_relief"]["alaska"] = provenance()
    if slug in SURVEY_RELIEF:
        survey_tiles(slug)
        manifest["basemap_relief"]["regional_assets_sha256"] = digest(SURVEY_RELIEF[slug])
        if slug == "spurr-1992":
            manifest["basemap_relief"]["usgs_3dep_sha256"] = digest(
                SURVEY_RELIEF[slug].parents[1] / "spurr-elevation.npy"
            )
        elif slug in {"corbetti-wkyp", "okmok-ii", "salak-orange-tuff", "santa-maria-1902", "sunset-crater-1085"}:
            manifest["basemap_relief"]["source"] = "ETOPO / Copernicus GLO-30/90"
        elif slug in {"al-madinah-1256", "cerro-negro-1995", "cotopaxi-layer-3", "cotopaxi-layer-5", "kelud-2014", "kilauea-1924", "oldoinyo-lengai-2007", "pelee-p1", "sii-aks-1700"}:
            manifest["basemap_relief"]["source"] = SOURCE.replace("GLO-90", "GLO-30")
    region = regional_view(slug, xy, panels)
    if region:
        if splits:
            region.get("near_vent", region)["split_details"] = splits
        manifest["regional_index"] = region
    if slug in CATCHMENTS:
        manifest["catchment_indexes"] = [
            index_view(xy, panels, title, box, label=letter, filename=f"catchment-{letter.lower()}.png")
            for letter, title, box in CATCHMENTS[slug]]
    if ledger:
        manifest["row_sources"] = ledger.relative_to(ROOT).as_posix()
        manifest["row_sources_sha256"] = digest(ledger)
    if "reported_source" in meta:
        manifest["reported_input"] = meta["reported_source"]
        manifest["reported_input_sha256"] = meta["reported_source_sha256"]
    if "audit" in meta:
        manifest["audit"] = f'data/{meta["audit"]["file"]}'
        manifest["audit_sha256"] = meta["audit"]["sha256"]
    index = io.StringIO(newline="")
    writer = csv.DictWriter(index, fieldnames=TABLE_COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return xy, rows, panels, manifest, index.getvalue()


def case_page(record, manifest, directory):
    presentation = record["presentation"]
    link = os.path.relpath(record["path"], directory)
    source_links = ["[Eruption report](../README.md)"]
    if "reported_input" in manifest:
        source_links += [f"[Reported CSV]({os.path.relpath(ROOT / manifest['reported_input'], directory)})",
                         f"[Fitting CSV]({link})"]
    else:
        source_links.append(f"[Reported and fitting CSV]({link})")
    for field, label in (("audit", "Audit provenance"), ("row_sources", "Source ledger")):
        if field in manifest:
            source_links.append(f"[{label}]({os.path.relpath(ROOT / manifest[field], directory)})")
    if record["slug"] == "b-tm":
        bibliography = ROOT / "data/audits/B-Tm/two-phase/sources.json"
        source_links.append(f"[Audit citation keys]({os.path.relpath(bibliography, directory)})")
    source_links += ["[Site index with coordinates and full input precision](sites.csv)",
                     "[Input hashes and panel bounds](manifest.json)"]
    region = manifest.get("regional_index")
    near = region.get("near_vent") if region else None
    if region:
        anchor = "near-vent-detail-plates" if near else "near-vent-detail-index"
        source_links.insert(0, f"[Go to the near-vent map](#{anchor})")
    box_description = ("Box A on the overview marks the area shown in the near-vent detail index. "
                       "Other numbered boxes lead directly to detail plates. "
                       if region else "The dashed boxes show the detail extents. ")
    if near:
        box_description = ("Box A groups the regional detail plates. Box B in that index enlarges "
                           "the field sites near the vent. ")
        if record["slug"] == "oldoinyo-lengai-2007":
            box_description = ("Box A groups the flank and summit plates. "
                               "Box B enlarges the closely spaced transects on the southeastern flank. ")
    shore = ("GSHHG supplies the coastline and inland water at the map’s scale. "
             f"[NOAA ETOPO]({DOI}) · [Copernicus GLO-90]({COPERNICUS}) · [GSHHG](https://doi.org/10.5281/zenodo.7007502)")
    if record["slug"] == LA_PALMA:
        shore = (f"La Palma uses the 26 November 2026 municipal union ({IGN_CREDIT}). "
                 "It shows the island after the eruption. The relief can predate the lava deltas. "
                 "Neither layer constrains the thickness fit or clips the offshore integral. "
                 f"[NOAA ETOPO]({DOI}) · [Copernicus GLO-30 and GLO-90]({COPERNICUS}) · "
                 "[Regional GSHHG](https://doi.org/10.5281/zenodo.7007502) · "
                 "[IGN source and processing](../../../data/sources/tajogaite-2021/README.md#terrain-and-placement)")
    if record["slug"] == ST_VINCENT:
        shore = ("The island uses the pre-eruption 2020 permanent-water classification. "
                 "[Fixed-site comparison](../../../data/audits/soufriere-st-vincent-2021/COAST.md) · "
                 "[Terrain and credits](../../../src/empirical_isopach/assets/relief/st-vincent-sources.json) · "
                 f"[{VINCENT_CREDIT}](https://doi.org/10.5281/zenodo.5571936) · GSHHG elsewhere.")
    if record["slug"] == "calbuco-2015":
        shore = ("Contains data supplied by UKRI. "
                 "See the [Tepu and June sections](../../../data/audits/calbuco-2015/TEPU.md). "
                 "See the [Table S3 and companion readings](../../../data/audits/calbuco-2015/primary/README.md). "
                 "The lake district uses a WorldCover permanent-water mask. "
                 "See the [core site and shoreline comparison](../../../data/audits/calbuco-2015/WATER.md). "
                 f"[NOAA ETOPO]({DOI}) · [Copernicus GLO-30 and GLO-90]({COPERNICUS}) · "
                 "[Regional GSHHG](https://doi.org/10.5281/zenodo.7007502) · "
                 f"[{WATER_CREDIT}](https://doi.org/10.5281/zenodo.7254221)")
    if record["slug"] == "vesuvius-1631":
        shore = ("Monticchio uses the 2021 permanent-water class and GLO-30. The lake correlation is tentative. "
                 "[Position and terrain checks](../../../data/sources/vesuvius-1631/README.md) · "
                 f"[{WATER_CREDIT}](https://doi.org/10.5281/zenodo.7254221) · " + shore)
    if record["slug"] == "reventador-2002":
        shore = ("[Terrain grids and credit](../../../data/sources/reventador-2002/README.md#relief) · " + shore)
    if record["slug"] == "spurr-1992":
        shore = ("[USGS 3DEP and relief sources](../../../data/sources/spurr-1992/README.md#observation-relief) · "
                 "Nearby August and September marks on plate 02 represent different surveys. The original "
                 "location uncertainty exceeds the plotted spacing. " + shore)
    elif record["slug"] == "kelud-2014":
        shore = ("[Copernicus GLO-30](../../../data/audits/kelud-2014/terrain.json) supplies 1″ local relief "
                 "and 3″ or 15″ regional crops. Adjacent markers can be closer than the map registration "
                 "accuracy. [Survey reconciliation](../../../data/audits/kelud-2014/README.md#station-maps) · " + shore)
    elif record["slug"] == "pelee-p1":
        shore = ("[Copernicus GLO-30](../../../data/audits/pelee-p1/terrain.json) supplies modern 1″ relief and "
                 "the local coast from the elevation grid’s sea edge. Adjacent sites can be closer than absolute "
                 "map accuracy. [Station registration](../../../data/audits/pelee-p1/README.md#station-maps) · "
                 f"[NOAA ETOPO]({DOI}) and [GSHHG](https://doi.org/10.5281/zenodo.7007502) on locators.")
    elif record["slug"] == "okmok-ii":
        shore = ("[Copernicus GLO-30 and GLO-90](../../../data/audits/okmok-ii/terrain.json) supply 1″ relief "
                 "on the eastern flank and 3″ across the islands. The two southeast marks are 228 m apart. "
                 "[Station matching](../../../data/audits/okmok-ii/README.md#station-maps) · " + shore)
    elif record["slug"] == "salak-orange-tuff":
        shore = ("[Copernicus GLO-30](../../../data/audits/salak-orange-tuff/terrain.json) supplies 1″ detail "
                 "and 3″ overview relief. Positions are approximate. The closest marks are separated by less than "
                 "their location uncertainty. [Field map and readings](../../../data/audits/salak-orange-tuff/visual/index.md) · " + shore)
    elif record["slug"] == "sunset-crater-1085":
        shore = ("[Copernicus GLO-30](../../../data/audits/sunset-crater-1085/terrain.json) supplies 1″ and 3″ relief. "
                 "Some stations are approximate to several hundred metres. "
                 "[Position and section checks](../../../data/audits/sunset-crater-1085/README.md#station-maps) · " + shore)
    elif record["slug"] == "santa-maria-1902":
        shore = ("[Copernicus GLO-30](../../../data/audits/santa-maria-1902/terrain.json) supplies 1″ and 3″ relief "
                 "through 60 km. Historical town and estate symbols approximate locations. "
                 "[Station key](../../../data/audits/santa-maria-1902/README.md#station-maps) · " + shore)
    elif record["slug"] == "corbetti-wkyp":
        shore = ("[Terrain sources and credits](../../../data/audits/corbetti-wkyp/terrain.json) · "
                 "GLO-30 covers the caldera details. Six [lake windows](../../../data/audits/corbetti-wkyp/water.json) "
                 "use WorldCover 2021 permanent water where classified. The Garba Guracha marker locates the cirque, "
                 "about 850 m from permanent water. [Position checks](../../../data/audits/corbetti-wkyp/README.md#lake-positions) · "
                 + shore.replace("GSHHG supplies", "Elsewhere GSHHG supplies"))
    elif record["slug"] in {"al-madinah-1256", "cerro-negro-1995", "cotopaxi-layer-3", "cotopaxi-layer-5", "kilauea-1924", "oldoinyo-lengai-2007", "pelee-p1", "sii-aks-1700"}:
        receipt = os.path.relpath(SURVEY_RELIEF[record["slug"]], directory)
        shore = (f"The survey maps use [1″ Copernicus relief]({receipt}) with "
                 "[the standard credits and licence](../../../src/empirical_isopach/assets/relief/README.md). "
                 "The regional locators use ETOPO. " + shore.replace("GLO-90", "GLO-30"))
    if record["slug"] == "sii-aks-1700":
        shore = ("The [two local lakes](../../../data/audits/sii-aks-1700/lakes.geojson) come from the "
                 "BC Freshwater Atlas. [Shoreline and T92 checks](../../../data/audits/sii-aks-1700/README.md#shoreline-check) · "
                 + shore)
    if record["slug"] == "novarupta-1912":
        shore = ("Bay, village and bearing-based locations are approximate. Some land sections plot "
                 "offshore. [Position checks](../../../data/audits/novarupta-1912/README.md#positions) · "
                 "[Terrain grids and credit](../../../data/sources/novarupta-1912/README.md#relief) · " + shore)
    if record["slug"] == "hunga-2022":
        box_description = ("Boxes A and B lead to enlarged island indexes. "
                           "Plate 01 shows the western sediment core. ")
        shore = ("The island groups use the 2021 permanent-water classification and GLO-30 relief. "
                 "Small coastal changes during the eruption are unresolved. "
                 "[Shoreline checks](../../../data/sources/hunga-2022/README.md#island-maps) · "
                 f"[NOAA ETOPO]({DOI}) · [Copernicus DEM]({COPERNICUS}) · "
                 "[GSHHG](https://doi.org/10.5281/zenodo.7007502) · "
                 f"[{WATER_CREDIT}](https://doi.org/10.5281/zenodo.7254221)")
    lines = [f"# {presentation['title']} · Observation atlas", "", case_summary(presentation), "",
             f'All {manifest["n_rows"]} accepted rows have a symbol at their registered coordinates on the overview '
             "and a labelled reading on one numbered detail plate. " + box_description +
             "A star marks the vent. Positions use a vent-centred equal-area grid in kilometres. "
             "Land shading shows elevation and slope. " + shore, "",
             " · ".join(source_links), "",
             "The table shows the evidence ID and source citation alongside the reported or interpreted reading. "
             "A dash marks an unavailable evidence ID. Complete citations and unrounded values are in the site index. "
             "Upward triangles show reported lower limits (≥), which enter the fit as points at those values. "
             "Downward triangles show upper limits (≤), including interpreted limits, and squares show ranges. "
             "Marker colour represents "
             "the displayed thickness or limit, using the lower endpoint for ranges. Where rows share "
             "coordinates, a single diamond uses the first CSV row as its map key and the adjacent table lists each row.", "",
             "![Overview of accepted observation locations and numbered detail boxes](overview.png)", ""]
    if region:
        lines += ["## Near-vent detail index", ""]
        for view in (region, near) if near else (region,):
            label = view["label"]
            numbers = view["detail_numbers"]
            caption = f'**Box {label} · {view["title"]}** contains {view["observations"]} accepted observations. '
            if near and view is region:
                numbers = [n for n in numbers if n not in near["detail_numbers"]]
                caption += "Box B is enlarged below. "
            if view is near:
                lines += ["### Near-vent detail plates", ""]
            links = ", ".join(f'[{n:02}](detail-{n:02}.png)' for n in numbers)
            lines += [caption + f"Match a numbered box to the links below for its site locations and readings. {links}", "",
                      f'![Enlarged box {label} with numbered boundaries for the near-vent detail plates]({view["file"]})', ""]
        field_index = near or region
        for split in field_index.get("split_details", []):
            prior, local = split["original_detail"], split["regional_detail"]
            lines += [f'Sites previously grouped in [Detail {prior:02}](detail-{prior:02}.png) '
                      f'now have a separate [Detail {local:02}](detail-{local:02}.png) inside Box {field_index["label"]}.', ""]
    if not region and manifest.get("catchment_indexes"):
        lines += ["## Island detail indexes", ""]
    if region or manifest.get("catchment_indexes"):
        for view in manifest.get("catchment_indexes", []):
            links = ", ".join(f'[{n:02}](detail-{n:02}.png)' for n in view["detail_numbers"])
            lines += [f'### Box {view["label"]} · {view["title"]}', "",
                      f'{view["observations"]} observations on plates {links}', "",
                      f'![{view["title"]}]({view["file"]})', ""]
        lines += ["## All detail plates", ""]
    lines += ["| Detail plate | Input rows | Easting × northing span |", "|---|---:|---:|"]
    for number, detail in enumerate(manifest["details"], 1):
        x0, y0, x1, y1 = detail["bounds_km"]
        group = " · A" if region and number in region["detail_numbers"] else ""
        for view in manifest.get("catchment_indexes", []):
            if number in view["detail_numbers"]:
                group = f' · {view["label"]}'
        if near and number in near["detail_numbers"]:
            group = " · B"
        lines.append(f'| [{number:02}]({detail["file"]}){group} | {len(detail["input_rows"])} | '
                     f'{x1 - x0:.3g} × {y1 - y0:.3g} km |')
    return "\n".join(lines) + "\n"


def run_case(record, directory, *, verify):
    with atlas_terrain(record["slug"]):
        return _run_case(record, directory, verify=verify)


def _run_case(record, directory, *, verify):
    xy, rows, panels, manifest, index = packet(record)
    region = manifest.get("regional_index")
    near = region.get("near_vent") if region else None
    catchments = manifest.get("catchment_indexes", [])
    views = [view for view in (region, near) if view] + catchments
    images = ["overview.png", *(detail["file"] for detail in manifest["details"])]
    images.extend(view["file"] for view in views)
    if verify:
        expected = json.loads((directory / "manifest.json").read_text())
        presentation = record["presentation"]
        for name in images:
            with Image.open(directory / name) as image:
                if (image.info.get("Title") != presentation["title"]
                        or not image.info.get("Description", "").startswith(case_subtitle(presentation))):
                    raise ValueError(f"Eruption title or age is stale in {directory / name}.")
        # PROJ roundoff can differ across platforms. Compare coordinates before checking
        # the published display extents and their rounded captions.
        pairs = [(manifest, expected, "overview_bounds_km")]
        pairs += [(actual, saved, "bounds_km") for actual, saved in
                  zip(manifest["details"], expected["details"], strict=True)]
        for actual, saved, field in pairs:
            np.testing.assert_allclose(actual[field], saved[field], rtol=0, atol=1e-8)
            actual[field] = saved[field]
        if (directory / "sites.csv").read_bytes() != index.encode():
            raise ValueError(f"Published site index is stale for {record['slug']}.")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        presentation = record["presentation"]
        vent = tuple(manifest["vent_lonlat"])
        norm = LogNorm(*manifest["colour_limits_cm"])
        kinds = manifest["reported_counts"]
        coincident = len(np.unique(xy, axis=0)) != len(xy)
        numbers = set(region["detail_numbers"]) if region else set()
        for view in catchments:
            numbers.update(view["detail_numbers"])
        boxes = [IndexBox(f"{n:02}", panel.bounds) for n, panel in enumerate(panels, 1)
                 if n not in numbers]
        description = f"Observation overview  ·  {len(rows)} accepted observations"
        if region:
            boxes.append(IndexBox(region["label"], region["bounds_km"], REGION_COLOR))
        for view in catchments:
            boxes.append(IndexBox(view["label"], view["bounds_km"], REGION_COLOR))
        if near:
            description += "  ·  Box A marks the regional index"
        figure(directory / "overview.png", presentation, description,
               manifest["overview_bounds_km"], vent, xy, rows, norm, kinds, boxes=boxes,
               coincident=coincident)
        for view in views:
            children = view["detail_numbers"]
            subset = np.sort(np.concatenate([panels[n-1].indices for n in children]))
            subindex = view.get("near_vent")
            nested = set(subindex["detail_numbers"]) if subindex else set()
            detail_boxes = regional_boxes(panels, [number for number in children if number not in nested])
            colors = {box.label: box.color for box in detail_boxes}
            description = f'Box {view["label"]} · {view["title"]}  ·  {len(subset)} accepted observations'
            if subindex:
                detail_boxes.append(IndexBox(subindex["label"], subindex["bounds_km"], REGION_COLOR))
                colors.update({f"{number:02}": REGION_COLOR for number in nested})
                description += "  ·  Box B has its own close-up"
            figure(directory / view["file"], presentation, description,
                   view["bounds_km"], vent, xy[subset], [rows[i] for i in subset], norm, kinds,
                   boxes=detail_boxes, coincident=coincident, regional_colors=colors)
        for number, (panel, detail) in enumerate(zip(panels, manifest["details"], strict=True), 1):
            group = [rows[i] for i in panel.indices]
            figure(directory / detail["file"], presentation,
                   f"Detail {number:02} of {len(panels):02}  ·  {len(group)} accepted row{'s' if len(group) != 1 else ''}",
                   panel.bounds, vent, xy[panel.indices], group, norm, kinds, coincident=coincident)
        (directory / "sites.csv").write_bytes(index.encode())
        (directory / "README.md").write_text(case_page(record, manifest, directory), encoding="utf-8")
    manifest["files_sha256"] = {name: digest(directory / name) for name in (*images, "sites.csv", "README.md")}
    if verify:
        if (directory / "README.md").read_text(encoding="utf-8") != case_page(record, manifest, directory) or expected != manifest:
            raise ValueError(f"Published observation figures are stale for {record['slug']}.")
    else:
        old_maps = set(directory.glob("detail-*.png")) | {directory / "near-vent.png", directory / "regional-index.png"}
        for old in old_maps - {directory / name for name in images}:
            old.unlink(missing_ok=True)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(record["slug"], len(rows), "observations,", len(panels), "detail plates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="*", help="Registered eruption slugs; defaults to all")
    parser.add_argument("--verify", action="store_true", help="Check input, panel coverage and published file hashes")
    args = parser.parse_args()
    verify_assets()
    records = {rec["slug"]: rec for rec in datasets()}
    if unknown := set(args.case) - records.keys():
        parser.error(f"Unknown dataset: {', '.join(sorted(unknown))}")
    for slug in args.case or records:
        run_case(records[slug], ROOT / "eruptions" / slug / "observations", verify=args.verify)


if __name__ == "__main__":
    main()
