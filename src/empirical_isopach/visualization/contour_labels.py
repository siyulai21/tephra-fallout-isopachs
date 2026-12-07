"""Place thickness labels on the rendered contours, in typographic points."""

from dataclasses import dataclass

from matplotlib import patheffects
from matplotlib.collections import PathCollection
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class LabelBox:
    centre: np.ndarray
    axes: np.ndarray  # Rows are the unit vectors along and across the text.
    half: np.ndarray

    def intersects(self, other):
        # Separating-axis test for the two rotated, halo-inclusive rectangles.
        directions = np.vstack((self.axes, other.axes))
        distance = np.abs(directions @ (self.centre - other.centre))
        reach = np.abs(directions @ self.axes.T) @ self.half
        reach += np.abs(directions @ other.axes.T) @ other.half
        return np.all(distance <= reach)

    def hits_points(self, points, radii):
        delta = np.abs((points - self.centre) @ self.axes.T) - self.half
        return np.any(np.linalg.norm(np.maximum(delta, 0), axis=1) <= radii)


def marker_discs(ax, pixels_per_point):
    """Enclose the actual scatter glyphs, including the vent and marker edges."""
    positions, radii = [], []
    for artist in ax.collections:
        if not isinstance(artist, PathCollection) or not artist.get_visible():
            continue
        offsets = np.asarray(artist.get_offsets())
        if not len(offsets):
            continue
        xy = artist.get_offset_transform().transform(offsets) / pixels_per_point
        size = np.resize(artist.get_sizes(), len(xy))
        stroke = np.resize(artist.get_linewidths(), len(xy))
        extent = max(np.linalg.norm(path.vertices, axis=1).max() for path in artist.get_paths())
        positions.append(xy)
        radii.append(extent * np.sqrt(size) + stroke / 2)
    if not positions:
        return np.empty((0, 2)), np.empty(0)
    return np.vstack(positions), np.concatenate(radii)


def sample_path(vertices):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 0]
    distance, vertices = distance[keep], vertices[keep]
    # A sub-point spacing also detects neighboring ink between grid vertices.
    arc = np.linspace(0, distance[-1], max(2, int(np.ceil(distance[-1] / .8)) + 1))
    points = np.column_stack([np.interp(arc, distance, coord) for coord in vertices.T])
    return arc, points


def place_contour_labels(ax, contours, thicknesses, *, color):
    """Try every visible component. Keep symbols, other lines and labels legible."""
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    scale = renderer.points_to_pixels(1)
    frame = ax.get_window_extent(renderer).get_points() / scale
    markers, radii = marker_discs(ax, scale)
    paths = []
    for cm, segments in zip(thicknesses, contours.allsegs, strict=True):
        for segment in segments:
            if len(segment) >= 2:
                arc, xy = sample_path(ax.transData.transform(segment) / scale)
                paths.append((float(cm), arc, xy))
    if not paths:
        return []

    ink = np.vstack([xy for _, _, xy in paths])
    ink_tree = cKDTree(ink)
    path_id = np.repeat(np.arange(len(paths)), [len(arc) for _, arc, _ in paths])
    arc_at = np.concatenate([arc for _, arc, _ in paths])
    fontsize, halo = 8.5, 2.6
    options = []
    for index, (cm, arc, xy) in enumerate(paths):
        probe = ax.text(0, 0, f"{cm:g}", fontsize=fontsize)
        half = probe.get_window_extent(renderer).size / (2 * scale) + halo / 2 + .65
        probe.remove()
        step = max(1, int(round(2.5 / max(arc[1], .01))))
        closed = np.linalg.norm(xy[-1] - xy[0]) < .01
        choices = []
        if arc[-1] < 2 * half[0] + 3:
            continue
        for k in range(0, len(arc) - 1, step):
            span = arc[k] + np.linspace(-half[0] - 1, half[0] + 1, 7)
            if closed:
                span %= arc[-1]
            elif span[0] < 0 or span[-1] > arc[-1]:
                continue
            section = np.column_stack([np.interp(span, arc, coord) for coord in xy.T])
            tangent = section[-1] - section[0]
            length = np.linalg.norm(tangent)
            if length < 1.85 * half[0]:
                continue
            tangent /= length
            if tangent[0] < 0:
                tangent *= -1
            normal = np.array([-tangent[1], tangent[0]])
            bend = np.max(np.abs((section - xy[k]) @ normal))
            if bend > 1.5:
                continue
            box = LabelBox(xy[k], np.array([tangent, normal]), half)
            reach = np.abs(box.axes.T) @ half
            if np.any(box.centre - reach < frame[0] + 2) or np.any(box.centre + reach > frame[1] - 2):
                continue
            if box.hits_points(markers, radii + 1.25):
                continue
            nearby = np.asarray(ink_tree.query_ball_point(xy[k], np.linalg.norm(half) + 2))
            separation = np.abs(arc_at[nearby] - arc[k])
            if closed:
                separation = np.minimum(separation, arc[-1] - separation)
            other = nearby[(path_id[nearby] != index) | (separation > 1.6 * (half[0] + 2))]
            if box.hits_points(ink[other], .9):
                continue
            clearance = np.linalg.norm(markers - xy[k], axis=1) - radii
            margin = np.min(np.r_[xy[k] - frame[0] - reach, frame[1] - xy[k] - reach])
            score = min(24., clearance.min(initial=24.), margin) - 2 * bend - 3 * abs(tangent[1])
            choices.append((score, box))
        if choices:
            options.append((cm, sorted(choices, key=lambda pair: -pair[0])))

    placed, records = [], []
    # Reserve scarce clear stretches first, then use the best remaining position.
    for cm, choices in sorted(options, key=lambda option: len(option[1])):
        for _, box in choices:
            if any(box.intersects(previous) for previous in placed):
                continue
            x, y = ax.transData.inverted().transform(box.centre * scale)
            angle = np.degrees(np.arctan2(box.axes[0, 1], box.axes[0, 0]))
            text = ax.text(x, y, f"{cm:g}", fontsize=fontsize, color=color, ha="center", va="center",
                           rotation=angle, rotation_mode="anchor", clip_on=True, zorder=4)
            text.set_path_effects([patheffects.withStroke(linewidth=halo, foreground="#fffef7")])
            placed.append(box)
            records.append(dict(thickness_cm=cm, xy_km=[float(x), float(y)], angle_deg=float(angle)))
            break
    return sorted(records, key=lambda row: row["thickness_cm"])
