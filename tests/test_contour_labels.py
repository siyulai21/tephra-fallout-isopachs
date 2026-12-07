import matplotlib.pyplot as plt
import numpy as np

from src.empirical_isopach.visualization.contour_labels import LabelBox, place_contour_labels


def test_labels_use_clear_line_on_every_available_level_and_keep_symbols_visible():
    fig, ax = plt.subplots(figsize=(5, 5), dpi=170)
    try:
        x = np.linspace(0, 10, 51)
        levels = np.arange(1., 9.)
        contours = ax.contour(x, x, np.broadcast_to(x[:, None], (51, 51)), levels=levels)
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
        # One entire line is occupied. Six other lines have useful space on either side.
        ax.scatter(np.linspace(0, 10, 140), np.full(140, 2.), marker="v", s=36)
        ax.scatter(np.full(6, 5.), levels[2:], s=80, marker="*")
        labels = place_contour_labels(ax, contours, levels, color="black")
        assert [entry["thickness_cm"] for entry in labels] == [1, 3, 4, 5, 6, 7, 8]
        for entry in labels:
            centre, height = entry["xy_km"]
            assert 0 < centre < 10
            np.testing.assert_allclose(entry["thickness_cm"], height)
            if height >= 3:
                assert abs(centre - 5) > .2
        for text in list(ax.texts):
            text.remove()
        assert place_contour_labels(ax, contours, levels, color="black") == labels
    finally:
        plt.close(fig)


def test_rotated_labels_and_marker_clearance():
    axes = np.array([[1., 1.], [-1., 1.]]) / np.sqrt(2)
    box = LabelBox(np.array([10., 10.]), axes, np.array([6., 2.]))
    assert box.intersects(LabelBox(box.centre + 3 * axes[1], axes, box.half))
    assert not box.intersects(LabelBox(box.centre + 5 * axes[1], axes, box.half))
    assert box.hits_points(np.array([box.centre + 3 * axes[1]]), 1.1)
    assert not box.hits_points(np.array([box.centre + 3 * axes[1]]), .9)
