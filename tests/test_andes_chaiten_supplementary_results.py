"""Check all three integrals and all ten fixed local probes in each interpretation."""
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import andes_chaiten_supplementary_results as result


def test_beta_and_forest_contrasts():
    rows = result.run()
    assert [row["scenario"] for row in rows] == list(result.study.EXPERIMENTS)
    assert [int(row["observations"]) for row in rows] == [328, 330, 330, 330, 330, 329, 329, 329, 328]
    tree = ElementTree.fromstring(result.plot(rows))
    assert len(tree.findall(".//{*}rect")) == 1 + 8 * (3 + len(result.SITES))
    changes = np.array([[float(row[key])/float(rows[0][key])-1 for key in result.MAP]
                        for row in rows[1:]]) * 100
    # Both β minima together have a small median-map effect and wider quartile spread.
    assert np.all(abs(changes[:4, 1]) < .5)
    assert np.all(changes[:4, 0] < -1.5) and np.all(changes[:4, 2] > 1.5)
    assert changes[2, 1] > 0 > changes[0, 1]
    # Their joint fit is not the sum of two separate updates.
    assert abs(changes[4, 1] + changes[5, 1] - changes[0, 1]) > .4
    assert float(rows[1]["F23-sheet_median_cm"]) > 3
    assert float(rows[1]["F43-sheet_median_cm"]) < 17
    assert changes[6, 1] == pytest.approx(-4.61, abs=.01)
    assert float(rows[7]["VR1_q25_cm"]) > 3
    # Displacing a probe which is absent from the summary figure must still fail.
    altered = [dict(row) for row in rows]
    altered[2]["F43-f6_q75_cm"] = "5"
    with pytest.raises(ValueError, match="Different field values"):
        result.compare(rows, altered)
