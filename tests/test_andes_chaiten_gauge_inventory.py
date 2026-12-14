"""Verify historical station geography, archive coverage and surviving airport reports."""
import json

from benchmarks import andes_chaiten_airport as airport
from benchmarks import andes_chaiten_dmc as dmc
from benchmarks import andes_chaiten_rain as regional
from benchmarks import andes_chaiten_stations as stations
from benchmarks.european_airfall import read_csv


def test_retained_gauge_inventory_and_missing_intervals():
    regional.run()
    stations.run()
    assert len(regional.stations()) == 5
    daily = read_csv(stations.SOURCE/"inventory.csv")
    local = [row for row in daily if row["in_radius"] == "True"]
    assert len(local) == 9
    assert [s["codigo_estacion"] for s in local if int(s["present_may"])] == [
        "10900001", "10610001", "10901002"]
    assert sum(int(r["present_may"]) for r in local) == 91
    assert sum(int(r["present_june_to_5"]) for r in local) == 15
    storms = read_csv(stations.SOURCE/"storm-coverage.csv")
    assert len({r["codigo"] for r in storms}) == 13
    assert all(int(r["near_period"]) == 0 for r in storms)


def test_station_number_does_not_identify_rain_gauge():
    dmc.run()
    coverage = json.loads((dmc.OUT/"coverage.json").read_text())
    assert (coverage["total"], coverage["retained"]) == (1553, 16)
    airport.run()
    by_month = {int(row["month"]): row for row in read_csv(airport.FOLDER/"coverage.csv")}
    assert [int(by_month[i]["reports"]) for i in range(1, 6)] == [92, 83, 89, 89, 11]
    counts = ["daily_groups", "six_reports", "positive", "positive_and_manual_rain"]
    assert [int(by_month[5][k]) for k in counts] == [0, 4, 1, 1]
    assert len(read_csv(airport.FOLDER/"distances.csv")) == 15
