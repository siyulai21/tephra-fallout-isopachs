"""Read audited archive observations and their bed-visibility assumptions."""
import json
from pathlib import Path
import re

import numpy as np

from .projection import make_laea_transform
from .catalog import data_directory, dataset_record

ELIGIBLE = {"cryptotephra_only","dispersed_no_continuous_bed","inspected_no_bed"}
READINGS = ELIGIBLE | {"attribution_uncertain","unsurveyed","occurrence_only","unclear_thickness","unresolved_horizon"}


def load_inventory(path, supplied=None):
    rec = dataset_record(path)
    if supplied is None and rec and "archive_evidence" in rec:
        supplied = data_directory()/rec["archive_evidence"]
    if supplied is None:
        return {"schema":"tephra-archive-evidence-v1","sites":[],"scenarios":[]}, None
    file = Path(supplied)
    inventory = json.loads(file.read_text())
    if inventory["schema"] != "tephra-archive-evidence-v1":
        raise ValueError("Unknown archive observation schema")
    sites = {row["id"]:row for row in inventory["sites"]}
    if len(sites) != len(inventory["sites"]):
        raise ValueError("Repeated archive identifier")
    for row in sites.values():
        if (row["reading"] not in READINGS or not row.get("name") or not row.get("confidence")
                or not row.get("reference") or not row.get("inspection")):
            raise ValueError("Archive name, reading, confidence, inspection and source locator required")
        if not (-90 <= row["latitude"] <= 90 and -180 <= row["longitude"] <= 180):
            raise ValueError("Invalid archive coordinates")
    used = set()
    for scenario in inventory["scenarios"]:
        key = scenario["id"]
        if key in used or key == "quantitative" or not re.fullmatch("[a-z][a-z0-9_-]{0,63}",key):
            raise ValueError("Invalid or repeated archive scenario identifier")
        used.add(key)
        limits = scenario["effective_limit_cm"]
        if (not limits or not scenario.get("title") or not scenario.get("assumption")
                or scenario["role"] not in ("sensitivity","cross_prediction")):
            raise ValueError("Explicit effective scales and their scientific assumptions required")
        groups = []
        for sid, limit in limits.items():
            if sid not in sites:
                raise ValueError(f"Unknown archive site in {key}: {sid}")
            row = sites[sid]
            if row["reading"] not in ELIGIBLE or row["confidence"] != "secure":
                raise ValueError("Unresolved, uninspected or presence-only horizons cannot constrain visibility")
            if isinstance(limit,bool) or not isinstance(limit,(int,float)) or not np.isfinite(limit) or limit <= 0:
                raise ValueError("Visibility scale must be positive and finite")
            groups.append(row.get("dependency_group",sid))
        if len(groups) != len(set(groups)):
            raise ValueError("The same archive horizon cannot supply two independent visibility terms")
    reference = inventory.get("validation_scenario")
    if reference is not None and reference not in {
        s["id"] for s in inventory["scenarios"] if s["role"] == "sensitivity"
    }:
        raise ValueError("The archive validation scenario must identify a full sensitivity with a mapped deposit")
    return inventory, file


def positions(sites, vent):
    if not sites:
        return np.empty((0,2))
    trans = make_laea_transform(*vent)[0]
    longitude,latitude = np.array([[s["longitude"],s["latitude"]] for s in sites]).T
    return np.column_stack(trans.transform(longitude,latitude))
