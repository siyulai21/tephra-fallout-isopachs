"""Distribute independent fits; the regular release command validates every cached design and posterior."""
import shutil
import sys
from pathlib import Path
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.directional.geometry import POLICIES, Geometry
from src.empirical_isopach.models.directional.study import SEED, fit
from src.empirical_isopach.models.directional.ensemble.members import MEMBERS, run_members
from src.empirical_isopach.models.directional.reporting import directional_dataset
from src.empirical_isopach.models.continuation_review import directional_review

slug, part = sys.argv[1:]
path = resolve_dataset(slug)
data, meta = audited_data(path)
lat = meta['vent_lonlat'][1]
data = data.canonical()
root = Path('packet')
work = root / 'work'
ensemble = work / 'ensemble'
if part == 'assemble':
    for k in ('geographic','quadrants'):
        for folder in sorted((ensemble / k).glob('fold-*')):
            source = folder/'reference'
            if (source/'design.json').exists():
                shutil.copytree(source,work/k/folder.name,dirs_exist_ok=True)
    directional_dataset(path,root,resume=True)
    directional_review(path,root,root/'sensitivity-study',ensemble)
else:
    kind, member = part.split('-')
    index = int(member)
    if kind == 'full':
        for i in range(index,len(POLICIES),5):
            p = POLICIES[i]
            fit(data,Geometry(data,lat,p),SEED+i,work/'fits'/p.name)
        if index==0:
            run_members(data,lat,ensemble,kinds=['full'],indices=[i for i,p in enumerate(MEMBERS) if p not in POLICIES])
    else:
        run_members(data,lat,ensemble,kinds=[kind],indices=[index])
