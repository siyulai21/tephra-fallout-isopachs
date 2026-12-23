"""Verify the second 946 CE field audit and its source-to-fit translation without fitting models."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from .minimum_fit_inputs import verify as verify_source_translation
from .phase_sources import phase_bytes, phase_row, reported_bed
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import dataset_record
from src.empirical_isopach.core.archive import load_inventory

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'data/audits/B-Tm/two-phase'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def phase_rows(raw, sites, *, northeast_p2=True):
    """Choose one representation per exposure. Use the P2 interpretation at DFH-6 and YLW.

    With northeast_p2=False only the upper DFH-6 trachyte enters a phase
    directly. Keep the lower layer and YLW fen range unresolved in that case.
    """
    vent, = {(r['Vent Lon'], r['Vent Lat']) for r in raw if r['Vent Lon']}
    contacts = {r['id']: r for r in rows(AUDIT/'column-contacts.csv')}
    pairs = {
        'old-002': (35, 115, 'Costa24 Table S1 P77'),
        'old-008': (10, 16, 'Zhang22DFH layers 3–4, lower assignment contested by YangReview'),
        'costa-P78': (10, 50, 'Pan20 Heishi, Costa24 S1 P78'),
        'costa-P80': (50, 40, 'Pan20 Fig. 12 site 1, Costa24 S1 P80'),
        'costa-P81': (10, 40, 'Pan20 Fig. 12 site 2, Costa24 S1 P81'),
        'machida-12': (90, 45, 'Machida90 p. 6 B, YangReview Fig. 6b E at 12 only'),
    }
    first = {'pan3', 'tumen', 'miy-guan', 'miy-west', 'miy-B07', 'miy-B08'}
    second = {'costa-P82', 'costa-P83', 'machida-11', 'wang-xiaoshan', 'miy-D03'}
    totals = {'costa-P79', 'miy-E', 'miy-005', 'miy-021', 'miy-U', 'miy-V', 'sun-DYT'}
    for row in raw:
        key = row['EvidenceID']
        source = sites[key]
        ref = f"{source['source']}, {source['locator']} [sites.csv {key}]"
        if key == 'miy-V':
            # Table 1 (printed p. 89) explicitly links station 102 to column V.
            row = dict(row, Lat=f"{42+(60+8.5)/3600:.6f}", Lon=f"{128+(40*60+59.9)/3600:.6f}")
            ref += ', position corrected from Table 1 stop 102'
        location = (key, row['Site'], row['Lon'], row['Lat'], vent)
        if northeast_p2 and key in ('old-008', 'yueliangwan'):
            # Yang §3.1 permits either origin for the basal comendite.
            # Fix P2 in this interpretation. Never fit two P2 rows at DFH-6.
            if key == 'old-008':
                if sum(pairs[key][:2]) != float(row['Thickness']):
                    raise ValueError('Recheck the DFH-6 layer 3 and 4 sum')
                basis = 'DFH-6, basal 10 + upper 16 cm in the same core'
            else:
                basis = 'YLW, one fen range, no addition across cores'
            yield reported_bed(row, vent, f'{ref}, {basis}, P2 conditional on basal assignment '
                               '(YangReview §3.1 allows P1 or P2)', 'P2')
        elif key in pairs:
            early, late, citation = pairs[key]
            if early + late != float(row['Thickness']):
                raise ValueError(f"Recheck same-section total at {key}")
            yield phase_row(key+'-P1', *location, 'P1', early, citation,
                            attribution='ambiguous' if key == 'old-008' else 'certain')
            yield phase_row(key+'-P2', *location, 'P2', late, citation)
        elif key == 'sun-SMF':
            yield phase_row(key+'-P1', *location, 'P1', 20, ref + ', SMF-1')
            yield phase_row(key+'-P2', *location, 'P2', 20, ref + ', yellow fall between SMF-2 and SMF-3',
                            kind='interval', upper=30)
        elif key == 'sun-SMFD':
            # Same face. The audited 185–205 cm already excludes the mud.
            # Keep its graphical and black-interbed uncertainty on the upper stack.
            basal = 60
            yield phase_row(key+'-P1', *location, 'P1', basal, ref + ', SMFD-1 over peat')
            yield phase_row(key+'-P2', *location, 'P2', int(row['Lower_cm']) - basal,
                            ref + ', SMFD-2 to -4 conditional on 60 cm basal fall and primary upper ash',
                            kind='interval', upper=int(row['Upper_cm']) - basal)
        elif key == 'sun-YC':
            yield phase_row(key+'-P1', *location, 'P1', 35, ref + ', YC-1 base hidden', kind='lower_limit')
            yield phase_row(key+'-P2', *location, 'P2', 60, ref + ', YC-3/4/6/7 only')
        elif key == 'sun-HSG':
            yield phase_row(key, *location, 'P2', 20, ref + ', yellow bed above flow', kind='interval', upper=30)
        elif key in first | second:
            # The measured fall is a minimum on the event, not on the identified unit.
            yield phase_row(key, *location, 'P1' if key in first else 'P2',
                            row['Thickness'] or row['Limit_cm'], ref + ', ' + source['reported_quantity'])
        elif key in ('miy-B', 'miy-C', 'miy-G'):
            c = contacts[key]
            yield phase_row(key, *location, 'P2', c['lower_read_cm'], ref + ', ' + c['field_basis'],
                            kind='interval', upper=c['upper_read_cm'])
        elif key == 'miy-X':
            yield reported_bed(row, vent, ref, 'P1')
        elif key == 'miy-W':
            yield reported_bed(row, vent, ref + ', p. 104 B visible, late ash uncertain',
                               'P1|P1+P2', attribution='ambiguous')
        elif key in totals:
            yield reported_bed(row, vent, ref, 'ALL')
        elif key in ('miy-D', 'miy-F', 'miy-L', 'miy-N', 'sun-NTC',
                     'zhang-QSH2', 'zhang-QB1', 'zhang-CSL1', 'zhang-SDBH2'):
            yield reported_bed(row, vent, ref, 'P2')
        elif key in ('miy-O', 'miy-P', 'miy-Q', 'miy-R', 'miy-S', 'miy-T',
                     'zhang-CHL1', 'zhang-DFHN1'):
            yield reported_bed(row, vent, ref, 'P1+P2')
        elif key == 'yueliangwan':
            yield reported_bed(row, vent, ref, 'basal_macrotephra', attribution='unknown')
        else:
            yield reported_bed(row, vent, ref)

    # Survey coordinates in degrees and minutes plus decimal seconds (E, N).
    yield phase_row('MORI-3', 'MORI-3', 'Morikawa 3, Mori, Hokkaido',
                    f"{140+(34*60+14.2531)/3600:.6f}", f"{42+(5*60+6.7508)/3600:.6f}",
                    vent, 'undifferentiated', 1, '北埋調報 234 森川3遺跡 (2) pp. 6–7, M-25, IV',
                    kind='interval', upper=3, scope='undifferentiated_distal', attribution='unknown')
    yield phase_row('MORI-4', 'MORI-4', 'Morikawa 4, Mori, Hokkaido',
                    f"{140+(34*60+25)/3600:.6f}", f"{42+5/60:.6f}", vent, 'undifferentiated', 8,
                    '北埋調報 218 森川4遺跡 p. 6, IV, 0–8 cm patch maximum, site abstract B-15-30',
                    kind='upper_limit', scope='undifferentiated_distal', attribution='unknown')


def verify():
    manifest = json.loads((AUDIT/'provenance.json').read_text())
    record = dataset_record(ROOT / manifest['fitting_table']['file'])
    case = manifest['cases']['principal']
    raw_path = ROOT / case['file']
    assert case['sha256'] == digest(raw_path)
    assert digest(ROOT / manifest['fitting_table']['file']) == digest(record['path'])
    assert digest(record['path']) == manifest['fitting_table']['sha256']
    evidence = rows(AUDIT/'sites.csv')
    sites = {s['id']: s for s in evidence}
    raw = rows(raw_path)
    selected = {r['EvidenceID']: r for r in raw}
    assert len(sites) == len(evidence) == manifest['evidence_counts']['field_ledger']
    assert all(s['source'] and s['locator'] and s['decision'] for s in evidence)
    assert all(not s['principal_id'] or s['principal_id'] in selected for s in evidence)
    assert len(raw) == len(selected) == len({(float(r['Lat']), float(r['Lon'])) for r in raw})
    assert phase_bytes(list(phase_rows(raw, sites))) == (ROOT/'data/inputs/b-tm-phases.csv').read_bytes()
    assert {s['id'] for s in evidence if s['kind']} == set(selected)
    for sid, row in selected.items():
        s = sites[sid]
        assert (row['Lat'], row['Lon'], row['Kind'], row['Thickness']) == (
            s['latitude'], s['longitude'], s['kind'], s['thickness_cm'])
        if s['kind'] == 'interval':
            assert (row['Lower_cm'], row['Upper_cm']) == (s['lower_cm'], s['upper_cm'])
            assert 0 < float(row['Lower_cm']) < float(row['Upper_cm'])
        elif s['kind'].endswith('_limit'):
            assert row['Limit_cm'] == s['lower_cm' if s['kind'] == 'lower_limit' else 'upper_cm']
    assert Counter(r['Kind'] for r in raw) == dict(measurement=75, lower_limit=34, upper_limit=13, interval=28)
    assert verify_source_translation(record) == 34
    data, meta = audited_data(record['path'])
    assert len(data.row_ids) == 150 and len(meta['interpreted_upper_limits']) == 12
    probes, probe_path = load_inventory(record['path'])
    assert probe_path == AUDIT / 'archive-evidence.json'
    assert {s['id']:s['principal_effective_upper_cm'] for s in probes['sites'] if s.get('in_principal_as')} == {
        s['id']:s['limit_cm'] for s in meta['interpreted_upper_limits']}
    old = rows(ROOT/'data/eruptions/B-Tm_cryptotephra.csv')
    assert {r['EvidenceID'] for r in old} <= selected.keys()
    old_sites = rows(AUDIT.parent/'evidence.csv') + rows(AUDIT.parent/'additional-evidence.csv')
    assert {s['id'] for s in old_sites} <= sites.keys()
    for table, key, ix in [('costa-crosswalk','costa_id',{f'P{i:02d}' for i in range(1,84)}),
                           ('yang-crosswalk','source_sheet_row',{str(i) for i in range(2,78)}),
                           ('nakanishi-survey','site_number',{str(i) for i in range(1,43)})]:
        cross = rows(AUDIT/(table+'.csv'))
        assert len(cross) == len(ix) and {r[key] for r in cross} == ix
        assert all(r.get('second_review_id', r.get('evidence_id')) in sites for r in cross)
        assert all(not r['principal_id'] or r['principal_id'] in selected for r in cross)
    dates = rows(AUDIT/'sun-dates.csv')
    assert len(dates) == 10 and len({r['lab_or_sample'] for r in dates}) == 10
    assert all(r['sun_original_assignment'] for r in rows(AUDIT/'sun-units.csv'))
    assert not sites['sun-1702-document']['principal_id']
    checks = rows(AUDIT/'nakanishi-survey.csv')
    assert all(not r['principal_id'] for r in checks if not r['btm_cell'])
    assert len(rows(AUDIT/'tmu-specimens.csv')) == 39
    for sid, n in [('miy-guan',1500),('miy-west',1200),('sun-NTC',18),('sun-YC',95),('sun-HSG',20),('machida-11',130)]:
        assert selected[sid]['Kind']=='lower_limit' and float(selected[sid]['Limit_cm'])==n
    for sid, n in [('old-002',150),('old-008',26),('tashiro-core',4),('machida-12',135)]:
        assert float(selected[sid]['Thickness']) == n
    for sid, ends in [('miy-X',(80,90)),('miy-E',(385,475)),('sun-DYT',(55,65)),('sun-SMF',(40,50)),('sun-SMFD',(185,205)),('old-061',(1,1.5)),('ru-kit',(0.1,1))]:
        assert tuple(float(selected[sid][k]) for k in ('Lower_cm','Upper_cm')) == ends
    assert sites['pan16-70m']['lower_cm']=='7000' and not sites['pan16-70m']['latitude']
    assert sites['kase-takadai']['principal_id']=='old-047'
    assert selected['costa-P79']['Lon'] != sites['miy-B08']['longitude']
    assert sites['raz-9515']['lower_cm'] == '1' and sites['old-054']['upper_cm'] == '2'
    assert sites['old-070']['upper_cm'] == '1'
    assert selected['costa-P01']['Thickness'] == '9' and selected['costa-P07']['Thickness'] == '10'
    released = dataset_record(ROOT / 'data' / manifest['previous_release']['file'])
    assert digest(released['path']) == manifest['previous_release']['sha256']
    for f, expected in manifest['evidence_files'].items():
        assert digest(AUDIT/f) == expected, f
    plates = json.loads((AUDIT/'figures/registration.json').read_text())
    picks = rows(AUDIT/'figure-readings.csv')
    assert len({(r['plate'],r['mark']) for r in picks}) == len(picks)
    for panel, info in plates.items():
        part = [r for r in picks if r['plate']==panel]
        assert len(part)==info['readings'] and all(not r['evidence_id'] or r['evidence_id'] in sites for r in part)
        for pic, check in {panel+'-source.png':info['source_crop_sha256'],panel+'-numbered.jpg':info['annotated_sha256'],**info['details']}.items():
            assert digest(AUDIT/'figures'/pic)==check, pic
    print(f"Verified {len(raw)} combined-fall sites, {len(evidence)} evidence entries and {len(picks)} figure selections.")


if __name__ == '__main__':
    verify()
