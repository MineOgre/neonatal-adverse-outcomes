"""Visual and hearing codes of the children with the adverse outcome (S9 Table), and the children
whose outcome rests only on H53.0-H53.4 (amblyopia, subjective visual disturbance, diplopia,
binocular vision disorders, visual field defects) or H90.0-H90.2 (conductive hearing loss).

    python analysis/sensory_codes.py <offlabel_90_days.h5> <child_diagnoses_other_id.parquet> \
        <child_info.csv> <private_output.csv> <out_dir>

Records are read and cleaned exactly as in outcome_subtypes_by_age7.py (same function); a
record counts if it is by age seven. Writes:
  <private_output.csv>  PATIENT-LEVEL, stays on the secure platform: henkilotunnus, subtype for
                        every child with the outcome; subtype is 'mild_only' if all of the child's
                        outcome records by age 7 are H53.0-H53.4 or H90.0-H90.2, else 'other'.
                        Input of outcome_subtype_sensitivity.py --subtypes (default membership):
                        its row 'without mild_only' is the sensitivity analysis.
  <out_dir>/sensory_code_counts.csv  aggregate: per 4-character H53/H54/H90 code, the children
                        with the outcome whose FIRST outcome record has the code and those with
                        ANY record of it by age 7; counts below 3 as "<3"
  <out_dir>/sensory_code_groups.csv  the same counts for six code groups (children counted once per
                        group); use these for publication, as single codes can be differenced against Table 5
  <out_dir>/summary.txt
"""
import os
import sys

import pandas as pd

from cohort_description import masked, norm
from outcome_subtypes_by_age7 import LAST_AGE, outcome_records

MILD = ('H530', 'H531', 'H532', 'H533', 'H534', 'H900', 'H901', 'H902')
# Groups for publication: no group total hides a cell below 3 (single codes can, against Table 5)
GROUPS = [('H53.0 amblyopia', ('H530',)),
          ('H53.1-H53.4 other disorders of vision', ('H531', 'H532', 'H533', 'H534')),
          ('H54.0-H54.7 visual impairment including blindness', tuple(f'H54{i}' for i in range(8))),
          ('H90.0-H90.2 conductive hearing loss', ('H900', 'H901', 'H902')),
          ('H90.3-H90.5 sensorineural hearing loss', ('H903', 'H904', 'H905')),
          ('H90.6-H90.8 mixed hearing loss', ('H906', 'H907', 'H908'))]
SENSORY = ('H53', 'H54', 'H90')

lines = []


def out(s=''):
    print(s)
    lines.append(s)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 5:
        sys.exit(__doc__)
    dataset, diagnoses, child_info, private_output, out_dir = argv
    if os.path.abspath(private_output).startswith(os.path.abspath(out_dir) + os.sep):
        sys.exit('private_output must not be inside out_dir (out_dir holds the exportable tables).')
    for f in (out_dir, private_output):
        if os.path.exists(f):
            sys.exit(f'{f} already exists; give a new name.')

    with pd.HDFStore(dataset, mode='r') as store:
        ids = pd.concat([store['train_ids'], store['valid_ids'], store['test_ids']])
        event_info = store['event_info']
    cohort = pd.Index(pd.unique(norm(ids)))
    event_info['id'] = norm(event_info['henkilotunnus'])
    outcome = event_info.drop_duplicates('id').set_index('id')['adverse_outcome'] \
        .reindex(cohort).fillna(0).astype(int)
    cases = outcome.index[outcome == 1]
    out(f'cohort: {len(cohort)} children, {len(cases)} with the outcome')

    rec = outcome_records(diagnoses, set(cohort))
    birth = pd.read_csv(child_info, sep=';', usecols=['henkilotunnus', 'birth_time'])
    birth['id'] = norm(birth['henkilotunnus'])
    rec['birth_time'] = rec['id'].map(birth.drop_duplicates('id').set_index('id')['birth_time'])
    rec['time'] = pd.to_datetime(rec['reported_start_time'])
    rec['age'] = ((rec['time'] - pd.to_datetime(rec['birth_time'])).dt.days / 365.25).round(2)
    rec = rec.dropna(subset=['age'])
    rec = rec[(rec['age'] <= LAST_AGE) & rec['id'].isin(cases)].copy()
    rec['code4'] = rec['diagnosis_code'].str.upper().str.replace('.', '', regex=False).str.strip().str[:4]

    missing = len(cases.difference(rec['id']))
    out(f'children with the outcome without a record by age 7: {masked(missing) if missing else 0} (must be 0)')
    if missing:
        out('CHECK FAILED: nothing written.')
        return 1

    first = rec.sort_values('time').drop_duplicates('id', keep='first').set_index('id')['code4']
    sens = rec[rec['code4'].str[:3].isin(SENSORY)]
    any_code = sens.drop_duplicates(['id', 'code4']).groupby('code4')['id'].nunique()
    first_code = first[first.str[:3].isin(SENSORY)].value_counts()
    codes = sorted(set(any_code.index) | set(first_code.index))
    tab = pd.DataFrame({'code': codes,
                        'first_record': [masked(int(first_code.get(c, 0))) for c in codes],
                        'any_record_by_age7': [masked(int(any_code.get(c, 0))) for c in codes],
                        'mild': ['yes' if c in MILD else '' for c in codes]})
    out('\n=== Visual and hearing codes among the children with the outcome (4 characters)')
    out(tab.to_string(index=False))

    grows = []
    for name, codes in GROUPS:
        n_first = int(first.isin(codes).sum())
        n_any = int(rec.loc[rec['code4'].isin(codes), 'id'].nunique())
        grows.append({'group': name, 'first_record': masked(n_first), 'any_record_by_age7': masked(n_any)})
    gtab = pd.DataFrame(grows)
    out('\n=== Grouped codes (children counted once per group; for publication)')
    out(gtab.to_string(index=False))

    only_mild = rec.groupby('id')['code4'].agg(lambda s: all(c in MILD for c in s))
    n_mild = int(only_mild.sum())
    out(f'\nchildren with the outcome only through H53.0-H53.4 / H90.0-H90.2: {masked(n_mild)} '
        f'of {len(cases)}')

    os.makedirs(out_dir)
    tab.to_csv(os.path.join(out_dir, 'sensory_code_counts.csv'), index=False)
    gtab.to_csv(os.path.join(out_dir, 'sensory_code_groups.csv'), index=False)
    pd.DataFrame({'henkilotunnus': only_mild.index,
                  'subtype': only_mild.map({True: 'mild_only', False: 'other'}).values}) \
        .to_csv(private_output, index=False)
    out(f'\nper-child file written to {private_output} (patient-level, keep it on the platform)')
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
